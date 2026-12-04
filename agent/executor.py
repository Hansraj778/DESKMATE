"""Manual Gemini function-calling executor, human approval workflow, and logger.

Key safety guarantees:
- Only allowlisted tool names can be called.
- All arguments are validated with Pydantic before execution.
- Read-only tools execute immediately; database-changing tools are stored in
  `pending_approvals` until the user clicks Approve.
- Maximum of 5 tool executions per user request.
- Every step is recorded in `execution_logs`.
"""

import json
from typing import Any, Callable, Dict, List, Optional
import uuid
from google.genai import types
from pydantic import BaseModel

from agent.gemini_client import (
    GeminiAPIError,
    GeminiClient,
    MissingAPIKeyError,
    build_tool_declarations,
)
from agent.planner import (
    build_system_instruction,
    extract_plan_and_calls,
    format_plan_summary,
)
from database.db import db_transaction, get_connection, get_ist_timestamp, init_db
from tools.budget_tool import add_expense, get_budget_summary, set_budget
from tools.schedule_tool import add_activity, check_schedule_conflicts, view_activities
from tools.task_tool import add_task, list_tasks, update_task_status
from utils.validators import ToolValidationError, validate_tool_arguments

MAX_TOOL_EXECUTIONS = 5
MAX_AGENT_TURNS = 10

READ_ONLY_TOOLS = {
    "list_tasks",
    "get_budget_summary",
    "view_activities",
    "check_schedule_conflicts",
}

WRITE_TOOLS = {
    "add_task",
    "update_task_status",
    "set_budget",
    "add_expense",
    "add_activity",
}

TOOL_REGISTRY: Dict[str, Callable[..., Dict[str, Any]]] = {
    "add_task": add_task,
    "list_tasks": list_tasks,
    "update_task_status": update_task_status,
    "set_budget": set_budget,
    "get_budget_summary": get_budget_summary,
    "add_expense": add_expense,
    "add_activity": add_activity,
    "view_activities": view_activities,
    "check_schedule_conflicts": check_schedule_conflicts,
}


class AgentRunResult(BaseModel):
    """Structured outcome of processing a single user request."""

    request_id: str
    success: bool
    final_response: str
    ai_plan: str = ""
    tool_executions: int = 0
    limit_reached: bool = False
    pending_approvals_created: List[Dict[str, Any]] = []
    executed_tools: List[Dict[str, Any]] = []
    error: Optional[str] = None


def describe_proposed_action(tool_name: str, args: Dict[str, Any]) -> str:
    """Create a clear, beginner-friendly description of a proposed DB change."""
    if tool_name == "add_task":
        due = f" (due {args['due_date']})" if args.get("due_date") else ""
        return f"Add task: '{args['title']}'{due}"
    if tool_name == "update_task_status":
        return f"Update Task #{args['task_id']} status to '{args['status']}'"
    if tool_name == "set_budget":
        currency = args.get("currency", "INR")
        return f"Set total budget to {currency} {float(args['total_budget']):,.2f}"
    if tool_name == "add_expense":
        return (
            f"Add expense: '{args['description']}' for "
            f"{float(args['amount']):,.2f} on {args.get('expense_date', 'today')}"
        )
    if tool_name == "add_activity":
        return (
            f"Schedule '{args['title']}' on {args['activity_date']} "
            f"from {args['start_time']} to {args['end_time']} (IST)"
        )
    return f"Execute {tool_name} with {json.dumps(args)}"


def log_execution(
    *,
    request_id: str,
    user_request: str,
    ai_plan: str,
    tool_name: str,
    tool_args: Dict[str, Any],
    tool_output: Optional[Dict[str, Any]],
    execution_status: str,
    error_message: Optional[str],
    approval_status: str,
    db_path: Optional[str] = None,
) -> int:
    """Insert an audit row into `execution_logs`."""
    init_db(db_path)
    now = get_ist_timestamp()
    with db_transaction(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO execution_logs (
                request_id, user_request, ai_plan, tool_name, tool_args_json,
                tool_output_json, execution_status, error_message, approval_status, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                request_id,
                user_request,
                ai_plan,
                tool_name,
                json.dumps(tool_args, default=str),
                json.dumps(tool_output, default=str) if tool_output is not None else None,
                execution_status,
                error_message,
                approval_status,
                now,
            ),
        )
        return int(cursor.lastrowid)


def create_pending_approval(
    *,
    request_id: str,
    user_request: str,
    ai_plan: str,
    tool_name: str,
    tool_args: Dict[str, Any],
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Save a proposed database-changing operation to `pending_approvals`."""
    init_db(db_path)
    now = get_ist_timestamp()
    summary = describe_proposed_action(tool_name, tool_args)

    with db_transaction(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO pending_approvals (
                request_id, user_request, ai_plan, tool_name,
                tool_args_json, action_summary, status, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, 'pending', ?)
            """,
            (
                request_id,
                user_request,
                ai_plan,
                tool_name,
                json.dumps(tool_args, default=str),
                summary,
                now,
            ),
        )
        approval_id = cursor.lastrowid
        row = conn.execute(
            "SELECT * FROM pending_approvals WHERE id = ?", (approval_id,)
        ).fetchone()

    return dict(row)


def get_pending_approvals(
    status: str = "pending",
    db_path: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Fetch approval records from SQLite (default: only pending ones)."""
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        if status == "all":
            rows = conn.execute(
                "SELECT * FROM pending_approvals ORDER BY id DESC"
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM pending_approvals WHERE status = ? ORDER BY id DESC",
                (status,),
            ).fetchall()
    finally:
        conn.close()
    return [dict(row) for row in rows]


def get_execution_logs(
    limit: int = 100,
    db_path: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Fetch recent execution logs from SQLite."""
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM execution_logs ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    finally:
        conn.close()
    return [dict(row) for row in rows]



def approve_pending_action(
    approval_id: int,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Atomically claim and execute a queued database-changing action."""
    init_db(db_path)

    # Step 1: Atomically claim the approval.
    with db_transaction(db_path) as conn:
        cursor = conn.execute(
            """
            UPDATE pending_approvals
            SET status = 'processing'
            WHERE id = ? AND status = 'pending'
            """,
            (approval_id,),
        )

        if cursor.rowcount == 1:
            row = conn.execute(
                "SELECT * FROM pending_approvals WHERE id = ?",
                (approval_id,),
            ).fetchone()
            approval = dict(row)
        else:
            row = conn.execute(
                "SELECT status FROM pending_approvals WHERE id = ?",
                (approval_id,),
            ).fetchone()

            if row is None:
                return {
                    "success": False,
                    "error": f"Approval #{approval_id} not found.",
                }

            return {
                "success": False,
                "error": (
                    f"Approval #{approval_id} is already "
                    f"{row['status']}."
                ),
            }

    # Step 2: Safely parse arguments and execute the claimed action.
    tool_name = approval["tool_name"]
    now = get_ist_timestamp()

    try:
        raw_args = json.loads(approval["tool_args_json"])
    except (json.JSONDecodeError, TypeError):
        raw_args = {}

    validated_dict = raw_args if isinstance(raw_args, dict) else {}

    try:
        validated = validate_tool_arguments(tool_name, raw_args)
        validated_dict = validated.model_dump()

        tool_fn = TOOL_REGISTRY[tool_name]
        result = tool_fn(**validated_dict, db_path=db_path)

        exec_status = "success" if result.get("success", True) else "error"
        err_msg = result.get("error")

    except Exception as exc:
        err_msg = str(exc)
        result = None
        exec_status = "error"

    # Step 3: Record the final execution result.
    with db_transaction(db_path) as conn:
        cursor = conn.execute(
            """
            UPDATE pending_approvals
            SET status = 'approved',
                result_json = ?,
                error_message = ?,
                resolved_at = ?
            WHERE id = ? AND status = 'processing'
            """,
            (
                json.dumps(result, default=str) if result is not None else None,
                err_msg,
                now,
                approval_id,
            ),
        )

        if cursor.rowcount != 1:
            return {
                "success": False,
                "error": (
                    f"Could not finalize approval #{approval_id}. "
                    "The action may require manual review."
                ),
            }

    # Step 4: Record execution in the audit log.
    log_execution(
        request_id=approval["request_id"],
        user_request=approval["user_request"],
        ai_plan=approval["ai_plan"],
        tool_name=tool_name,
        tool_args=validated_dict,
        tool_output=result,
        execution_status=exec_status,
        error_message=err_msg,
        approval_status="approved",
        db_path=db_path,
    )

    return {
        "success": result is not None and bool(result.get("success", True)),
        "approval_id": approval_id,
        "tool_name": tool_name,
        "result": result,
        "error": err_msg,
    }



def reject_pending_action(
    approval_id: int,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Atomically reject a pending action without modifying app data."""
    init_db(db_path)
    now = get_ist_timestamp()

    # Step 1: Reject only if the action is still pending.
    with db_transaction(db_path) as conn:
        cursor = conn.execute(
            """
            UPDATE pending_approvals
            SET status = 'rejected', resolved_at = ?
            WHERE id = ? AND status = 'pending'
            """,
            (now, approval_id),
        )

        if cursor.rowcount != 1:
            row = conn.execute(
                "SELECT status FROM pending_approvals WHERE id = ?",
                (approval_id,),
            ).fetchone()

            if row is None:
                return {
                    "success": False,
                    "error": f"Approval #{approval_id} not found.",
                }

            return {
                "success": False,
                "error": (
                    f"Approval #{approval_id} is already "
                    f"{row['status']}."
                ),
            }

        row = conn.execute(
            "SELECT * FROM pending_approvals WHERE id = ?",
            (approval_id,),
        ).fetchone()
        approval = dict(row)

    # Step 2: Record the rejection.
    try:
        raw_args = json.loads(approval["tool_args_json"])
    except (json.JSONDecodeError, TypeError):
        raw_args = {}

    log_execution(
        request_id=approval["request_id"],
        user_request=approval["user_request"],
        ai_plan=approval["ai_plan"],
        tool_name=approval["tool_name"],
        tool_args=raw_args if isinstance(raw_args, dict) else {},
        tool_output={"status": "rejected_by_user"},
        execution_status="rejected",
        error_message=None,
        approval_status="rejected",
        db_path=db_path,
    )

    return {
        "success": True,
        "approval_id": approval_id,
        "message": f"Rejected action: {approval['action_summary']}",
    }

def _build_contents(
    user_request: str,
    chat_history: Optional[List[Dict[str, str]]] = None,
) -> List[Any]:
    """Convert recent chat turns + the current request into Gemini Content objects."""
    contents: List[Any] = []
    if chat_history:
        # Include up to the last 6 messages for conversational context
        for msg in chat_history[-6:]:
            role = "model" if msg.get("role") == "assistant" else "user"
            text = (msg.get("content") or "").strip()
            if text:
                contents.append(
                    types.Content(role=role, parts=[types.Part.from_text(text=text)])
                )

    contents.append(
        types.Content(role="user", parts=[types.Part.from_text(text=user_request)])
    )
    return contents


def run_agent(
    user_request: str,
    gemini_client: Optional[GeminiClient] = None,
    db_path: Optional[str] = None,
    chat_history: Optional[List[Dict[str, str]]] = None,
    max_tool_executions: int = MAX_TOOL_EXECUTIONS,
) -> AgentRunResult:
    """Run DeskMate's manual Gemini function-calling loop for one user request."""
    init_db(db_path)
    request_id = uuid.uuid4().hex[:12]

    if not user_request or not user_request.strip():
        return AgentRunResult(
            request_id=request_id,
            success=False,
            final_response="Please enter a request so DeskMate can help you.",
            error="Empty user request.",
        )

    try:
        client = gemini_client or GeminiClient()
    except MissingAPIKeyError as exc:
        log_execution(
            request_id=request_id,
            user_request=user_request,
            ai_plan="",
            tool_name="system",
            tool_args={},
            tool_output=None,
            execution_status="error",
            error_message=str(exc),
            approval_status="not_applicable",
            db_path=db_path,
        )
        return AgentRunResult(
            request_id=request_id,
            success=False,
            final_response=f"Configuration Error: {exc}",
            error=str(exc),
        )

    system_instruction = build_system_instruction()
    tool_declarations = build_tool_declarations()
    contents = _build_contents(user_request, chat_history)

    ai_plan = ""
    tool_executions = 0
    agent_turns = 0
    limit_reached = False
    pending_created: List[Dict[str, Any]] = []
    executed_tools: List[Dict[str, Any]] = []

    while True:
        if agent_turns >= MAX_AGENT_TURNS:
            turn_limit_msg = (
                f"Stopped after {MAX_AGENT_TURNS} Gemini turns "
                "to prevent repeated invalid tool calls."
            )

            log_execution(
                request_id=request_id,
                user_request=user_request,
                ai_plan=ai_plan,
                tool_name="agent_turn_limit",
                tool_args={"max_agent_turns": MAX_AGENT_TURNS},
                tool_output=None,
                execution_status="blocked",
                error_message=turn_limit_msg,
                approval_status="not_applicable",
                db_path=db_path,
            )

            return AgentRunResult(
                request_id=request_id,
                success=False,
                final_response=turn_limit_msg,
                ai_plan=ai_plan,
                tool_executions=tool_executions,
                limit_reached=False,
                pending_approvals_created=pending_created,
                executed_tools=executed_tools,
                error=turn_limit_msg,
            )

        agent_turns += 1

        try:
            response = client.generate_step(
                contents=contents,
                system_instruction=system_instruction,
                tool_declarations=tool_declarations,
            )
        except GeminiAPIError as exc:
            err_msg = str(exc)
            log_execution(
                request_id=request_id,
                user_request=user_request,
                ai_plan=ai_plan,
                tool_name="gemini_api",
                tool_args={},
                tool_output=None,
                execution_status="error",
                error_message=err_msg,
                approval_status="not_applicable",
                db_path=db_path,
            )
            return AgentRunResult(
                request_id=request_id,
                success=False,
                final_response=(
                    "I encountered an error communicating with Gemini. "
                    f"Details: {err_msg}"
                ),
                ai_plan=ai_plan,
                tool_executions=tool_executions,
                limit_reached=limit_reached,
                pending_approvals_created=pending_created,
                executed_tools=executed_tools,
                error=err_msg,
            )

        step_text, function_calls, raw_content = extract_plan_and_calls(response)

        if not ai_plan:
            ai_plan = format_plan_summary(step_text, function_calls)

        # No more tool calls -> Gemini has produced the final user response
        if not function_calls:
            if tool_executions == 0:
                log_execution(
                    request_id=request_id,
                    user_request=user_request,
                    ai_plan=ai_plan,
                    tool_name="none",
                    tool_args={},
                    tool_output={"response": step_text},
                    execution_status="success",
                    error_message=None,
                    approval_status="not_required",
                    db_path=db_path,
                )
            return AgentRunResult(
                request_id=request_id,
                success=True,
                final_response=step_text or "Done.",
                ai_plan=ai_plan,
                tool_executions=tool_executions,
                limit_reached=limit_reached,
                pending_approvals_created=pending_created,
                executed_tools=executed_tools,
            )

        # Preserve model turn (including function calls / thought signatures)
        if raw_content is not None:
            contents.append(raw_content)

        response_parts: List[types.Part] = []

        for call in function_calls:
            tool_name = call.get("name", "")
            raw_args = call.get("args", {})

            if tool_executions >= max_tool_executions:
                limit_reached = True
                limit_msg = (
                    f"Maximum tool execution limit ({max_tool_executions}) reached "
                    "for this request."
                )
                log_execution(
                    request_id=request_id,
                    user_request=user_request,
                    ai_plan=ai_plan,
                    tool_name=tool_name or "unknown",
                    tool_args=raw_args,
                    tool_output=None,
                    execution_status="blocked",
                    error_message=limit_msg,
                    approval_status="not_applicable",
                    db_path=db_path,
                )
                response_parts.append(
                    types.Part.from_function_response(
                        name=tool_name or "tool_limit",
                        response={"success": False, "error": limit_msg},
                    )
                )
                continue

            # Validate tool name and arguments using Pydantic
            try:
                validated_model = validate_tool_arguments(tool_name, raw_args)
                validated_args = validated_model.model_dump()
            except ToolValidationError as exc:
                err_msg = str(exc)
                log_execution(
                    request_id=request_id,
                    user_request=user_request,
                    ai_plan=ai_plan,
                    tool_name=tool_name or "unknown",
                    tool_args=raw_args,
                    tool_output=None,
                    execution_status="validation_error",
                    error_message=err_msg,
                    approval_status="not_applicable",
                    db_path=db_path,
                )
                response_parts.append(
                    types.Part.from_function_response(
                        name=tool_name or "invalid_tool",
                        response={"success": False, "error": err_msg},
                    )
                )
                continue

            tool_executions += 1

            # Branch 1: Read-only tools execute immediately
            if tool_name in READ_ONLY_TOOLS:
                try:
                    tool_fn = TOOL_REGISTRY[tool_name]
                    tool_result = tool_fn(**validated_args, db_path=db_path)
                    exec_status = (
                        "success" if tool_result.get("success", True) else "error"
                    )
                    err_msg = tool_result.get("error")
                except Exception as exc:
                    err_msg = str(exc)
                    tool_result = {"success": False, "error": err_msg}
                    exec_status = "error"

                log_execution(
                    request_id=request_id,
                    user_request=user_request,
                    ai_plan=ai_plan,
                    tool_name=tool_name,
                    tool_args=validated_args,
                    tool_output=tool_result,
                    execution_status=exec_status,
                    error_message=err_msg,
                    approval_status="not_required",
                    db_path=db_path,
                )
                executed_tools.append(
                    {"tool_name": tool_name, "args": validated_args, "output": tool_result}
                )
                response_parts.append(
                    types.Part.from_function_response(
                        name=tool_name,
                        response=tool_result,
                    )
                )

            # Branch 2: Database-changing tools require human approval
            elif tool_name in WRITE_TOOLS:
                approval_record = create_pending_approval(
                    request_id=request_id,
                    user_request=user_request,
                    ai_plan=ai_plan,
                    tool_name=tool_name,
                    tool_args=validated_args,
                    db_path=db_path,
                )
                pending_created.append(approval_record)
                pending_payload = {
                    "success": False,
                    "status": "pending_approval",
                    "approval_id": approval_record["id"],
                    "proposed_action": approval_record["action_summary"],
                    "message": (
                        "This operation modifies the database and has been queued for "
                        "human approval. It has NOT been executed yet."
                    ),
                }
                log_execution(
                    request_id=request_id,
                    user_request=user_request,
                    ai_plan=ai_plan,
                    tool_name=tool_name,
                    tool_args=validated_args,
                    tool_output=pending_payload,
                    execution_status="awaiting_approval",
                    error_message=None,
                    approval_status="pending",
                    db_path=db_path,
                )
                executed_tools.append(
                    {
                        "tool_name": tool_name,
                        "args": validated_args,
                        "output": pending_payload,
                    }
                )
                response_parts.append(
                    types.Part.from_function_response(
                        name=tool_name,
                        response=pending_payload,
                    )
                )

        contents.append(types.Content(role="user", parts=response_parts))

        # If the limit was hit, ask Gemini once more WITHOUT tools so it stops cleanly
        if limit_reached:
            try:
                summary_resp = client.generate_step(
                    contents=contents,
                    system_instruction=system_instruction,
                    tool_declarations=None,
                )
                final_text, _, _ = extract_plan_and_calls(summary_resp)
            except GeminiAPIError:
                final_text = ""

            if not final_text:
                final_text = (
                    f"Stopped after reaching the maximum limit of {max_tool_executions} "
                    "tool executions for a single request."
                )

            return AgentRunResult(
                request_id=request_id,
                success=True,
                final_response=final_text,
                ai_plan=ai_plan,
                tool_executions=tool_executions,
                limit_reached=True,
                pending_approvals_created=pending_created,
                executed_tools=executed_tools,
            )
