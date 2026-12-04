"""Planner utilities for building DeskMate prompts and extracting AI plans."""

from datetime import timedelta
from typing import Any, Dict, List, Tuple
from utils.validators import get_ist_now


def build_system_instruction() -> str:
    """Create the system instruction with live Asia/Kolkata date/time context."""
    now_ist = get_ist_now()
    today_str = now_ist.strftime("%Y-%m-%d")
    tomorrow_str = (now_ist.date() + timedelta(days=1)).strftime("%Y-%m-%d")
    time_str = now_ist.strftime("%H:%M")

    return f"""You are DeskMate, a helpful single-agent AI operations assistant.

Current Date & Time Context:
- Timezone: Asia/Kolkata (IST)
- Today's date: {today_str}
- Tomorrow's date: {tomorrow_str}
- Current time: {time_str} IST

How you must work:
1. Understand the user's natural-language request and briefly state a short 1-3 step plan before or while calling tools.
2. Always select the appropriate declared tools rather than guessing database data.
3. Read-only tools (`list_tasks`, `get_budget_summary`, `view_activities`, `check_schedule_conflicts`) execute immediately and return real SQLite data.
4. Database-changing tools (`add_task`, `update_task_status`, `set_budget`, `add_expense`, `add_activity`) do NOT modify the database immediately. They return `status: "pending_approval"` because a human must click Approve first.
5. NEVER claim that a task, budget, expense, or scheduled activity was saved or updated if its tool result returned `pending_approval`. Tell the user clearly that it was queued for their approval.
6. For scheduling requests (`add_activity`), NEVER invent missing dates, start times, or end times. If any of those are missing, politely ask the user to provide them instead of calling `add_activity`.
7. You may call multiple tools across steps (up to 5 tool calls total per request) to complete compound requests like "Show pending tasks and remaining budget."
8. Base your final response strictly on actual tool outputs. If a tool failed or returned an error, explain the exact error clearly.
"""


def extract_plan_and_calls(response: Any) -> Tuple[str, List[Dict[str, Any]], Any]:
    """Extract text content, function calls, and raw Content from a Gemini response.

    Works with both real `google.genai` GenerateContentResponse objects and
    lightweight mock response objects used in automated tests.
    """
    text_chunks: List[str] = []
    function_calls: List[Dict[str, Any]] = []
    raw_content = None

    candidates = getattr(response, "candidates", None) or []
    if candidates:
        raw_content = getattr(candidates[0], "content", None)
        parts = getattr(raw_content, "parts", None) or []
        for part in parts:
            # Skip internal model thought blocks if present, keep visible text
            is_thought = bool(getattr(part, "thought", False))
            part_text = getattr(part, "text", None)
            if part_text and not is_thought:
                text_chunks.append(part_text.strip())

            fn_call = getattr(part, "function_call", None)
            if fn_call is not None:
                raw_args = getattr(fn_call, "args", None)
                args_dict = dict(raw_args) if isinstance(raw_args, dict) else {}
                function_calls.append(
                    {
                        "name": getattr(fn_call, "name", ""),
                        "args": args_dict,
                    }
                )

    # Fallback for simplified SDK/mock responses exposing `.text` or `.function_calls`
    if not text_chunks and not function_calls:
        fallback_calls = getattr(response, "function_calls", None) or []
        for fn_call in fallback_calls:
            raw_args = getattr(fn_call, "args", None)
            args_dict = dict(raw_args) if isinstance(raw_args, dict) else {}
            function_calls.append(
                {
                    "name": getattr(fn_call, "name", ""),
                    "args": args_dict,
                }
            )
        fallback_text = getattr(response, "text", None)
        if fallback_text:
            text_chunks.append(str(fallback_text).strip())

    combined_text = "\n".join(chunk for chunk in text_chunks if chunk).strip()
    return combined_text, function_calls, raw_content


def format_plan_summary(plan_text: str, function_calls: List[Dict[str, Any]]) -> str:
    """Return a concise readable plan string for logs and UI display."""
    if plan_text:
        return plan_text
    if function_calls:
        tool_names = ", ".join(call["name"] for call in function_calls if call.get("name"))
        return f"Selected tools to handle request: {tool_names}"
    return "Respond directly to the user without tool execution."
