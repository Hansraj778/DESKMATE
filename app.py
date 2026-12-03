"""DeskMate – AI-Powered Operations Assistant (Streamlit Frontend).

Run with:
    streamlit run app.py
"""
import json
import uuid
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st

from agent.executor import (
    approve_pending_action,
    create_pending_approval,
    log_execution,
    reject_pending_action,
    run_agent,
)
from agent.gemini_client import get_gemini_model
from state.state_manager import (
    add_chat_message,
    get_dashboard_snapshot,
    initialize_session_state,
    is_api_key_configured,
)
from tools.schedule_tool import check_schedule_conflicts, view_activities
from tools.task_tool import list_tasks
from utils.validators import ToolValidationError, get_ist_now, validate_tool_arguments

# ---------------------------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="DeskMate — AI Operations Assistant",
    page_icon="🗂️",
    layout="wide",
    initial_sidebar_state="expanded",
)

SECTIONS = [
    "Overview Dashboard",
    "AI Assistant Chat",
    "Task Manager",
    "Budget Management",
    "Schedule Planner",
    "Pending Approvals",
    "Execution History",
]

EXAMPLE_PROMPTS = [
    "Create a task to prepare the event presentation.",
    "Show all pending tasks.",
    "Our total budget is ₹10,000. Add an expense of ₹2,000 for decorations.",
    "How much budget is remaining?",
    "Add a meeting tomorrow from 3 PM to 4 PM.",
    "Check whether two scheduled activities overlap.",
    "Show pending tasks and remaining budget.",
]


# ---------------------------------------------------------------------------
# Shared UI Helpers
# ---------------------------------------------------------------------------
def _format_currency(amount: float, currency: str = "INR") -> str:
    """Format monetary values cleanly with ₹ for INR."""
    symbol = "₹" if currency == "INR" else f"{currency} "
    return f"{symbol}{amount:,.2f}"


def _queue_manual_write_for_approval(
    tool_name: str,
    raw_args: Dict[str, Any],
    source_label: str,
) -> None:
    """Validate and queue a database-changing UI action through the approval workflow.

    This ensures UI forms never bypass `pending_approvals` or `execution_logs`.
    """
    request_id = f"ui-{uuid.uuid4().hex[:10]}"
    try:
        validated = validate_tool_arguments(tool_name, raw_args)
        validated_args = validated.model_dump()
    except ToolValidationError as exc:
        st.error(f"Validation error: {exc}")
        return

    approval = create_pending_approval(
        request_id=request_id,
        user_request=source_label,
        ai_plan=f"Manual form submission queued via {source_label}",
        tool_name=tool_name,
        tool_args=validated_args,
    )
    log_execution(
        request_id=request_id,
        user_request=source_label,
        ai_plan=f"Manual form submission queued via {source_label}",
        tool_name=tool_name,
        tool_args=validated_args,
        tool_output={
            "status": "pending_approval",
            "approval_id": approval["id"],
            "proposed_action": approval["action_summary"],
        },
        execution_status="awaiting_approval",
        error_message=None,
        approval_status="pending",
    )
    st.session_state["action_feedback"] = {
        "level": "info",
        "message": (
            f"Queued for approval (#{approval['id']}): {approval['action_summary']}. "
            "Approve it in Pending Approvals to apply changes."
        ),
    }
    st.rerun()


def _handle_approval_decision(approval_id: int, approve: bool) -> None:
    """Execute or reject a pending approval using the existing executor."""
    if approve:
        result = approve_pending_action(approval_id)
        if result.get("success"):
            tool_result = result.get("result") or {}
            msg = tool_result.get("message") or f"Approval #{approval_id} executed."
            st.session_state["action_feedback"] = {"level": "success", "message": msg}
        else:
            err = result.get("error") or f"Failed to execute approval #{approval_id}."
            st.session_state["action_feedback"] = {"level": "error", "message": err}
    else:
        result = reject_pending_action(approval_id)
        if result.get("success"):
            st.session_state["action_feedback"] = {
                "level": "warning",
                "message": result.get("message") or f"Rejected approval #{approval_id}.",
            }
        else:
            st.session_state["action_feedback"] = {
                "level": "error",
                "message": result.get("error") or f"Could not reject approval #{approval_id}.",
            }
    st.rerun()


def _render_pending_approval_cards(
    approvals: List[Dict[str, Any]],
    key_prefix: str = "main",
) -> None:
    """Render Approve / Reject cards for pending database operations."""
    if not approvals:
        st.info("No pending approvals right now.")
        return

    for item in approvals:
        with st.container(border=True):
            top_col1, top_col2 = st.columns([4, 1])
            with top_col1:
                st.markdown(f"**#{item['id']} — {item['action_summary']}**")
                st.caption(
                    f"Tool: `{item['tool_name']}` | Requested: {item['created_at']} | "
                    f"Request ID: `{item['request_id']}`"
                )
            with top_col2:
                st.markdown("`PENDING`")

            with st.expander("View request, AI plan, and validated arguments"):
                st.write(f"**Original request:** {item['user_request']}")
                if item.get("ai_plan"):
                    st.write(f"**AI plan:** {item['ai_plan']}")
                try:
                    parsed_args = json.loads(item["tool_args_json"])
                except Exception:
                    parsed_args = item["tool_args_json"]
                st.json(parsed_args)

            btn_col1, btn_col2, _ = st.columns([1, 1, 4])
            with btn_col1:
                if st.button(
                    "Approve",
                    key=f"{key_prefix}_approve_{item['id']}",
                    type="primary",
                    use_container_width=True,
                ):
                    _handle_approval_decision(item["id"], approve=True)
            with btn_col2:
                if st.button(
                    "Reject",
                    key=f"{key_prefix}_reject_{item['id']}",
                    use_container_width=True,
                ):
                    _handle_approval_decision(item["id"], approve=False)


def _show_action_feedback() -> None:
    """Display and clear one-time action feedback stored in session state."""
    feedback = st.session_state.get("action_feedback")
    if not feedback:
        return
    level = feedback.get("level", "info")
    message = feedback.get("message", "")
    if level == "success":
        st.success(message)
    elif level == "warning":
        st.warning(message)
    elif level == "error":
        st.error(message)
    else:
        st.info(message)
    st.session_state["action_feedback"] = None


# ---------------------------------------------------------------------------
# Section Renderers
# ---------------------------------------------------------------------------
def render_overview(snapshot: Dict[str, Any]) -> None:
    """Section 1: Overview Dashboard."""
    st.header("Overview Dashboard")
    st.caption(f"Live SQLite snapshot • Date (Asia/Kolkata): {snapshot['today_ist']}")

    task_summary = snapshot["task_summary"]
    budget = snapshot["budget"]
    currency = budget["currency"]
    upcoming = snapshot["upcoming_activities"]
    pending_approvals = snapshot["pending_approvals"]
    conflicts = snapshot["conflicts"]

    # Top KPI row: Tasks + Approvals
    row1 = st.columns(4)
    row1[0].metric("Total Tasks", task_summary["total"])
    row1[1].metric("Completed Tasks", task_summary["completed"])
    row1[2].metric("Pending Tasks", task_summary["pending"])
    row1[3].metric("Pending Approvals", len(pending_approvals))

    # Second KPI row: Budget + Schedule
    row2 = st.columns(4)
    row2[0].metric(
        "Total Budget",
        _format_currency(budget["total_budget"], currency)
        if budget["budget_configured"]
        else "Not Set",
    )
    row2[1].metric("Total Expenses", _format_currency(budget["total_expenses"], currency))
    row2[2].metric(
        "Remaining Budget",
        _format_currency(budget["remaining_budget"], currency)
        if budget["budget_configured"]
        else "Not Set",
    )
    row2[3].metric("Upcoming Activities", len(upcoming))

    if budget["is_overrun"]:
        st.error(
            f"Budget Overrun Alert: Expenses exceed the total budget by "
            f"{_format_currency(budget['overrun_amount'], currency)}."
        )

    if conflicts["has_conflicts"]:
        st.warning(
            f"Schedule Conflict Alert: {conflicts['conflict_count']} overlapping "
            "activity pair(s) detected in your schedule."
        )

    st.divider()

    left_col, right_col = st.columns(2)
    with left_col:
        st.subheader("Upcoming Activities (IST)")
        if upcoming:
            upcoming_df = pd.DataFrame(upcoming)[
                ["id", "title", "activity_date", "start_time", "end_time"]
            ]
            upcoming_df.columns = ["ID", "Activity", "Date", "Start", "End"]
            st.dataframe(upcoming_df, use_container_width=True, hide_index=True)
        else:
            st.info("No upcoming activities scheduled from today onward.")

    with right_col:
        st.subheader("Pending Approvals")
        if pending_approvals:
            _render_pending_approval_cards(pending_approvals[:3], key_prefix="overview")
            if len(pending_approvals) > 3:
                st.caption(
                    f"Showing 3 of {len(pending_approvals)} pending approvals. "
                    "Open the Pending Approvals section to review all."
                )
        else:
            st.info("All proposed actions have been reviewed.")


def render_ai_chat(snapshot: Dict[str, Any]) -> None:
    """Section 2: AI Assistant Chat."""
    st.header("AI Assistant Chat")
    st.caption(
        "Ask DeskMate in plain English. Read-only queries run immediately; "
        "database changes are queued for your approval."
    )

    if not is_api_key_configured():
        st.error(
            "GEMINI_API_KEY is missing or still set to the placeholder value. "
            "Copy `.env.example` to `.env`, add your real `GEMINI_API_KEY`, and restart the app."
        )

    with st.expander("Example requests you can try", expanded=False):
        ex_cols = st.columns(2)
        for idx, example in enumerate(EXAMPLE_PROMPTS):
            with ex_cols[idx % 2]:
                if st.button(example, key=f"example_prompt_{idx}", use_container_width=True):
                    st.session_state["queued_chat_prompt"] = example
                    st.rerun()

    # Inline pending approvals right inside chat so users can approve immediately
    if snapshot["pending_approvals"]:
        with st.expander(
            f"Pending Approvals Waiting for Your Decision ({len(snapshot['pending_approvals'])})",
            expanded=True,
        ):
            _render_pending_approval_cards(snapshot["pending_approvals"], key_prefix="chat")

    # Render conversation history
    for msg in st.session_state["chat_history"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            meta = msg.get("meta") or {}
            if msg["role"] == "assistant" and (
                meta.get("ai_plan") or meta.get("executed_tools")
            ):
                with st.expander("Agent reasoning & tool execution details"):
                    if meta.get("ai_plan"):
                        st.markdown(f"**AI Plan:** {meta['ai_plan']}")
                    st.markdown(
                        f"**Tool Executions:** {meta.get('tool_executions', 0)} / 5"
                    )
                    if meta.get("limit_reached"):
                        st.warning("Maximum tool execution limit (5) reached.")
                    if meta.get("executed_tools"):
                        for step in meta["executed_tools"]:
                            st.markdown(f"- `{step['tool_name']}`")
                            st.json({"args": step["args"], "output": step["output"]})

    chat_ctrl_col1, _ = st.columns([1, 4])
    with chat_ctrl_col1:
        if st.session_state["chat_history"] and st.button("Clear Chat"):
            st.session_state["chat_history"] = []
            st.session_state["last_agent_run"] = None
            st.rerun()

    typed_prompt = st.chat_input(
        "Type a request (e.g., 'Show pending tasks and remaining budget')..."
    )
    queued_prompt = st.session_state.pop("queued_chat_prompt", None)
    user_prompt = typed_prompt or queued_prompt

    if user_prompt:
        prior_history = list(st.session_state["chat_history"])
        add_chat_message("user", user_prompt)

        with st.chat_message("user"):
            st.markdown(user_prompt)

        with st.chat_message("assistant"):
            with st.spinner("DeskMate is planning and running Gemini tools..."):
                try:
                    run_result = run_agent(
                        user_request=user_prompt,
                        chat_history=prior_history,
                    )
                except Exception as exc:
                    st.error(f"Unexpected agent error: {exc}")
                    add_chat_message("assistant", f"Unexpected error: {exc}")
                    st.rerun()
                    return

            if not run_result.success and run_result.error:
                st.error(run_result.final_response)
            else:
                st.markdown(run_result.final_response)

            meta = {
                "request_id": run_result.request_id,
                "ai_plan": run_result.ai_plan,
                "tool_executions": run_result.tool_executions,
                "limit_reached": run_result.limit_reached,
                "executed_tools": run_result.executed_tools,
                "error": run_result.error,
            }
            add_chat_message("assistant", run_result.final_response, meta=meta)
            st.session_state["last_agent_run"] = run_result.model_dump()

        st.rerun()


def render_task_manager(snapshot: Dict[str, Any]) -> None:
    """Section 3: Task Manager."""
    st.header("Task Manager")
    summary = snapshot["task_summary"]

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Tasks", summary["total"])
    c2.metric("Pending Tasks", summary["pending"])
    c3.metric("Completed Tasks", summary["completed"])

    with st.expander("Propose a New Task (Requires Approval)", expanded=False):
        with st.form("add_task_form", clear_on_submit=True):
            title = st.text_input("Task Title*", placeholder="Prepare event presentation")
            description = st.text_area("Description (optional)", height=70)
            due_date = st.text_input(
                "Due Date (optional)",
                placeholder="today, tomorrow, or YYYY-MM-DD",
            )
            submitted = st.form_submit_button("Queue Task for Approval", type="primary")
            if submitted:
                _queue_manual_write_for_approval(
                    tool_name="add_task",
                    raw_args={
                        "title": title,
                        "description": description,
                        "due_date": due_date or None,
                    },
                    source_label=f"UI Task Form: Add '{title}'",
                )

    st.subheader("Task List")
    status_filter = st.radio(
        "Filter by status",
        options=["all", "pending", "completed"],
        horizontal=True,
        format_func=lambda s: s.capitalize(),
    )

    try:
        filtered = list_tasks(status=status_filter)
        tasks = filtered["tasks"]
    except Exception as exc:
        st.error(f"Could not load tasks: {exc}")
        return

    if not tasks:
        st.info(f"No {status_filter} tasks found.")
        return

    for task in tasks:
        with st.container(border=True):
            col_info, col_action = st.columns([4, 1])
            with col_info:
                badge = "🟢 Completed" if task["status"] == "completed" else "🟡 Pending"
                st.markdown(f"**#{task['id']} — {task['title']}** ({badge})")
                if task.get("description"):
                    st.write(task["description"])
                due_text = task["due_date"] if task.get("due_date") else "No due date"
                st.caption(f"Due: {due_text} | Updated: {task['updated_at']}")
            with col_action:
                next_status = "completed" if task["status"] == "pending" else "pending"
                btn_label = (
                    "Propose Complete"
                    if next_status == "completed"
                    else "Propose Reopen"
                )
                if st.button(btn_label, key=f"task_toggle_{task['id']}", use_container_width=True):
                    _queue_manual_write_for_approval(
                        tool_name="update_task_status",
                        raw_args={"task_id": task["id"], "status": next_status},
                        source_label=f"UI Task Form: Mark task #{task['id']} as {next_status}",
                    )


def render_budget_management(snapshot: Dict[str, Any]) -> None:
    """Section 4: Budget Management."""
    st.header("Budget Management")
    budget = snapshot["budget"]
    currency = budget["currency"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Total Budget",
        _format_currency(budget["total_budget"], currency)
        if budget["budget_configured"]
        else "Not Set",
    )
    c2.metric("Total Expenses", _format_currency(budget["total_expenses"], currency))
    c3.metric(
        "Remaining Budget",
        _format_currency(budget["remaining_budget"], currency)
        if budget["budget_configured"]
        else "Not Set",
    )
    c4.metric("Expense Count", budget["expense_count"])

    if budget["is_overrun"]:
        st.error(
            f"Budget Overrun Detected! You are over budget by "
            f"{_format_currency(budget['overrun_amount'], currency)}."
        )
    elif budget["budget_configured"] and budget["total_budget"] > 0:
        used_ratio = min(budget["total_expenses"] / budget["total_budget"], 1.0)
        st.progress(used_ratio, text=f"Budget utilized: {used_ratio * 100:.1f}%")

    form_col1, form_col2 = st.columns(2)
    with form_col1:
        with st.expander("Propose Total Budget Update (Requires Approval)", expanded=False):
            with st.form("set_budget_form", clear_on_submit=True):
                total_budget = st.number_input(
                    "Total Budget Amount*",
                    min_value=1.0,
                    value=float(budget["total_budget"]) if budget["total_budget"] > 0 else 10000.0,
                    step=500.0,
                )
                curr = st.text_input("Currency", value=currency or "INR", max_chars=10)
                if st.form_submit_button("Queue Budget Update", type="primary"):
                    _queue_manual_write_for_approval(
                        tool_name="set_budget",
                        raw_args={"total_budget": total_budget, "currency": curr},
                        source_label=f"UI Budget Form: Set budget to {curr} {total_budget:,.2f}",
                    )

    with form_col2:
        with st.expander("Propose New Expense (Requires Approval)", expanded=False):
            with st.form("add_expense_form", clear_on_submit=True):
                exp_desc = st.text_input("Description*", placeholder="Decorations")
                exp_amount = st.number_input("Amount*", min_value=1.0, value=500.0, step=100.0)
                exp_cat = st.text_input("Category", value="General")
                exp_date = st.text_input(
                    "Date (optional, defaults to today IST)",
                    placeholder="today, tomorrow, or YYYY-MM-DD",
                )
                if st.form_submit_button("Queue Expense", type="primary"):
                    _queue_manual_write_for_approval(
                        tool_name="add_expense",
                        raw_args={
                            "description": exp_desc,
                            "amount": exp_amount,
                            "category": exp_cat,
                            "expense_date": exp_date or None,
                        },
                        source_label=f"UI Expense Form: '{exp_desc}' ({exp_amount:,.2f})",
                    )

    st.subheader("Recorded Expenses")
    expenses = budget.get("expenses", [])
    if expenses:
        exp_df = pd.DataFrame(expenses)[
            ["id", "expense_date", "description", "category", "amount"]
        ]
        exp_df.columns = ["ID", "Date (IST)", "Description", "Category", f"Amount ({currency})"]
        st.dataframe(exp_df, use_container_width=True, hide_index=True)
    else:
        st.info("No expenses recorded yet.")


def render_schedule_planner(snapshot: Dict[str, Any]) -> None:
    """Section 5: Schedule Planner."""
    st.header("Schedule Planner")
    st.caption("All dates and times use the Asia/Kolkata (IST) timezone.")

    conflicts = snapshot["conflicts"]
    if conflicts["has_conflicts"]:
        st.warning(
            f"Detected {conflicts['conflict_count']} scheduling conflict(s) across existing activities:"
        )
        for pair in conflicts["overlapping_pairs"]:
            a1 = pair["activity_1"]
            a2 = pair["activity_2"]
            st.markdown(
                f"- **{pair['activity_date']}**: `{a1['title']}` ({a1['start_time']}–{a1['end_time']}) "
                f"overlaps with `{a2['title']}` ({a2['start_time']}–{a2['end_time']})"
            )
    else:
        st.success("No scheduling conflicts found in your current schedule.")

    col_add, col_check = st.columns(2)
    with col_add:
        with st.expander("Propose New Scheduled Activity (Requires Approval)", expanded=False):
            with st.form("add_activity_form", clear_on_submit=True):
                act_title = st.text_input("Activity Title*", placeholder="Team Sync Meeting")
                act_date = st.text_input(
                    "Date*",
                    placeholder="today, tomorrow, or YYYY-MM-DD",
                )
                act_start = st.text_input("Start Time*", placeholder="3:00 PM or 15:00")
                act_end = st.text_input("End Time*", placeholder="4:00 PM or 16:00")
                act_desc = st.text_area("Notes (optional)", height=70)
                if st.form_submit_button("Queue Activity for Approval", type="primary"):
                    _queue_manual_write_for_approval(
                        tool_name="add_activity",
                        raw_args={
                            "title": act_title,
                            "activity_date": act_date,
                            "start_time": act_start,
                            "end_time": act_end,
                            "description": act_desc,
                        },
                        source_label=(
                            f"UI Schedule Form: '{act_title}' on {act_date} "
                            f"({act_start}–{act_end})"
                        ),
                    )

    with col_check:
        with st.expander("Check Proposed Time Slot for Conflicts (Read-Only)", expanded=False):
            with st.form("check_slot_form"):
                slot_date = st.text_input(
                    "Date*",
                    value=snapshot["today_ist"],
                    placeholder="today, tomorrow, or YYYY-MM-DD",
                )
                slot_start = st.text_input("Start Time*", placeholder="15:00 or 3 PM")
                slot_end = st.text_input("End Time*", placeholder="16:00 or 4 PM")
                if st.form_submit_button("Check Conflicts"):
                    try:
                        slot_result = check_schedule_conflicts(
                            activity_date=slot_date,
                            start_time=slot_start,
                            end_time=slot_end,
                        )
                        if slot_result["has_conflicts"]:
                            st.warning(
                                f"Slot conflicts with {slot_result['conflict_count']} existing activity(ies):"
                            )
                            for c in slot_result["conflicting_activities"]:
                                st.write(
                                    f"- **{c['title']}** ({c['start_time']}–{c['end_time']})"
                                )
                        else:
                            checked = slot_result["checked_slot"]
                            st.success(
                                f"Slot {checked['activity_date']} "
                                f"{checked['start_time']}–{checked['end_time']} IST is free!"
                            )
                    except Exception as exc:
                        st.error(f"Could not check slot: {exc}")

    st.subheader("Scheduled Activities")
    filter_date = st.text_input(
        "Filter by date (leave blank to view all)",
        placeholder="today, tomorrow, or YYYY-MM-DD",
    )

    try:
        schedule_view = view_activities(activity_date=filter_date or None)
        activities = schedule_view["activities"]
    except Exception as exc:
        st.error(f"Invalid date filter: {exc}")
        return

    if activities:
        act_df = pd.DataFrame(activities)[
            ["id", "activity_date", "start_time", "end_time", "title", "description"]
        ]
        act_df.columns = ["ID", "Date (IST)", "Start", "End", "Title", "Notes"]
        st.dataframe(act_df, use_container_width=True, hide_index=True)
    else:
        st.info("No scheduled activities found.")



def render_pending_approvals(snapshot: Dict[str, Any]) -> None:
    """Section 6: Pending Approvals."""
    st.header("Pending Approvals")
    st.caption(
        "All database-changing actions proposed by Gemini (or UI forms) appear here "
        "and persist across page reloads until approved or rejected."
    )

    st.subheader(f"Awaiting Decision ({len(snapshot['pending_approvals'])})")
    _render_pending_approval_cards(
        snapshot["pending_approvals"],
        key_prefix="approvals",
    )

    # Display actions currently being executed.
    processing = snapshot["processing_approvals"]
    if processing:
        st.divider()
        st.subheader(f"Currently Processing ({len(processing)})")
        st.info(
            "These actions have been claimed for execution. "
            "Please do not retry them while they are processing."
        )

        processing_df = pd.DataFrame(processing)[
            ["id", "action_summary", "tool_name", "created_at"]
        ]
        processing_df.columns = [
            "ID",
            "Action",
            "Tool",
            "Requested At",
        ]
        st.dataframe(
            processing_df,
            use_container_width=True,
            hide_index=True,
        )

    # Exclude pending and processing actions from resolved decisions.
    resolved = [
        item
        for item in snapshot["all_approvals"]
        if item["status"] not in ("pending", "processing")
    ]

    if resolved:
        st.divider()
        st.subheader("Recent Approval Decisions")
        resolved_df = pd.DataFrame(resolved)[
            ["id", "action_summary", "tool_name", "status", "created_at", "resolved_at"]
        ]
        resolved_df.columns = [
            "ID",
            "Action",
            "Tool",
            "Decision",
            "Requested At",
            "Resolved At",
        ]
        st.dataframe(resolved_df, use_container_width=True, hide_index=True)



def render_execution_history(snapshot: Dict[str, Any]) -> None:
    """Section 7: Execution History."""
    st.header("Execution History")
    st.caption(
        "Full audit trail showing user requests, AI-generated plans, selected tools, "
        "arguments, outputs, errors, and approval statuses."
    )

    logs = snapshot["execution_logs"]
    if not logs:
        st.info("No execution history recorded yet. Try sending a message in AI Assistant Chat.")
        return

    status_options = ["all"] + sorted({log["execution_status"] for log in logs})
    selected_status = st.selectbox("Filter by execution status", options=status_options)

    filtered_logs = (
        logs
        if selected_status == "all"
        else [log for log in logs if log["execution_status"] == selected_status]
    )

    summary_rows = [
        {
            "Log ID": log["id"],
            "Request ID": log["request_id"],
            "User Request": log["user_request"],
            "Tool": log["tool_name"],
            "Execution Status": log["execution_status"],
            "Approval Status": log["approval_status"],
            "Timestamp": log["created_at"],
        }
        for log in filtered_logs
    ]
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    st.subheader("Detailed Execution Logs")
    for log in filtered_logs[:25]:
        title = (
            f"Log #{log['id']} | `{log['tool_name']}` | "
            f"Status: `{log['execution_status']}` | Approval: `{log['approval_status']}`"
        )
        with st.expander(title):
            st.write(f"**Original Request:** {log['user_request']}")
            st.write(f"**AI Plan:** {log['ai_plan'] or 'N/A'}")
            st.write(f"**Timestamp:** {log['created_at']} | **Request ID:** `{log['request_id']}`")
            if log.get("error_message"):
                st.error(f"Error: {log['error_message']}")

            arg_col, out_col = st.columns(2)
            with arg_col:
                st.markdown("**Tool Arguments**")
                try:
                    st.json(json.loads(log["tool_args_json"]))
                except Exception:
                    st.code(log["tool_args_json"] or "{}")
            with out_col:
                st.markdown("**Tool Output**")
                if log.get("tool_output_json"):
                    try:
                        st.json(json.loads(log["tool_output_json"]))
                    except Exception:
                        st.code(log["tool_output_json"])
                else:
                    st.caption("No output recorded.")


# ---------------------------------------------------------------------------
# Main Application Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    """Initialize state, load live SQLite snapshot, and render the active section."""
    initialize_session_state()

    try:
        snapshot = get_dashboard_snapshot()
    except Exception as exc:
        st.error(f"Database initialization or read error: {exc}")
        return

    with st.sidebar:
        st.title("DeskMate")
        st.caption("AI-Powered Operations Assistant")

        selected_section = st.radio(
            "Navigation",
            options=SECTIONS,
            key="selected_section",
        )

        st.divider()
        pending_count = len(snapshot["pending_approvals"])
        if pending_count > 0:
            st.warning(f"{pending_count} pending approval(s) waiting")
        else:
            st.success("0 pending approvals")

        if is_api_key_configured():
            st.info(f"Gemini Model: `{get_gemini_model()}`")
        else:
            st.error("GEMINI_API_KEY not configured")

        ist_now = get_ist_now()
        st.caption(f"IST Time: {ist_now.strftime('%Y-%m-%d %H:%M')}")

    _show_action_feedback()

    if selected_section == "Overview Dashboard":
        render_overview(snapshot)
    elif selected_section == "AI Assistant Chat":
        render_ai_chat(snapshot)
    elif selected_section == "Task Manager":
        render_task_manager(snapshot)
    elif selected_section == "Budget Management":
        render_budget_management(snapshot)
    elif selected_section == "Schedule Planner":
        render_schedule_planner(snapshot)
    elif selected_section == "Pending Approvals":
        render_pending_approvals(snapshot)
    elif selected_section == "Execution History":
        render_execution_history(snapshot)


if __name__ == "__main__":
    main()