"""Streamlit session state and dashboard snapshot helpers for DeskMate.

Keeps UI state organized in `st.session_state` while loading persistent
records (tasks, budget, schedule, approvals, logs) directly from SQLite so
pending approvals and data always survive Streamlit reruns.
"""

import os
from typing import Any, Dict, List, Optional
from dotenv import load_dotenv
import streamlit as st

from agent.executor import get_execution_logs, get_pending_approvals
from database.db import init_db
from tools.budget_tool import get_budget_summary
from tools.schedule_tool import check_schedule_conflicts, view_activities
from tools.task_tool import list_tasks
from utils.validators import get_ist_now


def initialize_session_state(db_path: Optional[str] = None) -> None:
    """Initialize required Streamlit session state keys and the SQLite database."""
    if not st.session_state.get("db_initialized"):
        init_db(db_path)
        st.session_state["db_initialized"] = True

    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []

    if "last_agent_run" not in st.session_state:
        st.session_state["last_agent_run"] = None

    if "action_feedback" not in st.session_state:
        st.session_state["action_feedback"] = None


def is_api_key_configured() -> bool:
    """Return True if GEMINI_API_KEY is set and not the example placeholder."""
    load_dotenv(override=False)
    key = os.getenv("GEMINI_API_KEY", "").strip()
    return bool(key and key != "your_gemini_api_key_here")


def add_chat_message(
    role: str,
    content: str,
    meta: Optional[Dict[str, Any]] = None,
) -> None:
    """Append a message to Streamlit's chat history."""
    st.session_state["chat_history"].append(
        {
            "role": role,
            "content": content,
            "meta": meta or {},
        }
    )


def get_dashboard_snapshot(db_path: Optional[str] = None) -> Dict[str, Any]:
    """Load fresh metrics and records from SQLite for the Streamlit UI."""
    init_db(db_path)

    tasks_data = list_tasks(status="all", db_path=db_path)
    budget_data = get_budget_summary(include_expenses=True, db_path=db_path)
    schedule_data = view_activities(db_path=db_path)
    conflict_data = check_schedule_conflicts(db_path=db_path)
    pending_approvals = get_pending_approvals(status="pending", db_path=db_path)
    processing_approvals = get_pending_approvals(
        status="processing",
        db_path=db_path,
    )
    all_approvals = get_pending_approvals(status="all", db_path=db_path)
    execution_logs = get_execution_logs(limit=100, db_path=db_path)

    today_ist = get_ist_now().date().strftime("%Y-%m-%d")
    upcoming_activities: List[Dict[str, Any]] = [
        item
        for item in schedule_data["activities"]
        if item["activity_date"] >= today_ist
    ]

    return {
        "today_ist": today_ist,
        "task_summary": tasks_data["summary"],
        "tasks": tasks_data["tasks"],
        "budget": budget_data,
        "activities": schedule_data["activities"],
        "upcoming_activities": upcoming_activities,
        "conflicts": conflict_data,
        "pending_approvals": pending_approvals,
        "processing_approvals": processing_approvals,
        "all_approvals": all_approvals,
        "execution_logs": execution_logs,
    }
