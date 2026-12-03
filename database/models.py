"""Pydantic models representing DeskMate database entities.

These models give beginners a clear view of the shape of every record
stored in SQLite and returned by tools.
"""

from typing import Literal, Optional
from pydantic import BaseModel


class TaskRecord(BaseModel):
    """Represents a row in the `tasks` table."""

    id: int
    title: str
    description: str = ""
    status: Literal["pending", "completed"]
    due_date: Optional[str] = None
    created_at: str
    updated_at: str


class BudgetSettingRecord(BaseModel):
    """Represents a row in the `budget_settings` table."""

    id: int
    total_budget: float
    currency: str = "INR"
    updated_at: str


class ExpenseRecord(BaseModel):
    """Represents a row in the `expenses` table."""

    id: int
    description: str
    amount: float
    category: str = "General"
    expense_date: str
    created_at: str


class ScheduleActivityRecord(BaseModel):
    """Represents a row in the `schedule_activities` table."""

    id: int
    title: str
    description: str = ""
    activity_date: str
    start_time: str
    end_time: str
    created_at: str


class PendingApprovalRecord(BaseModel):
    """Represents a row in the `pending_approvals` table."""

    id: int
    request_id: str
    user_request: str
    ai_plan: str = ""
    tool_name: str
    tool_args_json: str
    action_summary: str
    status: Literal["pending", "approved", "rejected"]
    result_json: Optional[str] = None
    error_message: Optional[str] = None
    created_at: str
    resolved_at: Optional[str] = None


class ExecutionLogRecord(BaseModel):
    """Represents a row in the `execution_logs` table."""

    id: int
    request_id: str
    user_request: str
    ai_plan: str = ""
    tool_name: str
    tool_args_json: str
    tool_output_json: Optional[str] = None
    execution_status: str
    error_message: Optional[str] = None
    approval_status: str
    created_at: str
