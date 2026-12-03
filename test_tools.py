"""Automated backend unit tests for DeskMate tools, database isolation, and validators.

All tests use pytest's `tmp_path` fixture to create an isolated temporary SQLite
database per test function. Real `deskmate.db` and external APIs (Gemini) are
never accessed.
"""

from datetime import timedelta
import pytest
from pydantic import ValidationError

from database.db import init_db
from tools.budget_tool import add_expense, get_budget_summary, set_budget
from tools.schedule_tool import (
    add_activity,
    check_schedule_conflicts,
    times_overlap,
    view_activities,
)
from tools.task_tool import add_task, list_tasks, update_task_status
from utils.validators import (
    AddActivityInput,
    AddExpenseInput,
    AddTaskInput,
    CheckScheduleConflictsInput,
    SetBudgetInput,
    ToolValidationError,
    UpdateTaskStatusInput,
    get_ist_now,
    parse_date_input,
    parse_time_input,
    validate_tool_arguments,
)


@pytest.fixture()
def temp_db(tmp_path) -> str:
    """Provide an isolated temporary SQLite database path for a single test."""
    db_file = tmp_path / "test_deskmate.db"
    init_db(str(db_file))
    return str(db_file)


# ---------------------------------------------------------------------------
# A. Task Manager Tests
# ---------------------------------------------------------------------------


def test_add_and_retrieve_tasks(temp_db: str) -> None:
    """Adding tasks stores them in SQLite and list_tasks filters accurately."""
    created_1 = add_task(
        title="  Prepare event presentation  ",
        description="Include Q4 metrics",
        due_date="tomorrow",
        db_path=temp_db,
    )
    created_2 = add_task(
        title="Book conference room",
        db_path=temp_db,
    )

    assert created_1["success"] is True
    assert created_1["task"]["title"] == "Prepare event presentation"
    assert created_1["task"]["status"] == "pending"
    expected_tomorrow = (get_ist_now().date() + timedelta(days=1)).strftime("%Y-%m-%d")
    assert created_1["task"]["due_date"] == expected_tomorrow
    assert created_2["success"] is True

    all_tasks = list_tasks(status="all", db_path=temp_db)
    assert all_tasks["success"] is True
    assert all_tasks["count"] == 2
    assert all_tasks["summary"] == {"total": 2, "pending": 2, "completed": 0}

    pending_only = list_tasks(status="pending", db_path=temp_db)
    assert pending_only["count"] == 2

    completed_only = list_tasks(status="completed", db_path=temp_db)
    assert completed_only["count"] == 0
    assert completed_only["tasks"] == []


def test_update_task_status_complete_and_reopen(temp_db: str) -> None:
    """Tasks can be marked completed and reopened back to pending."""
    created = add_task(title="Send invites", db_path=temp_db)
    task_id = created["task"]["id"]

    completed = update_task_status(task_id=task_id, status="completed", db_path=temp_db)
    assert completed["success"] is True
    assert completed["task"]["status"] == "completed"

    completed_list = list_tasks(status="completed", db_path=temp_db)
    assert completed_list["count"] == 1
    assert completed_list["summary"] == {"total": 1, "pending": 0, "completed": 1}

    reopened = update_task_status(task_id=task_id, status="pending", db_path=temp_db)
    assert reopened["success"] is True
    assert reopened["task"]["status"] == "pending"


def test_update_task_status_nonexistent_id(temp_db: str) -> None:
    """Updating a missing task ID returns a clear failure dictionary."""
    result = update_task_status(task_id=9999, status="completed", db_path=temp_db)
    assert result["success"] is False
    assert "9999" in result["error"]


def test_task_invalid_inputs(temp_db: str) -> None:
    """Invalid task arguments raise ValidationError before touching SQLite."""
    with pytest.raises(ValidationError):
        add_task(title="   ", db_path=temp_db)

    with pytest.raises(ValidationError):
        list_tasks(status="archived", db_path=temp_db)

    with pytest.raises(ValidationError):
        update_task_status(task_id=0, status="completed", db_path=temp_db)

    with pytest.raises(ValidationError):
        update_task_status(task_id=1, status="in_progress", db_path=temp_db)


# ---------------------------------------------------------------------------
# B. Budget Manager Tests
# ---------------------------------------------------------------------------


def test_budget_default_unconfigured_summary(temp_db: str) -> None:
    """Budget summary reports unconfigured defaults when no budget is set."""
    summary = get_budget_summary(db_path=temp_db)
    assert summary["success"] is True
    assert summary["budget_configured"] is False
    assert summary["currency"] == "INR"
    assert summary["total_budget"] == 0.0
    assert summary["total_expenses"] == 0.0
    assert summary["remaining_budget"] == 0.0
    assert summary["is_overrun"] is False
    assert summary["expenses"] == []


def test_set_budget_and_add_expenses_calculations(temp_db: str) -> None:
    """Setting budget and recording expenses calculates remaining budget accurately."""
    budget_res = set_budget(total_budget=10000, currency="inr", db_path=temp_db)
    assert budget_res["success"] is True
    assert budget_res["budget_configured"] is True
    assert budget_res["currency"] == "INR"
    assert budget_res["total_budget"] == 10000.0

    exp_1 = add_expense(
        description="Decorations",
        amount=2000,
        category="Events",
        expense_date="today",
        db_path=temp_db,
    )
    assert exp_1["success"] is True
    assert exp_1["expense"]["description"] == "Decorations"
    assert exp_1["budget_summary"]["total_expenses"] == 2000.0
    assert exp_1["budget_summary"]["remaining_budget"] == 8000.0
    assert exp_1["budget_summary"]["is_overrun"] is False

    exp_2 = add_expense(
        description="Catering advance",
        amount=3500.50,
        db_path=temp_db,
    )
    assert exp_2["success"] is True
    assert exp_2["budget_summary"]["total_expenses"] == 5500.50
    assert exp_2["budget_summary"]["remaining_budget"] == 4499.50

    summary = get_budget_summary(include_expenses=True, db_path=temp_db)
    assert summary["expense_count"] == 2
    assert len(summary["expenses"]) == 2

    summary_no_list = get_budget_summary(include_expenses=False, db_path=temp_db)
    assert "expenses" not in summary_no_list


def test_budget_overrun_detection_and_budget_update(temp_db: str) -> None:
    """Exceeding total budget sets is_overrun=True and reports exact overrun_amount."""
    set_budget(total_budget=5000, db_path=temp_db)
    exp = add_expense(description="Audio equipment", amount=6500, db_path=temp_db)

    summary = exp["budget_summary"]
    assert summary["is_overrun"] is True
    assert summary["overrun_amount"] == 1500.0
    assert summary["remaining_budget"] == -1500.0
    assert "overrun" in exp["message"].lower()

    # Raising the total budget clears the overrun
    updated = set_budget(total_budget=8000, db_path=temp_db)
    assert updated["total_budget"] == 8000.0
    assert updated["is_overrun"] is False
    assert updated["remaining_budget"] == 1500.0


def test_budget_and_expense_invalid_amounts(temp_db: str) -> None:
    """Zero, negative, or empty expense/budget inputs raise ValidationError."""
    with pytest.raises(ValidationError):
        set_budget(total_budget=0, db_path=temp_db)

    with pytest.raises(ValidationError):
        set_budget(total_budget=-500, db_path=temp_db)

    with pytest.raises(ValidationError):
        add_expense(description="Snacks", amount=0, db_path=temp_db)

    with pytest.raises(ValidationError):
        add_expense(description="Snacks", amount=-100, db_path=temp_db)

    with pytest.raises(ValidationError):
        add_expense(description="   ", amount=250, db_path=temp_db)


# ---------------------------------------------------------------------------
# C. Schedule Manager Tests
# ---------------------------------------------------------------------------


def test_add_and_view_activities(temp_db: str) -> None:
    """Adding activities normalizes IST date/time and lists them in chronological order."""
    res_afternoon = add_activity(
        title="Client Demo",
        activity_date="tomorrow",
        start_time="3:00 PM",
        end_time="4:00 PM",
        description="Product walkthrough",
        db_path=temp_db,
    )
    res_morning = add_activity(
        title="Morning Standup",
        activity_date="tomorrow",
        start_time="09:30",
        end_time="10:00",
        db_path=temp_db,
    )

    assert res_afternoon["success"] is True
    assert res_afternoon["has_conflict"] is False
    assert res_afternoon["activity"]["start_time"] == "15:00"
    assert res_afternoon["activity"]["end_time"] == "16:00"
    assert res_morning["success"] is True

    listed = view_activities(activity_date="tomorrow", db_path=temp_db)
    assert listed["success"] is True
    assert listed["timezone"] == "Asia/Kolkata"
    assert listed["count"] == 2
    assert [item["title"] for item in listed["activities"]] == [
        "Morning Standup",
        "Client Demo",
    ]


def test_times_overlap_helper() -> None:
    """Back-to-back intervals do not overlap, while intersecting intervals do."""
    assert times_overlap("14:00", "15:00", "15:00", "16:00") is False
    assert times_overlap("15:00", "16:00", "14:00", "15:00") is False
    assert times_overlap("14:00", "15:30", "15:00", "16:00") is True
    assert times_overlap("15:00", "16:00", "15:15", "15:45") is True


def test_schedule_conflict_detection_modes(temp_db: str) -> None:
    """Conflict detection works in both proposed-slot mode and schedule-scan mode."""
    first = add_activity(
        title="Design Review",
        activity_date="2026-12-10",
        start_time="14:00",
        end_time="15:30",
        db_path=temp_db,
    )
    assert first["has_conflict"] is False

    # Back-to-back slot should be free
    free_slot = check_schedule_conflicts(
        activity_date="2026-12-10",
        start_time="15:30",
        end_time="16:30",
        db_path=temp_db,
    )
    assert free_slot["mode"] == "proposed_slot"
    assert free_slot["has_conflicts"] is False
    assert free_slot["conflict_count"] == 0

    # Overlapping proposed slot should detect Design Review
    busy_slot = check_schedule_conflicts(
        activity_date="2026-12-10",
        start_time="3:00 PM",
        end_time="4:00 PM",
        db_path=temp_db,
    )
    assert busy_slot["has_conflicts"] is True
    assert busy_slot["conflict_count"] == 1
    assert busy_slot["conflicting_activities"][0]["title"] == "Design Review"

    # Adding an overlapping activity reports conflict and appears in full scan
    second = add_activity(
        title="Vendor Call",
        activity_date="2026-12-10",
        start_time="15:00",
        end_time="16:00",
        db_path=temp_db,
    )
    assert second["has_conflict"] is True
    assert len(second["conflicting_activities"]) == 1

    scan = check_schedule_conflicts(db_path=temp_db)
    assert scan["mode"] == "existing_schedule"
    assert scan["has_conflicts"] is True
    assert scan["conflict_count"] == 1
    pair = scan["overlapping_pairs"][0]
    assert {pair["activity_1"]["title"], pair["activity_2"]["title"]} == {
        "Design Review",
        "Vendor Call",
    }


def test_schedule_invalid_dates_or_times(temp_db: str) -> None:
    """Missing or invalid dates/times and end <= start raise ValidationError."""
    with pytest.raises(ValidationError):
        add_activity(
            title="Bad date meeting",
            activity_date="next friday",
            start_time="10:00",
            end_time="11:00",
            db_path=temp_db,
        )

    with pytest.raises(ValidationError):
        add_activity(
            title="Invalid time meeting",
            activity_date="today",
            start_time="25:00",
            end_time="26:00",
            db_path=temp_db,
        )

    with pytest.raises(ValidationError):
        add_activity(
            title="Reversed times",
            activity_date="today",
            start_time="16:00",
            end_time="15:00",
            db_path=temp_db,
        )

    with pytest.raises(ValidationError):
        add_activity(
            title="Zero-length meeting",
            activity_date="today",
            start_time="15:00",
            end_time="15:00",
            db_path=temp_db,
        )


# ---------------------------------------------------------------------------
# D. Validation Tests
# ---------------------------------------------------------------------------


def test_date_and_time_parsers_valid_and_invalid() -> None:
    """Date and time helpers normalize valid inputs and reject bad formats."""
    today_str = get_ist_now().date().strftime("%Y-%m-%d")
    tomorrow_str = (get_ist_now().date() + timedelta(days=1)).strftime("%Y-%m-%d")
    yesterday_str = (get_ist_now().date() - timedelta(days=1)).strftime("%Y-%m-%d")

    assert parse_date_input("today") == today_str
    assert parse_date_input("TOMORROW") == tomorrow_str
    assert parse_date_input("yesterday") == yesterday_str
    assert parse_date_input("25-12-2026") == "2026-12-25"
    assert parse_date_input("2026/12/25") == "2026-12-25"

    assert parse_time_input("3 PM") == "15:00"
    assert parse_time_input("3:30 pm") == "15:30"
    assert parse_time_input("12:00 AM") == "00:00"
    assert parse_time_input("9:05") == "09:05"

    with pytest.raises(ValueError):
        parse_date_input("")

    with pytest.raises(ValueError):
        parse_date_input("not-a-date")

    with pytest.raises(ValueError):
        parse_time_input("")

    with pytest.raises(ValueError):
        parse_time_input("99:99")


def test_pydantic_models_valid_and_edge_cases() -> None:
    """Direct Pydantic models accept valid inputs and reject missing/bad types."""
    task = AddTaskInput(title="  Draft agenda ", due_date="today")
    assert task.title == "Draft agenda"
    assert task.description == ""

    budget = SetBudgetInput(total_budget=15000, currency=" usd ")
    assert budget.total_budget == 15000.0
    assert budget.currency == "USD"

    expense = AddExpenseInput(description="Markers", amount=120.5)
    assert expense.category == "General"
    assert expense.expense_date == get_ist_now().date().strftime("%Y-%m-%d")

    activity = AddActivityInput(
        title="Planning",
        activity_date="today",
        start_time="10 AM",
        end_time="11:30 AM",
    )
    assert activity.start_time == "10:00"
    assert activity.end_time == "11:30"

    # Missing required fields
    with pytest.raises(ValidationError):
        AddTaskInput()  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        AddActivityInput(title="Only title")  # type: ignore[call-arg]

    # Invalid data types
    with pytest.raises(ValidationError):
        AddTaskInput(title=12345)  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        UpdateTaskStatusInput(task_id="abc", status="completed")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        SetBudgetInput(total_budget="ten thousand")  # type: ignore[arg-type]

    # Partial time slot check requires activity_date and both start/end times
    with pytest.raises(ValidationError):
        CheckScheduleConflictsInput(activity_date="today", start_time="10:00")

    with pytest.raises(ValidationError):
        CheckScheduleConflictsInput(start_time="10:00", end_time="11:00")


def test_validate_tool_arguments_dispatcher() -> None:
    """Central validator accepts known tools and raises ToolValidationError otherwise."""
    validated = validate_tool_arguments(
        "add_expense",
        {"description": "Coffee", "amount": 150},
    )
    assert isinstance(validated, AddExpenseInput)
    assert validated.amount == 150.0

    with pytest.raises(ToolValidationError):
        validate_tool_arguments("delete_all_tables", {})

    with pytest.raises(ToolValidationError):
        validate_tool_arguments("add_task", {"title": ""})

    with pytest.raises(ToolValidationError):
        validate_tool_arguments("set_budget", {"total_budget": -10})
