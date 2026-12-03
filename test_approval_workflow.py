
"""Tests for DeskMate's approval and rejection workflow."""

import sqlite3

import agent.executor as executor
from database.db import init_db


def create_test_approval(db_path):
    return executor.create_pending_approval(
        request_id="test-request-001",
        user_request="Create a test task",
        ai_plan="Add one task",
        tool_name="add_task",
        tool_args={
            "title": "Test approval task",
            "description": "Testing approval workflow",
            "due_date": None,
        },
        db_path=db_path,
    )


def get_approval_status(db_path, approval_id):
    conn = sqlite3.connect(db_path)
    row = conn.execute(
        "SELECT status FROM pending_approvals WHERE id = ?",
        (approval_id,),
    ).fetchone()
    conn.close()
    return row[0]


def test_approval_executes_only_once(tmp_path, monkeypatch):
    db_path = str(tmp_path / "approval_test.db")
    init_db(db_path)

    execution_calls = []

    def fake_add_task(**kwargs):
        execution_calls.append(kwargs)
        return {"success": True, "message": "Test task created"}

    monkeypatch.setitem(
        executor.TOOL_REGISTRY,
        "add_task",
        fake_add_task,
    )

    approval = create_test_approval(db_path)
    approval_id = approval["id"]

    first_result = executor.approve_pending_action(
        approval_id,
        db_path=db_path,
    )

    assert first_result["success"] is True
    assert len(execution_calls) == 1
    assert get_approval_status(db_path, approval_id) == "approved"

    second_result = executor.approve_pending_action(
        approval_id,
        db_path=db_path,
    )

    assert second_result["success"] is False
    assert len(execution_calls) == 1


def test_rejected_approval_cannot_be_executed(tmp_path, monkeypatch):
    db_path = str(tmp_path / "rejection_test.db")
    init_db(db_path)

    execution_calls = []

    def fake_add_task(**kwargs):
        execution_calls.append(kwargs)
        return {"success": True, "message": "Test task created"}

    monkeypatch.setitem(
        executor.TOOL_REGISTRY,
        "add_task",
        fake_add_task,
    )

    approval = create_test_approval(db_path)
    approval_id = approval["id"]

    rejection_result = executor.reject_pending_action(
        approval_id,
        db_path=db_path,
    )

    assert rejection_result["success"] is True
    assert get_approval_status(db_path, approval_id) == "rejected"

    approval_result = executor.approve_pending_action(
        approval_id,
        db_path=db_path,
    )

    assert approval_result["success"] is False
    assert len(execution_calls) == 0
    assert get_approval_status(db_path, approval_id) == "rejected"
