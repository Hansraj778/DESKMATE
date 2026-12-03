
"""Tests for the pending approvals database migration."""

import sqlite3

from database.db import init_db


def test_old_database_migrates_and_preserves_records(tmp_path):
    db_path = str(tmp_path / "old_database.db")

    # Create an older version of the pending_approvals table.
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE pending_approvals (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            request_id TEXT NOT NULL,
            user_request TEXT NOT NULL,
            ai_plan TEXT NOT NULL DEFAULT '',
            tool_name TEXT NOT NULL,
            tool_args_json TEXT NOT NULL,
            action_summary TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending'
                CHECK (status IN ('pending', 'approved', 'rejected')),
            result_json TEXT,
            error_message TEXT,
            created_at TEXT NOT NULL,
            resolved_at TEXT
        )
        """
    )

    conn.execute(
        """
        INSERT INTO pending_approvals (
            request_id, user_request, ai_plan, tool_name,
            tool_args_json, action_summary, status, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "test-123",
            "Add an expense",
            "Create expense",
            "add_expense",
            '{"amount": 100}',
            "Add expense of 100",
            "pending",
            "2026-12-03T10:00:00",
        ),
    )
    conn.commit()
    conn.close()

    # Run migration.
    init_db(db_path)

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row

    # Verify the original record was preserved.
    row = conn.execute(
        "SELECT * FROM pending_approvals WHERE request_id = ?",
        ("test-123",),
    ).fetchone()

    assert row is not None
    assert row["status"] == "pending"
    assert row["tool_name"] == "add_expense"

    # Verify the new processing status is accepted.
    conn.execute(
        """
        UPDATE pending_approvals
        SET status = 'processing'
        WHERE request_id = ?
        """,
        ("test-123",),
    )
    conn.commit()

    row = conn.execute(
        "SELECT status FROM pending_approvals WHERE request_id = ?",
        ("test-123",),
    ).fetchone()

    assert row["status"] == "processing"
    conn.close()

    # Verify running the migration again is safe.
    init_db(db_path)
