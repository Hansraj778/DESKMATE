"""Tool 1: Task Manager backed by SQLite.

Provides functions to add tasks, list tasks (all/pending/completed),
and update task status.
"""

from typing import Any, Dict, List, Optional
from database.db import db_transaction, get_connection, get_ist_timestamp, init_db
from utils.validators import AddTaskInput, ListTasksInput, UpdateTaskStatusInput


def add_task(
    title: str,
    description: str = "",
    due_date: Optional[str] = None,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Insert a new pending task into SQLite and return the created record."""
    validated = AddTaskInput(title=title, description=description, due_date=due_date)
    init_db(db_path)
    now = get_ist_timestamp()

    with db_transaction(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO tasks (title, description, status, due_date, created_at, updated_at)
            VALUES (?, ?, 'pending', ?, ?, ?)
            """,
            (validated.title, validated.description, validated.due_date, now, now),
        )
        task_id = cursor.lastrowid
        row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()

    task_dict = dict(row)
    return {
        "success": True,
        "message": f"Task #{task_id} '{task_dict['title']}' added as pending.",
        "task": task_dict,
    }


def list_tasks(
    status: str = "all",
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Retrieve tasks from SQLite, optionally filtered by status."""
    validated = ListTasksInput(status=status)
    init_db(db_path)

    conn = get_connection(db_path)
    try:
        if validated.status == "all":
            rows = conn.execute(
                "SELECT * FROM tasks ORDER BY CASE status WHEN 'pending' THEN 0 ELSE 1 END, id DESC"
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM tasks WHERE status = ? ORDER BY id DESC",
                (validated.status,),
            ).fetchall()

        count_row = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                COALESCE(SUM(CASE WHEN status = 'pending' THEN 1 ELSE 0 END), 0) AS pending,
                COALESCE(SUM(CASE WHEN status = 'completed' THEN 1 ELSE 0 END), 0) AS completed
            FROM tasks
            """
        ).fetchone()
    finally:
        conn.close()

    tasks: List[Dict[str, Any]] = [dict(row) for row in rows]
    return {
        "success": True,
        "filter_status": validated.status,
        "count": len(tasks),
        "summary": {
            "total": int(count_row["total"]),
            "pending": int(count_row["pending"]),
            "completed": int(count_row["completed"]),
        },
        "tasks": tasks,
    }


def update_task_status(
    task_id: int,
    status: str,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Update an existing task's status ('pending' or 'completed')."""
    validated = UpdateTaskStatusInput(task_id=task_id, status=status)
    init_db(db_path)
    now = get_ist_timestamp()

    with db_transaction(db_path) as conn:
        existing = conn.execute(
            "SELECT * FROM tasks WHERE id = ?", (validated.task_id,)
        ).fetchone()
        if existing is None:
            return {
                "success": False,
                "error": f"Task with ID {validated.task_id} was not found.",
            }

        conn.execute(
            "UPDATE tasks SET status = ?, updated_at = ? WHERE id = ?",
            (validated.status, now, validated.task_id),
        )
        updated = conn.execute(
            "SELECT * FROM tasks WHERE id = ?", (validated.task_id,)
        ).fetchone()

    task_dict = dict(updated)
    return {
        "success": True,
        "message": f"Task #{validated.task_id} '{task_dict['title']}' marked as {validated.status}.",
        "task": task_dict,
    }
