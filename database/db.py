"""SQLite database connection, initialization, and safe query helpers.

All SQL queries in DeskMate use parameterized placeholders (?) so user
input or AI-supplied arguments can never trigger SQL injection.
"""

from contextlib import contextmanager
from datetime import datetime
import os
from pathlib import Path
import sqlite3
from typing import Iterator, Optional
from zoneinfo import ZoneInfo

# Default project root and database file path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "deskmate.db"
DEFAULT_TIMEZONE = ZoneInfo("Asia/Kolkata")


class DatabaseError(Exception):
    """Raised when a SQLite database operation fails."""


def get_ist_timestamp() -> str:
    """Return the current ISO-8601 timestamp in Asia/Kolkata timezone."""
    tz_name = os.getenv("DESKMATE_TIMEZONE", "Asia/Kolkata")
    try:
        tz = ZoneInfo(tz_name)
    except Exception:
        tz = DEFAULT_TIMEZONE
    return datetime.now(tz).isoformat(timespec="seconds")


def get_db_path(db_path: Optional[str] = None) -> Path:
    """Resolve the SQLite database path.

    Priority:
    1. Explicit `db_path` argument (used heavily by tests).
    2. `DESKMATE_DB_PATH` environment variable.
    3. Default `deskmate.db` in the project root.
    """
    if db_path:
        return Path(db_path)
    env_path = os.getenv("DESKMATE_DB_PATH")
    if env_path:
        return Path(env_path)
    return DEFAULT_DB_PATH


def get_connection(db_path: Optional[str] = None) -> sqlite3.Connection:
    """Open a SQLite connection with Row factory enabled."""
    resolved_path = get_db_path(db_path)
    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(resolved_path), timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


@contextmanager
def db_transaction(db_path: Optional[str] = None) -> Iterator[sqlite3.Connection]:
    """Context manager that runs database operations inside a transaction.

    Commits automatically if no exception occurs, rolls back on any error,
    and always closes the SQLite connection.
    """
    conn: Optional[sqlite3.Connection] = None
    try:
        conn = get_connection(db_path)
        with conn:
            yield conn
    except sqlite3.Error as exc:
        raise DatabaseError(f"Database operation failed: {exc}") from exc
    finally:
        if conn is not None:
            conn.close()


def init_db(db_path: Optional[str] = None) -> Path:
    """Create all required DeskMate SQLite tables if they do not exist."""
    resolved_path = get_db_path(db_path)

    schema_statements = [
        """
        CREATE TABLE IF NOT EXISTS tasks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            description TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL DEFAULT 'pending'
                CHECK (status IN ('pending', 'completed')),
            due_date TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS budget_settings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            total_budget REAL NOT NULL CHECK (total_budget >= 0),
            currency TEXT NOT NULL DEFAULT 'INR',
            updated_at TEXT NOT NULL
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS expenses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            description TEXT NOT NULL,
            amount REAL NOT NULL CHECK (amount > 0),
            category TEXT NOT NULL DEFAULT 'General',
            expense_date TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS schedule_activities (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            description TEXT NOT NULL DEFAULT '',
            activity_date TEXT NOT NULL,
            start_time TEXT NOT NULL,
            end_time TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS pending_approvals (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            request_id TEXT NOT NULL,
            user_request TEXT NOT NULL,
            ai_plan TEXT NOT NULL DEFAULT '',
            tool_name TEXT NOT NULL,
            tool_args_json TEXT NOT NULL,
            action_summary TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending'
                CHECK (status IN ('pending', 'processing', 'approved', 'rejected')),
            result_json TEXT,
            error_message TEXT,
            created_at TEXT NOT NULL,
            resolved_at TEXT
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS execution_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            request_id TEXT NOT NULL,
            user_request TEXT NOT NULL,
            ai_plan TEXT NOT NULL DEFAULT '',
            tool_name TEXT NOT NULL,
            tool_args_json TEXT NOT NULL,
            tool_output_json TEXT,
            execution_status TEXT NOT NULL,
            error_message TEXT,
            approval_status TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        """,
    ]

    with db_transaction(str(resolved_path)) as conn:
        for statement in schema_statements:
            conn.execute(statement)

        # Migrate older databases to support the processing status.
        table_info = conn.execute(
            """
            SELECT sql
            FROM sqlite_master
            WHERE type = 'table' AND name = 'pending_approvals'
            """
        ).fetchone()

        if table_info and "'processing'" not in table_info["sql"]:
            conn.execute(
                """
                CREATE TABLE pending_approvals_new (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    request_id TEXT NOT NULL,
                    user_request TEXT NOT NULL,
                    ai_plan TEXT NOT NULL DEFAULT '',
                    tool_name TEXT NOT NULL,
                    tool_args_json TEXT NOT NULL,
                    action_summary TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending'
                        CHECK (status IN (
                            'pending', 'processing', 'approved', 'rejected'
                        )),
                    result_json TEXT,
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    resolved_at TEXT
                )
                """
            )

            conn.execute(
                """
                INSERT INTO pending_approvals_new (
                    id, request_id, user_request, ai_plan, tool_name,
                    tool_args_json, action_summary, status, result_json,
                    error_message, created_at, resolved_at
                )
                SELECT
                    id, request_id, user_request, ai_plan, tool_name,
                    tool_args_json, action_summary, status, result_json,
                    error_message, created_at, resolved_at
                FROM pending_approvals
                """
            )

            conn.execute("DROP TABLE pending_approvals")
            conn.execute(
                "ALTER TABLE pending_approvals_new RENAME TO pending_approvals"
            )

    return resolved_path
