"""Tool 2: Budget Manager backed by SQLite.

Provides functions to set the total budget, add expenses, calculate
remaining budget, and detect budget overruns.
"""

from typing import Any, Dict, List, Optional
from database.db import db_transaction, get_connection, get_ist_timestamp, init_db
from utils.validators import AddExpenseInput, GetBudgetSummaryInput, SetBudgetInput


def set_budget(
    total_budget: float,
    currency: str = "INR",
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Set or update the total budget in SQLite."""
    validated = SetBudgetInput(total_budget=total_budget, currency=currency)
    init_db(db_path)
    now = get_ist_timestamp()

    with db_transaction(db_path) as conn:
        existing = conn.execute(
            "SELECT id FROM budget_settings ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if existing is None:
            conn.execute(
                "INSERT INTO budget_settings (total_budget, currency, updated_at) VALUES (?, ?, ?)",
                (validated.total_budget, validated.currency, now),
            )
        else:
            conn.execute(
                "UPDATE budget_settings SET total_budget = ?, currency = ?, updated_at = ? WHERE id = ?",
                (validated.total_budget, validated.currency, now, existing["id"]),
            )

    summary = get_budget_summary(include_expenses=False, db_path=db_path)
    summary["message"] = (
        f"Total budget set to {validated.currency} {validated.total_budget:,.2f}."
    )
    return summary


def get_budget_summary(
    include_expenses: bool = True,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Calculate total budget, total expenses, remaining budget, and overrun status."""
    validated = GetBudgetSummaryInput(include_expenses=include_expenses)
    init_db(db_path)

    conn = get_connection(db_path)
    try:
        budget_row = conn.execute(
            "SELECT total_budget, currency, updated_at FROM budget_settings ORDER BY id DESC LIMIT 1"
        ).fetchone()
        expense_sum_row = conn.execute(
            "SELECT COALESCE(SUM(amount), 0.0) AS total_expenses, COUNT(*) AS expense_count FROM expenses"
        ).fetchone()

        expenses: List[Dict[str, Any]] = []
        if validated.include_expenses:
            expense_rows = conn.execute(
                "SELECT * FROM expenses ORDER BY expense_date DESC, id DESC"
            ).fetchall()
            expenses = [dict(row) for row in expense_rows]
    finally:
        conn.close()

    total_budget = float(budget_row["total_budget"]) if budget_row else 0.0
    currency = budget_row["currency"] if budget_row else "INR"
    budget_configured = budget_row is not None
    total_expenses = round(float(expense_sum_row["total_expenses"]), 2)
    remaining_budget = round(total_budget - total_expenses, 2)
    is_overrun = budget_configured and total_expenses > total_budget
    overrun_amount = round(total_expenses - total_budget, 2) if is_overrun else 0.0

    result: Dict[str, Any] = {
        "success": True,
        "budget_configured": budget_configured,
        "currency": currency,
        "total_budget": round(total_budget, 2),
        "total_expenses": total_expenses,
        "remaining_budget": remaining_budget,
        "expense_count": int(expense_sum_row["expense_count"]),
        "is_overrun": is_overrun,
        "overrun_amount": overrun_amount,
    }
    if validated.include_expenses:
        result["expenses"] = expenses
    return result


def add_expense(
    description: str,
    amount: float,
    category: str = "General",
    expense_date: Optional[str] = None,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Add an expense record to SQLite and return updated budget status."""
    validated = AddExpenseInput(
        description=description,
        amount=amount,
        category=category,
        expense_date=expense_date,
    )
    init_db(db_path)
    now = get_ist_timestamp()

    with db_transaction(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO expenses (description, amount, category, expense_date, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                validated.description,
                validated.amount,
                validated.category,
                validated.expense_date,
                now,
            ),
        )
        expense_id = cursor.lastrowid
        row = conn.execute(
            "SELECT * FROM expenses WHERE id = ?", (expense_id,)
        ).fetchone()

    summary = get_budget_summary(include_expenses=False, db_path=db_path)
    expense_dict = dict(row)

    message = (
        f"Added expense #{expense_id} '{expense_dict['description']}' "
        f"for {summary['currency']} {expense_dict['amount']:,.2f}."
    )
    if summary["is_overrun"]:
        message += (
            f" WARNING: Budget overrun detected by "
            f"{summary['currency']} {summary['overrun_amount']:,.2f}!"
        )

    return {
        "success": True,
        "message": message,
        "expense": expense_dict,
        "budget_summary": summary,
    }
