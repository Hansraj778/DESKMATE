"""Tool 3: Schedule Manager backed by SQLite.

Provides functions to add scheduled activities, view the schedule,
and detect overlapping time slots / scheduling conflicts.
"""

from typing import Any, Dict, List, Optional
from database.db import db_transaction, get_connection, get_ist_timestamp, init_db
from utils.validators import (
    AddActivityInput,
    CheckScheduleConflictsInput,
    ViewActivitiesInput,
)


def times_overlap(start_a: str, end_a: str, start_b: str, end_b: str) -> bool:
    """Return True if two 'HH:MM' intervals overlap (back-to-back times do not overlap)."""
    return start_a < end_b and start_b < end_a


def _find_overlaps_for_slot(
    conn: Any,
    activity_date: str,
    start_time: str,
    end_time: str,
    exclude_id: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Find all existing activities on `activity_date` overlapping [start_time, end_time)."""
    rows = conn.execute(
        """
        SELECT * FROM schedule_activities
        WHERE activity_date = ?
        ORDER BY start_time ASC, id ASC
        """,
        (activity_date,),
    ).fetchall()

    conflicts: List[Dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        if exclude_id is not None and item["id"] == exclude_id:
            continue
        if times_overlap(start_time, end_time, item["start_time"], item["end_time"]):
            conflicts.append(item)
    return conflicts


def add_activity(
    title: str,
    activity_date: str,
    start_time: str,
    end_time: str,
    description: str = "",
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Add a scheduled activity to SQLite and report any detected conflicts."""
    validated = AddActivityInput(
        title=title,
        activity_date=activity_date,
        start_time=start_time,
        end_time=end_time,
        description=description,
    )
    init_db(db_path)
    now = get_ist_timestamp()

    with db_transaction(db_path) as conn:
        conflicts = _find_overlaps_for_slot(
            conn,
            validated.activity_date,
            validated.start_time,
            validated.end_time,
        )
        cursor = conn.execute(
            """
            INSERT INTO schedule_activities
                (title, description, activity_date, start_time, end_time, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                validated.title,
                validated.description,
                validated.activity_date,
                validated.start_time,
                validated.end_time,
                now,
            ),
        )
        activity_id = cursor.lastrowid
        row = conn.execute(
            "SELECT * FROM schedule_activities WHERE id = ?", (activity_id,)
        ).fetchone()

    activity_dict = dict(row)
    has_conflict = len(conflicts) > 0
    message = (
        f"Scheduled '{activity_dict['title']}' on {activity_dict['activity_date']} "
        f"from {activity_dict['start_time']} to {activity_dict['end_time']} (Asia/Kolkata)."
    )
    if has_conflict:
        conflict_titles = ", ".join(c["title"] for c in conflicts)
        message += f" Conflict warning: overlaps with {conflict_titles}."

    return {
        "success": True,
        "message": message,
        "activity": activity_dict,
        "has_conflict": has_conflict,
        "conflicting_activities": conflicts,
    }


def view_activities(
    activity_date: Optional[str] = None,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """View scheduled activities, optionally filtered to a single date."""
    validated = ViewActivitiesInput(activity_date=activity_date)
    init_db(db_path)

    conn = get_connection(db_path)
    try:
        if validated.activity_date:
            rows = conn.execute(
                """
                SELECT * FROM schedule_activities
                WHERE activity_date = ?
                ORDER BY activity_date ASC, start_time ASC, id ASC
                """,
                (validated.activity_date,),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT * FROM schedule_activities
                ORDER BY activity_date ASC, start_time ASC, id ASC
                """
            ).fetchall()
    finally:
        conn.close()

    activities = [dict(row) for row in rows]
    return {
        "success": True,
        "timezone": "Asia/Kolkata",
        "filter_date": validated.activity_date,
        "count": len(activities),
        "activities": activities,
    }


def check_schedule_conflicts(
    activity_date: Optional[str] = None,
    start_time: Optional[str] = None,
    end_time: Optional[str] = None,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Check for overlapping activities in SQLite.

    Two modes:
    1. Slot mode (activity_date, start_time, end_time provided): checks if the
       proposed slot conflicts with any existing scheduled activity.
    2. Schedule scan mode (no start/end times): inspects existing scheduled
       activities (all dates or one date) and finds overlapping pairs.
    """
    validated = CheckScheduleConflictsInput(
        activity_date=activity_date,
        start_time=start_time,
        end_time=end_time,
    )
    init_db(db_path)

    conn = get_connection(db_path)
    try:
        if validated.start_time and validated.end_time and validated.activity_date:
            conflicts = _find_overlaps_for_slot(
                conn,
                validated.activity_date,
                validated.start_time,
                validated.end_time,
            )
            return {
                "success": True,
                "mode": "proposed_slot",
                "checked_slot": {
                    "activity_date": validated.activity_date,
                    "start_time": validated.start_time,
                    "end_time": validated.end_time,
                },
                "has_conflicts": len(conflicts) > 0,
                "conflict_count": len(conflicts),
                "conflicting_activities": conflicts,
            }

        if validated.activity_date:
            rows = conn.execute(
                """
                SELECT * FROM schedule_activities
                WHERE activity_date = ?
                ORDER BY activity_date ASC, start_time ASC, id ASC
                """,
                (validated.activity_date,),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT * FROM schedule_activities
                ORDER BY activity_date ASC, start_time ASC, id ASC
                """
            ).fetchall()
    finally:
        conn.close()

    activities = [dict(row) for row in rows]
    overlapping_pairs: List[Dict[str, Any]] = []
    for i in range(len(activities)):
        for j in range(i + 1, len(activities)):
            first = activities[i]
            second = activities[j]
            if first["activity_date"] != second["activity_date"]:
                continue
            if times_overlap(
                first["start_time"],
                first["end_time"],
                second["start_time"],
                second["end_time"],
            ):
                overlapping_pairs.append(
                    {
                        "activity_date": first["activity_date"],
                        "activity_1": first,
                        "activity_2": second,
                    }
                )

    return {
        "success": True,
        "mode": "existing_schedule",
        "filter_date": validated.activity_date,
        "total_activities_checked": len(activities),
        "has_conflicts": len(overlapping_pairs) > 0,
        "conflict_count": len(overlapping_pairs),
        "overlapping_pairs": overlapping_pairs,
    }
