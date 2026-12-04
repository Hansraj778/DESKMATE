"""Gemini API client wrapper using the official `google-genai` SDK.

Handles:
- Loading GEMINI_API_KEY and GEMINI_MODEL from environment variables (.env)
- Explicit FunctionDeclaration schemas for Gemini native function calling
- Safe error handling without ever logging or exposing API keys
"""

import os
from typing import Any, List, Optional
from dotenv import load_dotenv
from google import genai
from google.genai import types

# Load .env file if present in the workspace
load_dotenv()

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"


class MissingAPIKeyError(Exception):
    """Raised when GEMINI_API_KEY is missing or still set to a placeholder."""


class GeminiAPIError(Exception):
    """Raised when a call to the Gemini API fails."""


def get_gemini_model() -> str:
    """Return the configured Gemini model name from environment variables."""
    model = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip()
    return model or DEFAULT_GEMINI_MODEL


def get_api_key() -> str:
    """Read GEMINI_API_KEY from the environment without exposing it."""
    load_dotenv(override=False)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        raise MissingAPIKeyError(
            "GEMINI_API_KEY is missing. Please copy .env.example to .env and "
            "set your valid Gemini API key."
        )
    return api_key


def build_tool_declarations() -> List[types.FunctionDeclaration]:
    """Define explicit Gemini FunctionDeclarations for all DeskMate tools."""
    return [
        types.FunctionDeclaration(
            name="add_task",
            description=(
                "Propose creating a new pending task in the Task Manager. "
                "Database-changing operation (requires user approval before saving)."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "title": {
                        "type": "string",
                        "description": "Short, clear title of the task.",
                    },
                    "description": {
                        "type": "string",
                        "description": "Optional extra details about the task.",
                    },
                    "due_date": {
                        "type": "string",
                        "description": "Optional due date ('today', 'tomorrow', or YYYY-MM-DD).",
                    },
                },
                "required": ["title"],
            },
        ),
        types.FunctionDeclaration(
            name="list_tasks",
            description=(
                "Read tasks from the database. Can return all tasks, only pending tasks, "
                "or only completed tasks. Read-only operation."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "status": {
                        "type": "string",
                        "enum": ["all", "pending", "completed"],
                        "description": "Filter tasks by status. Defaults to 'all'.",
                    }
                },
                "required": [],
            },
        ),
        types.FunctionDeclaration(
            name="update_task_status",
            description=(
                "Propose updating an existing task's status to 'pending' or 'completed'. "
                "Database-changing operation (requires user approval)."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "task_id": {
                        "type": "integer",
                        "description": "Numeric ID of the task to update.",
                    },
                    "status": {
                        "type": "string",
                        "enum": ["pending", "completed"],
                        "description": "New status for the task.",
                    },
                },
                "required": ["task_id", "status"],
            },
        ),
        types.FunctionDeclaration(
            name="set_budget",
            description=(
                "Propose setting or updating the total operations budget. "
                "Database-changing operation (requires user approval)."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "total_budget": {
                        "type": "number",
                        "description": "Total budget amount (must be greater than 0).",
                    },
                    "currency": {
                        "type": "string",
                        "description": "Currency code such as 'INR' or 'USD'. Defaults to 'INR'.",
                    },
                },
                "required": ["total_budget"],
            },
        ),
        types.FunctionDeclaration(
            name="get_budget_summary",
            description=(
                "Read the current total budget, total expenses, remaining budget, "
                "budget overrun status, and recorded expenses. Read-only operation."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "include_expenses": {
                        "type": "boolean",
                        "description": "Whether to include the list of expenses. Defaults to true.",
                    }
                },
                "required": [],
            },
        ),
        types.FunctionDeclaration(
            name="add_expense",
            description=(
                "Propose recording a new expense with a description and positive amount. "
                "Database-changing operation (requires user approval)."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "description": {
                        "type": "string",
                        "description": "What the expense was for (e.g., 'decorations').",
                    },
                    "amount": {
                        "type": "number",
                        "description": "Expense amount (must be greater than 0).",
                    },
                    "category": {
                        "type": "string",
                        "description": "Optional expense category (e.g., 'Events', 'Supplies').",
                    },
                    "expense_date": {
                        "type": "string",
                        "description": "Optional date ('today', 'tomorrow', or YYYY-MM-DD).",
                    },
                },
                "required": ["description", "amount"],
            },
        ),
        types.FunctionDeclaration(
            name="add_activity",
            description=(
                "Propose adding a scheduled activity with explicit date, start_time, and end_time "
                "in Asia/Kolkata timezone. Never invent missing date or time; ask the user first. "
                "Database-changing operation (requires user approval)."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "title": {
                        "type": "string",
                        "description": "Title of the meeting or activity.",
                    },
                    "activity_date": {
                        "type": "string",
                        "description": "Date ('today', 'tomorrow', or YYYY-MM-DD).",
                    },
                    "start_time": {
                        "type": "string",
                        "description": "Start time (e.g., '15:00' or '3:00 PM').",
                    },
                    "end_time": {
                        "type": "string",
                        "description": "End time (e.g., '16:00' or '4:00 PM').",
                    },
                    "description": {
                        "type": "string",
                        "description": "Optional notes about the activity.",
                    },
                },
                "required": ["title", "activity_date", "start_time", "end_time"],
            },
        ),
        types.FunctionDeclaration(
            name="view_activities",
            description=(
                "View scheduled activities from the database, optionally filtered by date. "
                "Read-only operation."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "activity_date": {
                        "type": "string",
                        "description": "Optional date filter ('today', 'tomorrow', or YYYY-MM-DD).",
                    }
                },
                "required": [],
            },
        ),
        types.FunctionDeclaration(
            name="check_schedule_conflicts",
            description=(
                "Check whether scheduled activities overlap or whether a proposed time slot "
                "conflicts with existing activities in the database. Read-only operation."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "activity_date": {
                        "type": "string",
                        "description": "Optional date ('today', 'tomorrow', or YYYY-MM-DD).",
                    },
                    "start_time": {
                        "type": "string",
                        "description": "Optional proposed start time (requires activity_date and end_time).",
                    },
                    "end_time": {
                        "type": "string",
                        "description": "Optional proposed end time (requires activity_date and start_time).",
                    },
                },
                "required": [],
            },
        ),
    ]


class GeminiClient:
    """Thin, beginner-friendly wrapper around `google.genai.Client`."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        sdk_client: Optional[Any] = None,
    ) -> None:
        self.model_name = model_name or get_gemini_model()
        if sdk_client is not None:
            self._client = sdk_client
        else:
            resolved_key = api_key if api_key is not None else get_api_key()
            if not resolved_key or resolved_key == "your_gemini_api_key_here":
                raise MissingAPIKeyError(
                    "GEMINI_API_KEY is missing. Please add it to your .env file."
                )
            self._client = genai.Client(api_key=resolved_key)

    

    def generate_step(
        self,
        contents: List[Any],
        system_instruction: str,
        tool_declarations: Optional[List[types.FunctionDeclaration]] = None,
    ) -> Any:
        """Send one turn to Gemini with automatic model fallback."""

        tools_config = (
            [types.Tool(function_declarations=tool_declarations)]
            if tool_declarations
            else None
        )

        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            tools=tools_config,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(
                disable=True
            ),
            temperature=0.2,
        )

        try:
            # First attempt: configured primary model
            return self._client.models.generate_content(
                model=self.model_name,
                contents=contents,
                config=config,
            )

        except Exception as primary_exc:
            fallback_model = DEFAULT_GEMINI_MODEL

            # Avoid retrying the same model
            if self.model_name == fallback_model:
                raise GeminiAPIError(
                    f"Gemini request failed ({type(primary_exc).__name__})"
                ) from primary_exc

            try:
                # Second attempt: fallback model
                return self._client.models.generate_content(
                    model=fallback_model,
                    contents=contents,
                    config=config,
                )

            except Exception as fallback_exc:
                raise GeminiAPIError(
                    "Both Gemini models failed. "
                    f"Primary: {type(primary_exc).__name__}; "
                    f"Fallback: {type(fallback_exc).__name__}"
                ) from fallback_exc
