
"""Focused tests for DeskMate's Gemini agent execution loop."""

import pytest

import agent.executor as executor
from database.db import init_db


def test_agent_stops_after_max_gemini_turns(tmp_path, monkeypatch):
    """Repeated invalid tool calls must not cause an unlimited agent loop."""

    # Use an isolated temporary database.
    db_file = tmp_path / "test_agent.db"
    db_path = str(db_file)
    init_db(db_path)

    # Mock Gemini so no external API call is made.
    class MockGeminiClient:
        def __init__(self):
            self.call_count = 0

        def generate_step(self, **kwargs):
            self.call_count += 1
            return object()

    mock_client = MockGeminiClient()

    # Simulate Gemini repeatedly requesting an unknown tool.
    monkeypatch.setattr(
        executor,
        "extract_plan_and_calls",
        lambda response: (
            "Trying again",
            [{"name": "not_a_real_tool", "args": {}}],
            None,
        ),
    )

    result = executor.run_agent(
        user_request="Test repeated invalid tool calls",
        gemini_client=mock_client,
        db_path=db_path,
    )

    # Gemini must not be called beyond the configured turn limit.
    assert mock_client.call_count == executor.MAX_AGENT_TURNS

    # The agent must stop with an unsuccessful result.
    assert result.success is False
    assert result.tool_executions == 0
    assert result.limit_reached is False
    assert "10 Gemini turns" in result.final_response

    # The blocked execution must be recorded in the temporary database.
    logs = executor.get_execution_logs(db_path=db_path)

    blocked_logs = [
        log for log in logs
        if log["tool_name"] == "agent_turn_limit"
    ]

    assert len(blocked_logs) == 1
    assert blocked_logs[0]["execution_status"] == "blocked"
