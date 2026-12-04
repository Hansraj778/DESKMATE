
from unittest.mock import MagicMock, call

from agent.gemini_client import GeminiClient, DEFAULT_GEMINI_MODEL


def test_fallback_to_default_model_after_primary_failure():
    mock_sdk = MagicMock()
    expected_response = MagicMock()

    mock_sdk.models.generate_content.side_effect = [
        Exception("Primary model failed"),
        expected_response,
    ]

    client = GeminiClient(
        api_key="test-key",
        model_name="gemini-3.5-flash-lite",
        sdk_client=mock_sdk,
    )

    response = client.generate_step(
        contents=["Hello"],
        system_instruction="You are DeskMate.",
    )

    assert response is expected_response

    calls = mock_sdk.models.generate_content.call_args_list

    assert len(calls) == 2
    assert calls[0].kwargs["model"] == "gemini-3.5-flash-lite"
    assert calls[1].kwargs["model"] == DEFAULT_GEMINI_MODEL
