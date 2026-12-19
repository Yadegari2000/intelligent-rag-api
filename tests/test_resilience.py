from unittest.mock import MagicMock
from src.resilience import retry_with_backoff
import pytest


def test_retry_recovers_on_transient_error():
    """Test that decorator retries and recovers from transient errors."""
    # Mock API that fails twice then succeeds
    fake_api_call = MagicMock()
    fake_api_call.side_effect = [
        ConnectionError("Server Unreachable"),
        ConnectionError("Server Unreachable"),
        "Success",
    ]

    @retry_with_backoff(
        max_retries=3,
        initial_delay=0.01,
        backoff_factor=2,
        retry_exceptions=(ConnectionError,),
    )
    def call_service():
        return fake_api_call()

    # Verify function succeeds after retries
    result = call_service()
    assert fake_api_call.call_count == 3
    assert result == "Success"


def test_retry_exceeds_max_retries_and_raises():
    """Test that decorator raises exception when max retries exceeded."""
    # Mock API that always fails
    fake_api_call = MagicMock()
    fake_api_call.side_effect = TimeoutError("timeout")

    @retry_with_backoff(
        max_retries=3,
        initial_delay=0.01,
        backoff_factor=2,
        retry_exceptions=(TimeoutError,),
    )
    def call_service():
        return fake_api_call()

    # Verify exception is raised after all retry attempts
    with pytest.raises(TimeoutError, match="timeout"):
        call_service()
    assert fake_api_call.call_count == 4


def test_non_retryable_exception_raises_immediately():
    """Test that non-retryable exceptions are raised without retry."""
    # Mock API that raises non-retryable exception
    fake_api_call = MagicMock()
    fake_api_call.side_effect = ValueError("Invalid prompt")

    @retry_with_backoff(
        max_retries=3,
        initial_delay=0.01,
        backoff_factor=2,
        retry_exceptions=(ConnectionError,),
    )
    def call_service():
        return fake_api_call()

    # Verify exception is raised immediately without retry
    with pytest.raises(ValueError, match="Invalid prompt"):
        call_service()
    assert fake_api_call.call_count == 1
