from functools import wraps
import logging
import time
from typing import Any, Callable, TypeVar
from pydantic import ValidationError

logger = logging.getLogger(__name__)

T = TypeVar("T")

def generate_with_validation_feedback(
    prompt: str,
    llm_caller: Callable[[str], str],
    validator: Callable[[str], T],
    max_attempts: int = 3,
) -> T:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")

        current_prompt = prompt
        last_error: Exception | None = None

        for attempt in range(1, max_attempts + 1):
            raw_response = llm_caller(current_prompt)

            try:
                return validator(raw_response)
            except (ValidationError, ValueError) as exc:
                last_error = exc
                logger.warning(
                    "Validation failed on attempt %d/%d: %s",
                    attempt, max_attempts, exc,
                )
                if attempt == max_attempts:
                    break
                # Build a correction prompt containing the bad output and error.
                current_prompt = (
                    f"{prompt}\n\n"
                    "Your previous response was invalid.\n"
                    f"Previous response: {raw_response!r}\n"
                    f"Validation error: {exc}\n"
                    "Please provide a corrected response that satisfies "
                    "the requirement. Do not repeat the same mistake."
                )
        raise RuntimeError(
                            f"LLM failed validation after {max_attempts} attempt(s)"
                            ) from last_error





























def retry_with_backoff(
    max_retries: int = 3,
    initial_delay: float = 0.01,
    backoff_factor: float = 2,
    retry_exceptions: tuple = (ConnectionError, TimeoutError,),
) -> Callable:
    """
    Decorator that retries a function with exponential backoff on specific exceptions.
    
    Args:
        max_retries: Maximum number of retry attempts
        initial_delay: Initial delay in seconds before first retry
        backoff_factor: Multiplier for delay after each failed attempt
        retry_exceptions: Tuple of exception types to catch and retry on
        
    Returns:
        Decorated function that implements retry logic
    """
    def actual_decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            # Initialize delay for exponential backoff
            delay = initial_delay

            # Attempt function execution up to max_retries + 1 times
            for attempt in range(1, max_retries + 2):
                try:
                    return func(*args, **kwargs)
                except retry_exceptions as e:
                    # Log warning with attempt details
                    logger.warning(
                        "Attempt %d/%d failed with error: %s. Retrying in %.2fs...",
                        attempt,
                        max_retries + 1,
                        e,
                        delay,
                    )
                    # Raise exception if max retries exhausted
                    if attempt == max_retries + 1:
                        raise
                    # Wait before retry
                    time.sleep(delay)
                    # Increase delay for next attempt (exponential backoff)
                    delay *= backoff_factor

                
        return wrapper
    return actual_decorator
