from functools import wraps
import logging
import time
from typing import Any, Callable

logger = logging.getLogger(__name__)


def retry_with_backoff(
    max_retries: int = 3,
    initial_delay: float = 0.01,
    backoff_factor: float = 2,
    retry_exceptions: tuple = (ConnectionError,),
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
