"""Parse provider backoff without retrying earlier than Retry-After."""
from email.utils import parsedate_to_datetime
import math
import time


def retry_after(value: str | None) -> float:
    if not value:
        return 0.0
    try:
        delay = float(value)
    except ValueError:
        try:
            delay = parsedate_to_datetime(value).timestamp() - time.time()
        except (ValueError, TypeError, OverflowError, OSError):
            return 0.0
    return max(0.0, delay) if math.isfinite(delay) else 0.0
