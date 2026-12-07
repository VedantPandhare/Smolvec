"""Calls to remote model APIs: consent, rate limiting and retries (SPEC §5.3, §5.6).

Text is only ever sent with `--allow-remote` (or an interactive yes). API keys come from env
vars and are never printed, logged or stored.
"""

from __future__ import annotations

import os
import re
import time
from collections import deque
from collections.abc import Callable
from typing import Any, TypeVar

from smolvec.errors import ConfigError, SmolvecError

T = TypeVar("T")

FREE_TIER_WARNING = (
    "Text from your chunks will be sent to {provider}. On free tiers the provider may use it "
    "to improve its products, and human reviewers may read it. Don't send confidential text."
)
_RETRY_DELAY = re.compile(r"retryDelay['\"]?\s*:\s*['\"]?(\d+(?:\.\d+)?)s")
_PER_DAY = re.compile(r"PerDay", re.IGNORECASE)
_RETRYABLE = {429, 500, 502, 503, 504}


class RemoteNotAllowed(ConfigError):
    """A remote model was requested without --allow-remote."""


class QuotaExhausted(SmolvecError):
    """The provider's daily quota is used up; retrying today won't help."""


def require_key(env: str) -> str:
    value = os.environ.get(env, "").strip()
    if not value:
        raise ConfigError(f"Set the {env} environment variable (keys are never read from flags).")
    return value


class RateLimiter:
    """At most `rpm` calls in any 60-second window."""

    def __init__(
        self,
        rpm: float,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.rpm = max(1, int(rpm))
        self.clock, self.sleep = clock, sleep
        self.calls: deque[float] = deque()

    def wait(self) -> None:
        now = self.clock()
        while self.calls and now - self.calls[0] >= 60.0:
            self.calls.popleft()
        if len(self.calls) >= self.rpm:
            self.sleep(60.0 - (now - self.calls[0]) + 0.01)
            now = self.clock()
            while self.calls and now - self.calls[0] >= 60.0:
                self.calls.popleft()
        self.calls.append(now)


def _status(e: BaseException) -> int | None:
    code = getattr(e, "code", None) or getattr(e, "status_code", None)
    return code if isinstance(code, int) else None


def retry_delay(e: BaseException) -> float | None:
    """The server's suggested wait (`RetryInfo.retryDelay`), if it sent one."""
    m = _RETRY_DELAY.search(str(e))
    return float(m.group(1)) if m else None


class RemoteCaller:
    """Runs API calls under the rate limit, waiting and retrying on 429 / 5xx."""

    def __init__(
        self,
        provider: str,
        rpm: float,
        *,
        max_retries: int = 5,
        max_wait: float = 120.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        notify: Callable[[str], None] | None = None,
    ) -> None:
        self.provider = provider
        self.limiter = RateLimiter(rpm, clock=clock, sleep=sleep)
        self.max_retries, self.max_wait = max_retries, max_wait
        self.sleep = sleep
        self.notify = notify
        self.requests = 0
        self.retries = 0

    def __call__(self, fn: Callable[[], T]) -> T:
        attempt = 0
        while True:
            self.limiter.wait()
            self.requests += 1
            try:
                return fn()
            except Exception as e:  # noqa: BLE001 - provider SDK errors have no common base
                code = _status(e)
                if code not in _RETRYABLE or attempt >= self.max_retries:
                    if code == 429:
                        raise QuotaExhausted(
                            f"{self.provider} rate limit: still refused after {attempt} retries"
                        ) from e
                    raise
                if code == 429 and _PER_DAY.search(str(e)):
                    raise QuotaExhausted(
                        f"{self.provider} daily quota is used up (it resets at midnight "
                        "Pacific time)"
                    ) from e
                wait = retry_delay(e) or 2.0 * 2**attempt
                wait = min(wait + 0.5, self.max_wait)
                if self.notify:
                    self.notify(f"{self.provider}: rate limited, waiting {wait:.0f} s")
                self.sleep(wait)
                attempt += 1
                self.retries += 1


def gemini_client(client: Any = None) -> Any:
    """A google-genai client with the key from GEMINI_API_KEY (or a given fake, for tests)."""
    if client is not None:
        return client
    key = require_key("GEMINI_API_KEY")
    try:
        from google import genai
    except ImportError as e:
        raise ConfigError("Gemini needs google-genai: pip install 'smolvec[gemini]'") from e
    return genai.Client(api_key=key)
