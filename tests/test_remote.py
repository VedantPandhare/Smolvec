import pytest

from smolvec.errors import ConfigError
from smolvec.remote import QuotaExhausted, RateLimiter, RemoteCaller, require_key, retry_delay


class Clock:
    def __init__(self):
        self.t = 0.0
        self.slept = []

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.slept.append(s)
        self.t += s


class ApiError(Exception):
    def __init__(self, code, text=""):
        super().__init__(f"{code} {text}")
        self.code = code


def test_rate_limiter_spaces_calls():
    c = Clock()
    lim = RateLimiter(3, clock=c, sleep=c.sleep)
    for _ in range(7):
        lim.wait()
    assert len(c.slept) == 2 and c.t >= 120


def test_retry_delay_parsed():
    e = ApiError(429, "{'details': [{'@type': 'RetryInfo', 'retryDelay': '37s'}]}")
    assert retry_delay(e) == 37.0
    assert retry_delay(ApiError(429)) is None


def test_caller_honours_retry_delay_then_succeeds():
    c = Clock()
    calls = []

    def fn():
        calls.append(1)
        if len(calls) < 3:
            raise ApiError(429, "'retryDelay': '10s'")
        return "ok"

    caller = RemoteCaller("X", 100, clock=c, sleep=c.sleep)
    assert caller(fn) == "ok"
    assert c.slept == [10.5, 10.5] and caller.retries == 2 and caller.requests == 3


def test_caller_exponential_backoff_on_5xx_and_gives_up():
    c = Clock()
    caller = RemoteCaller("X", 100, max_retries=3, clock=c, sleep=c.sleep)

    def fail():
        raise ApiError(503)

    with pytest.raises(ApiError):
        caller(fail)
    assert c.slept == [2.5, 4.5, 8.5]


def test_daily_quota_stops_at_once():
    c = Clock()
    caller = RemoteCaller("X", 100, clock=c, sleep=c.sleep)

    def fn():
        raise ApiError(429, "quotaId: GenerateRequestsPerDayPerProjectPerModel-FreeTier")

    with pytest.raises(QuotaExhausted, match="daily quota"):
        caller(fn)
    assert c.slept == []


def test_other_errors_raise():
    caller = RemoteCaller("X", 100)
    with pytest.raises(ApiError):
        caller(lambda: (_ for _ in ()).throw(ApiError(400)))


def test_key_only_from_env(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ConfigError, match="GEMINI_API_KEY"):
        require_key("GEMINI_API_KEY")
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    assert require_key("GEMINI_API_KEY") == "k"
