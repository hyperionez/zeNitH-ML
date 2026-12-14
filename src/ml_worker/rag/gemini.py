import json
import math
import re
import time
from collections.abc import Callable, Sequence
from enum import StrEnum

import httpx

API_KEY_HEADER = "x-goog-api-key"
MAX_RESPONSE_BYTES = 2 * 1024 * 1024
REQUEST_TIMEOUT_SECONDS = 30.0
CONNECT_TIMEOUT_SECONDS = 10.0
BASE_RETRY_SECONDS = 2.0
MAX_RETRY_SECONDS = 60.0
SECONDS_PER_MINUTE = 60.0
RETRY_DELAY_PATTERN = re.compile(r"^(\d+(?:\.\d+)?)s$")
DAILY_QUOTA_MARKERS = ("PerDay", "per_day", "perDay")


class GeminiErrorKind(StrEnum):
    AUTH = "auth"
    QUOTA_EXHAUSTED = "quota_exhausted"
    RATE_LIMITED = "rate_limited"
    NETWORK = "network"
    SERVER = "server"
    MALFORMED = "malformed"
    REJECTED = "rejected"


FATAL_KINDS = frozenset({GeminiErrorKind.AUTH, GeminiErrorKind.QUOTA_EXHAUSTED})
RETRYABLE_KINDS = frozenset(
    {
        GeminiErrorKind.RATE_LIMITED,
        GeminiErrorKind.NETWORK,
        GeminiErrorKind.SERVER,
    }
)


class GeminiError(RuntimeError):
    def __init__(
        self,
        kind: GeminiErrorKind,
        detail: str,
        retry_after_seconds: float | None = None,
    ) -> None:
        super().__init__(f"{kind.value}: {detail}")
        self.kind = kind
        self.detail = detail
        self.retry_after_seconds = retry_after_seconds

    @property
    def fatal(self) -> bool:
        return self.kind in FATAL_KINDS


Clock = Callable[[], float]
Sleeper = Callable[[float], None]


class GeminiClient:
    def __init__(
        self,
        client: httpx.Client,
        base_url: str,
        api_key: str,
        model: str,
        requests_per_minute: int,
        max_retries: int,
        clock: Clock = time.monotonic,
        sleeper: Sleeper = time.sleep,
    ) -> None:
        if not api_key.strip():
            raise GeminiError(GeminiErrorKind.AUTH, "Gemini API key is not set")
        self._client = client
        self._endpoint = f"{base_url.rstrip('/')}/v1beta/models/{model}:generateContent"
        self._api_key = api_key.strip()
        self._model = model
        self._minimum_interval = SECONDS_PER_MINUTE / requests_per_minute
        self._max_retries = max_retries
        self._clock = clock
        self._sleeper = sleeper
        self._next_request_at: float | None = None

    @property
    def model(self) -> str:
        return self._model

    def generate(
        self,
        system_instruction: str,
        parts: Sequence[str],
        max_output_tokens: int,
    ) -> str | None:
        body = _request_body(system_instruction, parts, max_output_tokens)
        attempt = 0
        while True:
            try:
                return self._send(body)
            except GeminiError as error:
                if error.kind not in RETRYABLE_KINDS or attempt >= self._max_retries:
                    raise
                self._sleeper(_retry_wait(attempt, error.retry_after_seconds))
                attempt += 1

    def _send(self, body: bytes) -> str | None:
        self._wait_for_rate_limit()
        headers = {API_KEY_HEADER: self._api_key, "content-type": "application/json"}
        try:
            with self._client.stream(
                "POST", self._endpoint, content=body, headers=headers
            ) as response:
                payload = _read_capped(response)
                status = response.status_code
                retry_header = response.headers.get("retry-after")
        except httpx.TimeoutException as error:
            raise GeminiError(
                GeminiErrorKind.NETWORK, "Gemini request timed out"
            ) from error
        except httpx.HTTPError as error:
            raise GeminiError(
                GeminiErrorKind.NETWORK, "Gemini cannot be reached"
            ) from error
        if status == 429:
            raise _rate_limit_error(payload, retry_header)
        if status in {401, 403}:
            raise GeminiError(
                GeminiErrorKind.AUTH,
                f"Gemini refused the API key (status {status})",
            )
        if status >= 500:
            raise GeminiError(
                GeminiErrorKind.SERVER, f"Gemini server error (status {status})"
            )
        if status != 200:
            raise GeminiError(
                GeminiErrorKind.REJECTED,
                f"Gemini rejected the request (status {status})",
            )
        return _parse_text(payload)

    def _wait_for_rate_limit(self) -> None:
        now = self._clock()
        if self._next_request_at is not None and now < self._next_request_at:
            self._sleeper(self._next_request_at - now)
            now = self._next_request_at
        self._next_request_at = now + self._minimum_interval


def create_http_client(user_agent: str) -> httpx.Client:
    return httpx.Client(
        timeout=httpx.Timeout(REQUEST_TIMEOUT_SECONDS, connect=CONNECT_TIMEOUT_SECONDS),
        follow_redirects=False,
        trust_env=False,
        headers={"user-agent": user_agent},
    )


def _request_body(
    system_instruction: str, parts: Sequence[str], max_output_tokens: int
) -> bytes:
    request = {
        "systemInstruction": {"parts": [{"text": system_instruction}]},
        "contents": [{"role": "user", "parts": [{"text": part} for part in parts]}],
        "generationConfig": {"temperature": 0, "maxOutputTokens": max_output_tokens},
    }
    return json.dumps(request, ensure_ascii=False).encode("utf-8")


def _read_capped(response: httpx.Response) -> bytes:
    declared = response.headers.get("content-length")
    if (
        declared is not None
        and declared.isdigit()
        and int(declared) > MAX_RESPONSE_BYTES
    ):
        raise _too_large()
    collected = bytearray()
    for piece in response.iter_bytes():
        if len(collected) + len(piece) > MAX_RESPONSE_BYTES:
            raise _too_large()
        collected.extend(piece)
    return bytes(collected)


def _too_large() -> GeminiError:
    return GeminiError(
        GeminiErrorKind.MALFORMED,
        f"Gemini response is larger than {MAX_RESPONSE_BYTES} bytes",
    )


def _rate_limit_error(payload: bytes, retry_header: str | None) -> GeminiError:
    text = payload.decode("utf-8", errors="replace")
    if any(marker in text for marker in DAILY_QUOTA_MARKERS):
        return GeminiError(
            GeminiErrorKind.QUOTA_EXHAUSTED, "Gemini daily quota is exhausted"
        )
    return GeminiError(
        GeminiErrorKind.RATE_LIMITED,
        "Gemini is limiting the request rate",
        retry_after_seconds=_retry_after(payload, retry_header),
    )


def _retry_after(payload: bytes, retry_header: str | None) -> float | None:
    if retry_header is not None:
        try:
            parsed = float(retry_header.strip())
        except ValueError:
            parsed = math.nan
        if math.isfinite(parsed):
            return max(0.0, parsed)
    try:
        document = json.loads(payload)
    except ValueError:
        return None
    error_object = document.get("error") if isinstance(document, dict) else None
    details = error_object.get("details", []) if isinstance(error_object, dict) else []
    if not isinstance(details, list):
        return None
    for detail in details:
        if not isinstance(detail, dict):
            continue
        delay = detail.get("retryDelay")
        if isinstance(delay, str):
            match = RETRY_DELAY_PATTERN.match(delay.strip())
            if match:
                return float(match.group(1))
    return None


def _retry_wait(attempt: int, server_delay: float | None) -> float:
    if server_delay is not None:
        return min(server_delay, MAX_RETRY_SECONDS)
    return float(min(BASE_RETRY_SECONDS * (2**attempt), MAX_RETRY_SECONDS))


def _parse_text(payload: bytes) -> str | None:
    try:
        document = json.loads(payload)
    except ValueError as error:
        raise GeminiError(
            GeminiErrorKind.MALFORMED, "Gemini response is not JSON"
        ) from error
    if not isinstance(document, dict):
        raise GeminiError(GeminiErrorKind.MALFORMED, "Gemini response is not an object")
    feedback = document.get("promptFeedback")
    if isinstance(feedback, dict) and feedback.get("blockReason"):
        return None
    candidates = document.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        return None
    first = candidates[0]
    if not isinstance(first, dict):
        raise GeminiError(
            GeminiErrorKind.MALFORMED, "Gemini candidate is not an object"
        )
    content = first.get("content")
    parts = content.get("parts") if isinstance(content, dict) else None
    if not isinstance(parts, list):
        return None
    texts = [
        part["text"]
        for part in parts
        if isinstance(part, dict)
        and isinstance(part.get("text"), str)
        and not part.get("thought")
    ]
    return " ".join(texts)
