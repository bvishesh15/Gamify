# ================================================================================
# gemini/client.py  --  Gemini API Client Wrapper
# ================================================================================
#
# PURPOSE:
#   Provides a clean, reusable interface to the Google Gemini 2.5 Flash API
#   with built-in retry logic, rate limiting, and JSON response parsing.
#   All other pipeline modules call this client -- they never import
#   the Gemini SDK directly.
#
# LOGICAL ALGORITHM:
#   GeminiClient wraps two core operations:
#
#     call()       : Send a prompt + images, return raw response text.
#                    Used when the response is a flat string (rare in this pipeline).
#
#     call_json()  : Send a prompt + images, return a parsed Python dict or list.
#                    Uses response_mime_type="application/json" to force Gemini
#                    to return valid JSON.  Falls back to manual JSON parsing with
#                    markdown code-block stripping if the mime type hint is ignored.
#
#   Rate limiting:
#     _rate_limit() enforces a minimum CALL_DELAY_SECONDS gap between successive
#     calls using a timestamp comparison.  This keeps the pipeline within the
#     Gemini free-tier 15 RPM limit without sleeping unnecessarily when the
#     natural processing time already exceeds the gap.
#
#   Retry strategy:
#     - HTTP 429 (quota exceeded): exponential back-off: 30s, 60s, 90s.
#     - JSON parse failure: retry immediately up to MAX_PARSE_RETRIES times.
#     - Other API errors: short back-off (5s, 10s) then raise on 3rd failure.
#
# PREREQUISITES:
#   - pip install google-genai Pillow
#   - Valid Gemini API key loaded via config.py
#
# DEPENDENCIES WITHIN THIS PIPELINE:
#   - Used by:  structure_scanner.py, content_extractor.py, tyk_extractor.py,
#               qa_validator.py, recursive_fixer.py
#   - Uses:     config.py (API key, model name, rate-limit delay)
#               utils/logger.py
#
# NOTES:
#   - Uses the current google-genai SDK (google.generativeai is deprecated).
#   - Images are passed as PIL.Image.Image objects converted to bytes internally.
#   - temperature=0.1 is the default for all extraction/QA calls (determinism).
#   - MAX_PARSE_RETRIES = 2 means a total of 3 attempts for JSON parse failures.
# ================================================================================

from __future__ import annotations

import io
import json
import re
import time
from typing import Union

from google import genai
from google.genai import types
from PIL import Image

import config
from utils.logger import get_logger


# Maximum additional retries for JSON parse failures
_MAX_PARSE_RETRIES = 2

# Maximum total API call attempts (network / quota errors)
_MAX_CALL_ATTEMPTS = 3


class GeminiClient:
    """
    Thin, robust wrapper around the Gemini 2.5 Flash API (google-genai SDK).

    Handles rate limiting, retry logic, and JSON extraction so that
    all pipeline callers receive either clean text or a parsed dict/list.

    Usage:
        client = GeminiClient()
        result = client.call_json(prompt_string, [pil_image1, pil_image2])
    """

    def __init__(self) -> None:
        self._client = genai.Client(api_key=config.GEMINI_API_KEY)
        self._logger = get_logger()
        self._last_call_time: float = 0.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def call(
        self,
        prompt:      str,
        images:      list[Image.Image],
        temperature: float = 0.1,
    ) -> str:
        """
        Send a prompt + images to Gemini, return the raw response text.

        Args:
            prompt:      The prompt string.
            images:      List of PIL Image objects (may be empty for text-only calls).
            temperature: Sampling temperature (0.0 = most deterministic).

        Returns:
            Raw response text from Gemini.

        Raises:
            RuntimeError: If all retry attempts are exhausted.
        """
        contents = self._build_contents(prompt, images)
        cfg      = types.GenerateContentConfig(temperature=temperature)

        for attempt in range(1, _MAX_CALL_ATTEMPTS + 1):
            self._rate_limit()   # enforce gap before EVERY attempt, not just the first
            try:
                self._logger.debug(
                    f"Gemini call attempt {attempt}/{_MAX_CALL_ATTEMPTS} "
                    f"({len(images)} image(s))"
                )
                response = self._client.models.generate_content(
                    model    = config.GEMINI_MODEL,
                    contents = contents,
                    config   = cfg,
                )
                return response.text

            except Exception as exc:
                self._handle_exception(exc, attempt, _MAX_CALL_ATTEMPTS)

        raise RuntimeError(f"Gemini call failed after {_MAX_CALL_ATTEMPTS} attempts.")

    def call_json(
        self,
        prompt: str,
        images: list[Image.Image],
    ) -> Union[dict, list]:
        """
        Send a prompt + images to Gemini and return a parsed JSON object or array.

        Forces JSON output via response_mime_type="application/json".
        Falls back to manual markdown stripping + json.loads if needed.

        Args:
            prompt: The prompt string (describes the expected JSON schema).
            images: List of PIL Image objects.

        Returns:
            Parsed Python dict (object responses) or list (array responses).

        Raises:
            RuntimeError: If valid JSON cannot be obtained after all retries.
        """
        contents = self._build_contents(prompt, images)
        cfg      = types.GenerateContentConfig(
            temperature          = 0.1,
            response_mime_type   = "application/json",
        )

        text           = ""
        parse_failures = 0

        for attempt in range(1, _MAX_CALL_ATTEMPTS + 1):
            self._rate_limit()   # enforce gap before EVERY attempt, not just the first
            try:
                self._logger.debug(
                    f"Gemini JSON call attempt {attempt}/{_MAX_CALL_ATTEMPTS} "
                    f"({len(images)} image(s))"
                )
                response = self._client.models.generate_content(
                    model    = config.GEMINI_MODEL,
                    contents = contents,
                    config   = cfg,
                )
                text = response.text.strip()

                # Strip markdown code fences if present (defensive)
                text = self._strip_code_fences(text)

                return json.loads(text)

            except json.JSONDecodeError as exc:
                parse_failures += 1
                self._logger.warning(
                    f"JSON parse failed (attempt {attempt}): {exc}. "
                    f"Snippet: {text[:200]}"
                )
                if parse_failures > _MAX_PARSE_RETRIES:
                    raise RuntimeError(
                        f"Gemini returned invalid JSON after "
                        f"{_MAX_PARSE_RETRIES + 1} attempts."
                    ) from exc
                time.sleep(3)

            except Exception as exc:
                self._handle_exception(exc, attempt, _MAX_CALL_ATTEMPTS)

        raise RuntimeError(
            f"Gemini JSON call failed after {_MAX_CALL_ATTEMPTS} attempts."
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_contents(prompt: str, images: list[Image.Image]) -> list:
        """
        Convert a prompt string + list of PIL Images into the contents list
        format expected by the google-genai SDK.

        PIL Images are converted to PNG bytes and wrapped in a Part object.
        """
        parts: list = [prompt]
        for img in images:
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            parts.append(
                types.Part.from_bytes(data=buf.getvalue(), mime_type="image/png")
            )
        return parts

    def _rate_limit(self) -> None:
        """
        Enforce a minimum CALL_DELAY_SECONDS gap between API calls.
        Only sleeps for the remaining portion of the gap -- no-op if
        natural processing time already exceeds the required gap.
        """
        elapsed = time.time() - self._last_call_time
        if elapsed < config.CALL_DELAY_SECONDS:
            sleep_time = config.CALL_DELAY_SECONDS - elapsed
            self._logger.debug(f"Rate limit: sleeping {sleep_time:.2f}s")
            time.sleep(sleep_time)
        self._last_call_time = time.time()

    def _handle_exception(
        self, exc: Exception, attempt: int, max_attempts: int
    ) -> None:
        """
        Choose back-off strategy based on exception type.
        Raises on the final attempt; sleeps otherwise.
        """
        exc_str = str(exc)

        # 429 = quota exceeded  |  503 = model overloaded (high demand)
        # Both need the same long exponential back-off — short retries make it worse
        if ("429" in exc_str
                or "503" in exc_str
                or "quota" in exc_str.lower()
                or "resource_exhausted" in exc_str.lower()
                or "service unavailable" in exc_str.lower()
                or "unavailable" in exc_str.lower()):
            wait = 30 * attempt
            self._logger.warning(
                f"Quota/overload error (attempt {attempt}/{max_attempts}). "
                f"Backing off {wait}s ..."
            )
            time.sleep(wait)

        elif attempt < max_attempts:
            wait = 5 * attempt
            self._logger.warning(
                f"API error (attempt {attempt}/{max_attempts}): {exc_str[:120]}. "
                f"Retrying in {wait}s ..."
            )
            time.sleep(wait)

        else:
            self._logger.error(f"API call failed permanently: {exc_str[:200]}")
            raise

    @staticmethod
    def _strip_code_fences(text: str) -> str:
        """Remove markdown code fences (```json...```) from a response string."""
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.MULTILINE)
        text = re.sub(r"\s*```\s*$",        "", text, flags=re.MULTILINE)
        return text.strip()
