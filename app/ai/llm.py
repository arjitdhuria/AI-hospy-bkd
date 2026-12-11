"""Optional large-language-model client.

The assistant works fully offline with the rule-based extractor, the trained ML model and TF-IDF retrieval.
If an LLM is configured, it is used for three narrow jobs, and every output is validated against a
Pydantic schema; invalid or failed calls fall back to the offline path:
  1. Stage 2: extract chief complaint / onset / severity / symptoms from free text in any language
  2. Stage 3: write a grounded explanation from the retrieved passages (it may raise urgency, never lower it)
  3. Reading report photos when Tesseract OCR is not installed

Providers (set in backend/.env):
  LLM_PROVIDER=gemini   GEMINI_API_KEY=...   GEMINI_MODEL=gemini-flash-latest
  LLM_PROVIDER=openai   OPENAI_API_KEY=...   OPENAI_MODEL=...   OPENAI_BASE_URL=https://api.openai.com/v1
                        (any OpenAI-compatible server works, e.g. Groq, or Ollama at http://localhost:11434/v1)
"""
from __future__ import annotations

import base64
import json
import logging
import os
import re
import time

import app.config  # noqa: F401  (loads backend/.env into the environment)

log = logging.getLogger("aihealth.llm")

# HTTP codes worth retrying: model not found (try the next model), rate limit, server overloaded / unavailable
TRANSIENT = {404, 429, 500, 502, 503, 504}


class LLMClient:
    def __init__(self) -> None:
        self.provider = os.getenv("LLM_PROVIDER", "").strip().lower()
        if not self.provider:
            self.provider = "gemini" if os.getenv("GEMINI_API_KEY") else ("openai" if os.getenv("OPENAI_API_KEY") else "none")
        self.timeout = float(os.getenv("LLM_TIMEOUT_SECONDS", "30"))
        self.gemini_key = os.getenv("GEMINI_API_KEY", "")
        self.gemini_model = os.getenv("GEMINI_MODEL", "gemini-flash-latest")
        # Newer Flash models "think" before answering (default MEDIUM), which can take longer than our time limit.
        # Ask for low thinking; older models that do not know the setting are retried without it automatically.
        self.gemini_thinking = os.getenv("GEMINI_THINKING", "low").strip().lower()
        self._send_thinking = self.gemini_thinking not in ("", "off", "none", "default")
        # tried in order when the main model is overloaded (503) or rate-limited (429)
        self.gemini_fallbacks = [m.strip() for m in os.getenv("GEMINI_FALLBACK_MODELS", "gemini-flash-lite-latest").split(",")
                                 if m.strip() and m.strip() != self.gemini_model]
        self.openai_key = os.getenv("OPENAI_API_KEY", "")
        self.openai_model = os.getenv("OPENAI_MODEL", "")
        self.openai_base = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.last_error: str | None = None
        self._disabled_until = 0.0

    @property
    def enabled(self) -> bool:
        if self.provider == "gemini":
            return bool(self.gemini_key)
        if self.provider == "openai":
            return bool(self.openai_model) and (bool(self.openai_key) or "localhost" in self.openai_base
                                                or "127.0.0.1" in self.openai_base)
        return False

    @property
    def model_name(self) -> str:
        if not self.enabled:
            return "none"
        return f"{self.provider}:{self.gemini_model if self.provider == 'gemini' else self.openai_model}"

    # ------------------------------------------------------------------ public
    def json(self, system: str, user: str, image: bytes | None = None, mime: str = "image/jpeg") -> dict | None:
        """Ask for a JSON object. Returns None on any failure (caller falls back)."""
        if not self.enabled or time.time() < self._disabled_until:
            return None
        try:
            raw = self._gemini(system, user, image, mime, True) if self.provider == "gemini" \
                else self._openai(system, user, image, mime, True)
        except Exception as exc:  # network, quota, bad key ...
            self._fail(exc)
            return None
        try:
            return _parse_json(raw)
        except ValueError as exc:  # one bad reply is not a reason to switch the LLM off for a minute
            self.last_error = f"unusable JSON: {exc}"
            log.warning("LLM returned unusable JSON (%s); using offline path for this step", exc)
            return None

    def text(self, system: str, user: str, image: bytes | None = None, mime: str = "image/jpeg") -> str | None:
        if not self.enabled or time.time() < self._disabled_until:
            return None
        try:
            return self._gemini(system, user, image, mime, False) if self.provider == "gemini" \
                else self._openai(system, user, image, mime, False)
        except Exception as exc:
            self._fail(exc)
            return None

    def vision_ocr(self, data: bytes, mime: str = "image/jpeg") -> str:
        out = self.text("You transcribe medical documents exactly. Output only the text you can read, line by line.",
                        "Transcribe all text in this image.", image=data, mime=mime)
        return out or ""

    # ------------------------------------------------------------------ providers
    def _fail(self, exc: Exception) -> None:
        self.last_error = str(exc)[:300]
        log.warning("LLM call failed (%s); using offline path", self.last_error)
        # Temporary problems (overloaded / rate-limited) pause the LLM briefly; anything else (no internet,
        # bad key) pauses it for a minute so the app stays fast offline.
        status = getattr(getattr(exc, "response", None), "status_code", None)
        slow = "timeout" in type(exc).__name__.lower() or "timed out" in str(exc).lower()
        slow = slow or isinstance(exc, ValueError)  # empty / blocked reply: try again soon, not after a minute
        self._disabled_until = time.time() + (10 if status in TRANSIENT or slow else 60)

    def _gemini(self, system: str, user: str, image: bytes | None, mime: str, want_json: bool) -> str:
        import httpx
        parts: list[dict] = [{"text": user}]
        if image is not None:
            parts.append({"inline_data": {"mime_type": mime, "data": base64.b64encode(image).decode()}})
        body: dict = {"systemInstruction": {"parts": [{"text": system}]},
                      "contents": [{"role": "user", "parts": parts}]}
        config: dict = {"responseMimeType": "application/json"} if want_json else {}
        if self._send_thinking:
            config["thinkingConfig"] = {"thinkingLevel": self.gemini_thinking}
        if config:
            body["generationConfig"] = config
        deadline = time.time() + self.timeout
        models = [self.gemini_model, *self.gemini_fallbacks]
        last_exc: Exception | None = None
        for i, model in enumerate(models):
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            attempt = 0
            while attempt < 2:                             # one quick retry per model on a temporary error
                remaining = deadline - time.time()
                if remaining < 1:
                    raise last_exc or TimeoutError("LLM time budget used up")
                # keep a third of the time for the fallback model if the main one is slow
                budget = remaining * 0.65 if i < len(models) - 1 else remaining
                try:
                    r = httpx.post(url, json=body, headers={"x-goog-api-key": self.gemini_key}, timeout=budget)
                    if r.status_code == 400 and "thinking" in r.text.lower() and "generationConfig" in body \
                            and "thinkingConfig" in body["generationConfig"]:
                        # this model does not support the thinking setting: drop it for good and retry at once
                        log.info("Gemini model %s does not accept thinkingConfig; sending requests without it", model)
                        self._send_thinking = False
                        body["generationConfig"].pop("thinkingConfig")
                        if not body["generationConfig"]:
                            body.pop("generationConfig")
                        continue
                    r.raise_for_status()
                    data = r.json()
                    cand = (data.get("candidates") or [{}])[0]
                    text = "".join(p.get("text", "") for p in (cand.get("content") or {}).get("parts", []))
                    if not text:
                        raise ValueError(f"empty reply (finishReason={cand.get('finishReason')})")
                    if model != self.gemini_model:
                        log.info("LLM answered with fallback model %s", model)
                    return text
                except httpx.HTTPStatusError as exc:
                    last_exc = exc
                    if exc.response.status_code not in TRANSIENT:
                        raise                               # bad key, bad request: retrying will not help
                    if exc.response.status_code == 404:
                        break                               # model name retired: try the next model
                    if attempt == 0:
                        time.sleep(min(1.5, max(0.0, deadline - time.time() - 1)))
                except httpx.TimeoutException as exc:
                    last_exc = exc
                    log.info("Gemini model %s was too slow; trying the next model", model)
                    break                                   # slow model: go straight to the faster fallback
                attempt += 1
        raise last_exc or RuntimeError("no Gemini model available")

    def _openai(self, system: str, user: str, image: bytes | None, mime: str, want_json: bool) -> str:
        import httpx
        content: list[dict] | str = user
        if image is not None:
            content = [{"type": "text", "text": user},
                       {"type": "image_url",
                        "image_url": {"url": f"data:{mime};base64,{base64.b64encode(image).decode()}"}}]
        body: dict = {"model": self.openai_model,
                      "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}]}
        if want_json:
            body["response_format"] = {"type": "json_object"}
        headers = {"Authorization": f"Bearer {self.openai_key}"} if self.openai_key else {}
        r = httpx.post(f"{self.openai_base}/chat/completions", json=body, headers=headers, timeout=self.timeout)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]


def _parse_json(raw: str) -> dict:
    raw = (raw or "").strip()
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        raise ValueError("model did not return JSON")
    data = json.loads(m.group(0))
    if not isinstance(data, dict):
        raise ValueError("model JSON is not an object")
    return data


llm = LLMClient()
