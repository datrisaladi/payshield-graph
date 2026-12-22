"""Pluggable LLM synthesis layer with offline deterministic default and Ollama/Groq/OpenAI support."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

import httpx

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SynthesisResult:
    summary: str
    provider: str
    prompt_tokens: int
    completion_tokens: int
    estimated_cost_usd: float


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def synthesize_memo(
    prompt: str,
    offline_summary: str,
    provider: str | None = None,
) -> SynthesisResult:
    """Use configured live provider when available, falling back cleanly to grounded offline output."""
    selected = (provider or os.getenv("PAYSHIELD_LLM_PROVIDER", "offline")).lower().strip()
    in_tok = _estimate_tokens(prompt)

    if selected == "ollama":
        host = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
        model = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
        try:
            resp = httpx.post(
                f"{host}/api/generate",
                json={"model": model, "prompt": prompt, "stream": False, "options": {"temperature": 0.1}},
                timeout=12.0,
            )
            resp.raise_for_status()
            text = resp.json().get("response", "").strip()
            if text:
                out_tok = _estimate_tokens(text)
                return SynthesisResult(text, f"ollama:{model}", in_tok, out_tok, 0.0)
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            logger.warning("Ollama call failed (%s); using offline fallback.", exc)

    if selected in {"groq", "openai"}:
        if selected == "groq":
            api_key = os.getenv("GROQ_API_KEY", "")
            base_url = "https://api.groq.com/openai/v1"
            model = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
            cost_in, cost_out = 0.05e-6, 0.08e-6
        else:
            api_key = os.getenv("OPENAI_API_KEY", "")
            base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
            model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
            cost_in, cost_out = 0.15e-6, 0.60e-6

        if api_key:
            try:
                resp = httpx.post(
                    f"{base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={
                        "model": model,
                        "temperature": 0.1,
                        "max_tokens": 220,
                        "messages": [
                            {"role": "system", "content": "Write a concise, cited payment risk memo using only the provided evidence."},
                            {"role": "user", "content": prompt},
                        ],
                    },
                    timeout=12.0,
                )
                resp.raise_for_status()
                text = resp.json()["choices"][0]["message"]["content"].strip()
                if text:
                    out_tok = _estimate_tokens(text)
                    cost = in_tok * cost_in + out_tok * cost_out
                    return SynthesisResult(text, f"{selected}:{model}", in_tok, out_tok, round(cost, 6))
            except (httpx.HTTPError, ValueError, KeyError, IndexError) as exc:
                logger.warning("%s call failed (%s); using offline fallback.", selected, exc)

    out_tok = _estimate_tokens(offline_summary)
    return SynthesisResult(offline_summary, "offline-grounded", in_tok, out_tok, 0.0)
