"""Send structured pose measurements to an LLM for qualitative feedback."""

from __future__ import annotations

import json
import logging
from typing import Any

from openai import OpenAI

from yoga_analyzer.config import openai_api_key, openai_base_url, openai_model
from yoga_analyzer.llm.prompts import SYSTEM_PROMPT, build_user_prompt

logger = logging.getLogger(__name__)


class LLMError(Exception):
    """Raised when the LLM stage cannot run."""


def evaluate_pose(pose_name: str, measurements: dict[str, Any]) -> dict[str, Any]:
    api_key = openai_api_key()
    if not api_key:
        raise LLMError(
            "OPENAI_API_KEY is not set. Copy .env.example to .env or export the key, "
            "then rerun the llm/full stage."
        )

    client_kwargs: dict[str, Any] = {"api_key": api_key}
    base_url = openai_base_url()
    if base_url:
        client_kwargs["base_url"] = base_url

    model = openai_model()
    logger.info("Requesting pose evaluation from model %s", model)
    client = OpenAI(**client_kwargs)
    response = client.chat.completions.create(
        model=model,
        temperature=0.3,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(pose_name, measurements)},
        ],
    )
    content = response.choices[0].message.content or ""
    parsed = _parse_evaluation(content)
    parsed["model"] = model
    return parsed


def _parse_evaluation(content: str) -> dict[str, Any]:
    try:
        data = json.loads(content)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        logger.warning("LLM returned non-JSON text; wrapping the raw response")
    return {
        "overall_assessment": content.strip(),
        "detected_issues": [],
        "recommendations": [],
        "disclaimer": "This is a posture-analysis POC, not medical advice.",
        "raw_response": content,
    }
