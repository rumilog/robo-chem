"""
Shared LLM access: structured output, vision input, honest key handling.

Merged in from robomail_Aliyah/agents/llm_client.py, which is where the project's
ChatGPT call lives. Every agent in this package goes through here so that model
selection, JSON-schema enforcement and missing-key behaviour are defined once.

Two additions for this repo:

  * :func:`image_block_from_array` -- the cage and the simulated cage hand back
    numpy frames, not files on disk, and they do not agree on channel order:
    RealSense streams bgr8 and MuJoCo renders RGB. Encoding one as the other
    sends the model a picture with its reds and blues swapped, which is exactly
    the kind of thing a scene-understanding agent quietly gets wrong rather than
    failing on. The order is therefore explicit at every call site.
  * ``max_output_tokens`` handling for models that reject ``temperature``.

Key policy: no API key is hardcoded. With none set, :class:`MissingAPIKeyError`
names the agent that needed it, and the orchestrator records which stage could
not run rather than skipping it silently.
"""

from __future__ import annotations

import base64
import json
import time
import mimetypes
from pathlib import Path
from typing import Any, List

import numpy as np

from . import config


class MissingAPIKeyError(RuntimeError):
    """Raised when an LLM call is attempted with no API key configured."""

    def __init__(self, agent: str) -> None:
        self.agent = agent
        super().__init__(
            f"{agent}: no API key. Set {config.ENV_API_KEY} in the environment or in "
            f"the repo's .env (which may spell it 'openai_api_key'). "
            f"Optionally set {config.ENV_BASE_URL} for an OpenAI-compatible endpoint. "
            "No key is read from anywhere else or hardcoded."
        )


class LLMResponseError(RuntimeError):
    """The provider returned something that did not satisfy the requested schema."""


def encode_image(image_path) -> tuple:
    """Return ``(base64_payload, mime_type)`` for an image on disk."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"image not found: {path}")
    mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    return base64.b64encode(path.read_bytes()).decode("utf-8"), mime


def image_block(image_path, detail: str = "high") -> dict:
    """Vision content block for an image file."""
    payload, mime = encode_image(image_path)
    return {
        "type": "image_url",
        "image_url": {"url": f"data:{mime};base64,{payload}", "detail": detail},
    }


def image_block_from_array(
    frame: np.ndarray,
    *,
    color_order: str = "bgr",
    detail: str = "high",
    max_width: int = 1024,
) -> dict:
    """
    Vision content block for a camera frame held in memory.

    Args:
        frame: HxWx3 uint8 image.
        color_order: ``"bgr"`` for a RealSense frame, ``"rgb"`` for a rendered
            one. See :attr:`robochem.vision.VisionSystem.frame_color_order`.
        detail: OpenAI image detail tier.
        max_width: Downscale wider frames. 848-wide cage frames go through
            untouched; this only guards against a caller handing over something
            much larger than the model needs.
    """
    import cv2

    if frame is None:
        raise ValueError("frame is None")
    image = np.asarray(frame)
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    if str(color_order).lower() == "rgb":
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)   # imencode expects BGR
    if image.shape[1] > max_width:
        scale = max_width / float(image.shape[1])
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    ok, buffer = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        raise ValueError("failed to JPEG-encode the frame")
    payload = base64.b64encode(buffer).decode("utf-8")
    return {
        "type": "image_url",
        "image_url": {"url": f"data:image/jpeg;base64,{payload}", "detail": detail},
    }


def text_block(text: str) -> dict:
    """Plain-text content block."""
    return {"type": "text", "text": text}


def get_client(agent: str):
    """Construct an OpenAI-compatible client, or raise a clear, actionable error."""
    key = config.api_key()
    if not key:
        raise MissingAPIKeyError(agent)
    try:
        from openai import OpenAI
    except ImportError as exc:  # pragma: no cover - environment, not logic
        raise RuntimeError(
            "The openai package is not installed. Run: pip install -r requirements.txt"
        ) from exc
    kwargs: dict = {"api_key": key}
    url = config.base_url()
    if url:
        kwargs["base_url"] = url
    return OpenAI(**kwargs)


#: Errors that say nothing about the request, only about getting it there.
_TRANSIENT = ("APIConnectionError", "APITimeoutError", "RateLimitError",
              "InternalServerError", "ServiceUnavailableError")
#: Seconds to wait before each retry of a transient failure: about 12
#: minutes in all. It was 3/10/30/60 (under 2 minutes) until 2026-10-19,
#: when a "Connection error" blocked a real run at sub-task 3 after 103 s;
#: the API answered again later. Waiting costs nothing but time, while a
#: blocked run has to be resumed by hand.
_BACKOFF = (3, 10, 30, 60, 120, 180, 300)


def _create(agent: str, client, request: dict):
    """
    One chat completion, retried through transient transport failures.

    A DNS hiccup on 2026-10-02 killed two sim runs outright: the openai
    client's own two quick retries were spent within a second, and the
    APIConnectionError escaped every stage's handler. Now it waits it out
    for about twelve minutes, then reports a blocked stage rather than a
    crash.
    """
    last = None
    for attempt, wait in enumerate((0,) + _BACKOFF):
        if wait:
            print(f"[llm] {agent}: model unreachable ({type(last).__name__}: "
                  f"{str(last)[:160]}), retrying in {wait}s ({attempt}/{len(_BACKOFF)})")
            time.sleep(wait)
        try:
            return client.chat.completions.create(**request)
        except Exception as exc:
            if type(exc).__name__ not in _TRANSIENT:
                raise
            last = exc
    raise LLMResponseError(f"{agent}: could not reach the model after "
                           f"{len(_BACKOFF)} retries: {last}") from last


def structured_completion(
    *,
    agent: str,
    model: str,
    system_prompt: str,
    user_content: List[dict],
    schema: dict,
    schema_name: str,
    temperature=0.0,
    client: Any = None,
) -> dict:
    """
    Call the model and return a dict matching ``schema``.

    Uses strict JSON-schema structured output. If the provider rejects
    ``response_format=json_schema`` we retry in JSON-object mode with the schema
    inlined in the system prompt; either way the result is re-checked by the
    caller, so a model that invents a skill name produces a reported failure
    rather than a silent one.

    ``client`` exists so tests can inject a transport double. Production callers
    leave it None.
    """
    client = client or get_client(agent)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]
    request: dict = {
        "model": model,
        "messages": messages,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": schema_name, "schema": schema, "strict": True},
        },
    }
    if temperature is not None:
        request["temperature"] = temperature

    try:
        completion = _create(agent, client, request)
    except LLMResponseError:
        raise
    except Exception as exc:
        if _mentions(exc, "temperature"):
            # Reasoning models reject a temperature override. Drop it and retry
            # rather than making the whole tier unusable.
            request.pop("temperature", None)
            completion = _create(agent, client, request)
        elif _looks_like_schema_unsupported(exc):
            request["response_format"] = {"type": "json_object"}
            request["messages"] = [
                {
                    "role": "system",
                    "content": (
                        system_prompt
                        + "\n\nRespond with a single JSON object matching this schema "
                          "exactly:\n"
                        + json.dumps(schema, indent=2)
                    ),
                },
                messages[1],
            ]
            completion = _create(agent, client, request)
        else:
            raise

    raw = completion.choices[0].message.content
    for warmth in (0.3, 0.6):
        if raw and _parses(raw):
            break
        # Ask again before giving up. Strict schema output still comes back
        # broken now and then -- twice in one sim run on 2026-10-02 the skill
        # call for stir did, and on 2026-10-03 a pour call came back cut off
        # twice running and blocked the task. At temperature 0 the same prompt
        # tends to repeat the same output, so the retries run warmer.
        if "temperature" in request:
            request["temperature"] = warmth
        completion = _create(agent, client, request)
        raw = completion.choices[0].message.content
    if not raw:
        raise LLMResponseError(f"{agent}: model returned an empty response")
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise LLMResponseError(
            f"{agent}: model response was not valid JSON: {raw[:400]}"
        ) from exc
    if not isinstance(parsed, dict):
        raise LLMResponseError(
            f"{agent}: expected a JSON object, got {type(parsed).__name__}"
        )
    return parsed


def tool_completion(
    *,
    agent: str,
    model: str,
    system_prompt: str,
    user_content: List[dict],
    tools: List[dict],
    handlers: dict,
    schema: dict,
    schema_name: str,
    max_rounds: int = 6,
    temperature=0.2,
    client: Any = None,
    on_call=None,
) -> dict:
    """
    Let the model call tools until it is ready, then return its answer as a
    dict matching ``schema``.

    ``tools`` are OpenAI function definitions; ``handlers`` maps each name to
    a callable taking the call's arguments and returning ``(text, images)``:
    the text goes back as the tool result, and the images (content blocks)
    follow in a user message, because a tool result can only be text. After
    ``max_rounds`` rounds the tools are withdrawn and the answer is required.
    ``on_call(name, args, text)`` is told about every call.
    """
    client = client or get_client(agent)
    messages: List[dict] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]
    response_format = {
        "type": "json_schema",
        "json_schema": {"name": schema_name, "schema": schema, "strict": True},
    }
    for round_ in range(max_rounds + 1):
        final = round_ == max_rounds
        if final:
            messages.append({"role": "user", "content": [text_block(
                "No more tool calls: write the answer now from what you have.")]})
        request: dict = {"model": model, "messages": messages,
                         "response_format": response_format}
        if not final:
            request["tools"] = tools
        if temperature is not None:
            request["temperature"] = temperature
        try:
            completion = _create(agent, client, request)
        except LLMResponseError:
            raise
        except Exception as exc:
            if not _mentions(exc, "temperature"):
                raise
            request.pop("temperature", None)
            temperature = None
            completion = _create(agent, client, request)
        message = completion.choices[0].message
        calls = list(getattr(message, "tool_calls", None) or [])
        if calls and not final:
            messages.append({
                "role": "assistant",
                "content": message.content or "",
                "tool_calls": [{"id": c.id, "type": "function",
                                "function": {"name": c.function.name,
                                             "arguments": c.function.arguments}}
                               for c in calls],
            })
            images: List[dict] = []
            for call in calls:
                name = call.function.name
                try:
                    args = json.loads(call.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                handler = handlers.get(name)
                if handler is None:
                    text, shown = f"unknown tool {name!r}", []
                else:
                    try:
                        text, shown = handler(**args)
                    except Exception as exc:
                        text, shown = f"{name} failed: {type(exc).__name__}: {exc}", []
                if on_call is not None:
                    on_call(name, args, text)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": text})
                images += list(shown or [])
            if images:
                messages.append({"role": "user", "content":
                                 [text_block("The images from the tool calls above:")] + images})
            continue
        raw = message.content
        if not raw:
            raise LLMResponseError(f"{agent}: model returned an empty response")
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise LLMResponseError(
                f"{agent}: model response was not valid JSON: {raw[:400]}") from exc
        if not isinstance(parsed, dict):
            raise LLMResponseError(f"{agent}: expected a JSON object, got {type(parsed).__name__}")
        return parsed
    raise LLMResponseError(f"{agent}: no answer after {max_rounds} tool rounds")


def _parses(raw: str) -> bool:
    try:
        json.loads(raw)
        return True
    except (json.JSONDecodeError, TypeError):
        return False


def chat_create(client, **request):
    """
    ``client.chat.completions.create`` for the direct calls outside this
    module (instruction sheet, cup labels), with the same model tolerance as
    :func:`structured_completion`: a rejected ``temperature`` is dropped, and
    a rejected ``max_tokens`` is dropped too. gpt-5.5 and gpt-6-* accept only
    the default temperature, and on 2026-10-20 a gpt-6-astra dry run blocked
    at the goal stage on the instruction parser's ``temperature=0``. The
    token cap is removed rather than renamed to ``max_completion_tokens``,
    because on a reasoning model that cap also counts hidden reasoning and a
    100-token answer can come back empty.
    """
    for _ in range(3):
        try:
            return client.chat.completions.create(**request)
        except Exception as exc:
            if "temperature" in request and _mentions(exc, "temperature"):
                request.pop("temperature")
            elif "max_tokens" in request and _mentions(exc, "max_tokens"):
                request.pop("max_tokens")
            else:
                raise
    return client.chat.completions.create(**request)


def _mentions(exc: Exception, word: str) -> bool:
    return word in str(exc).lower()


def _looks_like_schema_unsupported(exc: Exception) -> bool:
    text = str(exc).lower()
    return "response_format" in text or "json_schema" in text or "unsupported" in text
