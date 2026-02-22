"""SSE chunk formatters and streaming helpers for OpenAI-compatible responses."""

from __future__ import annotations

import asyncio
import json
import time
from typing import AsyncIterator

AGENT_PREFIX = "［🔍 Data Agent］"
STREAM_WORD_DELAY = 0.025  # seconds between words for typewriter effect

KEEPALIVE_PHRASES: tuple[str, ...] = (
    "Crunching numbers...",
    "Consulting the data spirits...",
    "Rummaging through tables...",
    "Teaching SQL to dance...",
    "Whispering to the warehouse...",
    "Herding stray columns...",
    "Polishing the query plan...",
    "Asking BigQuery nicely...",
    "Sifting through petabytes...",
    "Warming up the result set...",
    "Untangling joins...",
    "Bribing the query optimizer...",
    "Counting every last row...",
    "Performing data alchemy...",
    "Feeding the index gods...",
    "Double-checking the semicolons...",
)


def sse_chunk(
    chunk_id: str,
    model: str,
    *,
    content: str | None = None,
    reasoning_content: str | None = None,
    tool_calls: list[dict] | None = None,
    finish_reason: str | None = None,
    role: str | None = None,
) -> str:
    """Build a single SSE data line in OpenAI chat.completion.chunk format.

    *reasoning_content* is rendered by Langdock in a collapsible thinking box,
    keeping internal agent steps out of the main chat bubble.
    """
    delta: dict = {}
    if role is not None:
        delta["role"] = role
    if content is not None:
        delta["content"] = content
    if reasoning_content is not None:
        delta["reasoning_content"] = reasoning_content
    if tool_calls is not None:
        delta["tool_calls"] = tool_calls
    chunk = {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
            }
        ],
    }
    return f"data: {json.dumps(chunk)}\n\n"


def sse_done() -> str:
    """Terminal SSE marker."""
    return "data: [DONE]\n\n"


def sse_keepalive_comment() -> str:
    """SSE comment to keep connection alive (invisible to clients)."""
    return ": keepalive\n\n"


async def _yield_words(
    chunk_id: str, model: str, text: str
) -> AsyncIterator[str]:
    """Split text into words and yield each as an SSE chunk with a delay."""
    words = text.split(" ")
    for i, word in enumerate(words):
        token = word + (" " if i < len(words) - 1 else "")
        yield sse_chunk(chunk_id, model, content=token)
        await asyncio.sleep(STREAM_WORD_DELAY)


async def sse_generator(
    queue: asyncio.Queue,
    chunk_id: str,
    model: str,
    *,
    keepalive_interval: float = 5.0,
) -> AsyncIterator[str]:
    """Async generator that reads events from a queue and yields SSE strings.

    Events are dicts with keys:
      {"type": "text", "content": "..."}        — main chat content
      {"type": "reasoning", "content": "..."}   — reasoning_content delta
      {"type": "tool_calls", "tool_calls": [...]} — emit tool call
      {"type": "finish", "reason": "stop"|"tool_calls"} — end stream
      {"type": "error", "content": "..."}       — stream error then stop

    A whimsical keepalive phrase is streamed as visible text if no events
    arrive within *keepalive_interval* seconds.
    """
    phrase_idx = 0

    # First chunk: set the role
    yield sse_chunk(chunk_id, model, role="assistant")

    while True:
        try:
            event = await asyncio.wait_for(queue.get(), timeout=keepalive_interval)
        except asyncio.TimeoutError:
            yield sse_keepalive_comment()
            phrase = KEEPALIVE_PHRASES[phrase_idx % len(KEEPALIVE_PHRASES)]
            async for chunk_str in _yield_words(chunk_id, model, f"\n{AGENT_PREFIX} _{phrase}_\n\n"):
                yield chunk_str
            phrase_idx += 1
            continue

        if event["type"] == "text":
            async for chunk_str in _yield_words(chunk_id, model, event["content"]):
                yield chunk_str

        elif event["type"] == "reasoning":
            yield sse_chunk(chunk_id, model, reasoning_content=event["content"])

        elif event["type"] == "tool_calls":
            yield sse_chunk(
                chunk_id,
                model,
                tool_calls=event["tool_calls"],
                finish_reason="tool_calls",
            )
            break

        elif event["type"] == "finish":
            yield sse_chunk(
                chunk_id, model, finish_reason=event.get("reason", "stop")
            )
            break

        elif event["type"] == "error":
            yield sse_chunk(chunk_id, model, content=event["content"])
            yield sse_chunk(chunk_id, model, finish_reason="stop")
            break

    yield sse_done()
