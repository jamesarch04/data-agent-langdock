"""SSE event builders and streaming generator for the OpenAI Responses API."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from typing import Any, AsyncIterator

AGENT_PREFIX = "［🔍 Data Agent］"
STREAM_WORD_DELAY = 0.025  # seconds between words for typewriter effect

KEEPALIVE_PHRASES: tuple[str, ...] = (
    "🔢 Crunching numbers...",
    "🔮 Consulting the data spirits...",
    "💬 Slacking Adrien to ask for help... (just kidding)",
    "🗄️ Rummaging through tables...",
    "💃 Teaching SQL to dance...",
    "🤫 Whispering to the warehouse...",
    "🐑 Herding stray columns...",
    "✨ Polishing the query plan...",
    "🙏 Asking BigQuery nicely...",
    "🔍 Sifting through petabytes...",
    "♨️ Warming up the result set...",
    "🪢 Untangling joins...",
    "💰 Bribing the query optimizer...",
    "🔢 Counting every last row...",
    "⚗️ Performing data alchemy...",
    "🙇 Feeding the index gods...",
    "✅ Double-checking the semicolons...",
)


# ── Sequence counter ─────────────────────────────────────────────


class SequenceCounter:
    """Monotonically increasing sequence number for SSE events."""

    def __init__(self) -> None:
        self._n = 0

    def next(self) -> int:
        val = self._n
        self._n += 1
        return val


# ── Core SSE helpers ─────────────────────────────────────────────


def sse_event(event_type: str, data: dict[str, Any]) -> str:
    """Build a Responses API SSE event string.

    Format:
        event: response.output_text.delta
        data: {"type": "response.output_text.delta", ...}
    """
    data["type"] = event_type
    return f"event: {event_type}\ndata: {json.dumps(data)}\n\n"


def sse_keepalive() -> str:
    """SSE comment to keep connection alive (invisible to clients)."""
    return ": keepalive\n\n"


# ── Response object builders ────────────────────────────────────


def build_response_skeleton(
    resp_id: str, model: str, *, status: str = "in_progress"
) -> dict[str, Any]:
    """Build the top-level response object used in lifecycle events."""
    return {
        "id": resp_id,
        "object": "response",
        "status": status,
        "created_at": int(time.time()),
        "model": model,
        "output": [],
        "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
    }


def build_message_item(
    msg_id: str, text: str = "", *, status: str = "completed"
) -> dict[str, Any]:
    """Build a message output item."""
    return {
        "id": msg_id,
        "type": "message",
        "role": "assistant",
        "status": status,
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


def build_function_call_item(
    fc_id: str,
    call_id: str,
    name: str,
    arguments: str,
    *,
    status: str = "completed",
) -> dict[str, Any]:
    """Build a function_call output item."""
    return {
        "id": fc_id,
        "type": "function_call",
        "call_id": call_id,
        "name": name,
        "arguments": arguments,
        "status": status,
    }


def build_reasoning_item(
    item_id: str, *, status: str = "in_progress"
) -> dict[str, Any]:
    """Build a reasoning output item."""
    return {
        "id": item_id,
        "type": "reasoning",
        "status": status,
        "summary": [],
        "content": [],
    }


# ── Response lifecycle events ───────────────────────────────────


def emit_response_created(
    response: dict[str, Any], seq: SequenceCounter
) -> str:
    return sse_event(
        "response.created", {"response": response, "sequence_number": seq.next()}
    )


def emit_response_in_progress(
    response: dict[str, Any], seq: SequenceCounter
) -> str:
    return sse_event(
        "response.in_progress",
        {"response": response, "sequence_number": seq.next()},
    )


def emit_response_completed(
    response: dict[str, Any], seq: SequenceCounter
) -> str:
    return sse_event(
        "response.completed",
        {"response": response, "sequence_number": seq.next()},
    )


def emit_response_failed(
    response: dict[str, Any], seq: SequenceCounter
) -> str:
    return sse_event(
        "response.failed",
        {"response": response, "sequence_number": seq.next()},
    )


# ── Output item events ──────────────────────────────────────────


def emit_output_item_added(
    output_index: int, item: dict[str, Any], seq: SequenceCounter
) -> str:
    return sse_event(
        "response.output_item.added",
        {
            "output_index": output_index,
            "item": item,
            "sequence_number": seq.next(),
        },
    )


def emit_output_item_done(
    output_index: int, item: dict[str, Any], seq: SequenceCounter
) -> str:
    return sse_event(
        "response.output_item.done",
        {
            "output_index": output_index,
            "item": item,
            "sequence_number": seq.next(),
        },
    )


# ── Reasoning summary events (planner/tools/reflector) ──────────


def emit_reasoning_summary_part_added(
    item_id: str,
    output_index: int,
    summary_index: int,
    seq: SequenceCounter,
) -> str:
    return sse_event(
        "response.reasoning_summary_part.added",
        {
            "item_id": item_id,
            "output_index": output_index,
            "summary_index": summary_index,
            "part": {"type": "summary_text", "text": ""},
            "sequence_number": seq.next(),
        },
    )


def emit_reasoning_summary_text_delta(
    item_id: str,
    output_index: int,
    summary_index: int,
    delta: str,
    seq: SequenceCounter,
) -> str:
    return sse_event(
        "response.reasoning_summary_text.delta",
        {
            "item_id": item_id,
            "output_index": output_index,
            "summary_index": summary_index,
            "delta": delta,
            "sequence_number": seq.next(),
        },
    )


def emit_reasoning_summary_text_done(
    item_id: str,
    output_index: int,
    summary_index: int,
    text: str,
    seq: SequenceCounter,
) -> str:
    return sse_event(
        "response.reasoning_summary_text.done",
        {
            "item_id": item_id,
            "output_index": output_index,
            "summary_index": summary_index,
            "text": text,
            "sequence_number": seq.next(),
        },
    )


def emit_reasoning_summary_part_done(
    item_id: str,
    output_index: int,
    summary_index: int,
    text: str,
    seq: SequenceCounter,
) -> str:
    return sse_event(
        "response.reasoning_summary_part.done",
        {
            "item_id": item_id,
            "output_index": output_index,
            "summary_index": summary_index,
            "part": {"type": "summary_text", "text": text},
            "sequence_number": seq.next(),
        },
    )


# ── Reasoning text events (Claude extended thinking) ─────────────


def emit_reasoning_text_delta(
    item_id: str,
    output_index: int,
    content_index: int,
    delta: str,
    seq: SequenceCounter,
) -> str:
    return sse_event(
        "response.reasoning_text.delta",
        {
            "item_id": item_id,
            "output_index": output_index,
            "content_index": content_index,
            "delta": delta,
            "sequence_number": seq.next(),
        },
    )


def emit_reasoning_text_done(
    item_id: str,
    output_index: int,
    content_index: int,
    text: str,
    seq: SequenceCounter,
) -> str:
    return sse_event(
        "response.reasoning_text.done",
        {
            "item_id": item_id,
            "output_index": output_index,
            "content_index": content_index,
            "text": text,
            "sequence_number": seq.next(),
        },
    )


# ── Message text events (final answer) ──────────────────────────


def emit_content_part_added(
    item_id: str,
    output_index: int,
    content_index: int,
    seq: SequenceCounter,
) -> str:
    return sse_event(
        "response.content_part.added",
        {
            "item_id": item_id,
            "output_index": output_index,
            "content_index": content_index,
            "part": {"type": "output_text", "text": "", "annotations": []},
            "sequence_number": seq.next(),
        },
    )


def emit_output_text_delta(
    item_id: str,
    output_index: int,
    content_index: int,
    delta: str,
    seq: SequenceCounter,
) -> str:
    return sse_event(
        "response.output_text.delta",
        {
            "item_id": item_id,
            "output_index": output_index,
            "content_index": content_index,
            "delta": delta,
            "sequence_number": seq.next(),
        },
    )


def emit_output_text_done(
    item_id: str,
    output_index: int,
    content_index: int,
    text: str,
    seq: SequenceCounter,
) -> str:
    return sse_event(
        "response.output_text.done",
        {
            "item_id": item_id,
            "output_index": output_index,
            "content_index": content_index,
            "text": text,
            "sequence_number": seq.next(),
        },
    )


def emit_content_part_done(
    item_id: str,
    output_index: int,
    content_index: int,
    text: str,
    seq: SequenceCounter,
) -> str:
    return sse_event(
        "response.content_part.done",
        {
            "item_id": item_id,
            "output_index": output_index,
            "content_index": content_index,
            "part": {"type": "output_text", "text": text, "annotations": []},
            "sequence_number": seq.next(),
        },
    )


# ── Function call events ────────────────────────────────────────


def emit_function_call_args_delta(
    item_id: str,
    output_index: int,
    delta: str,
    seq: SequenceCounter,
) -> str:
    return sse_event(
        "response.function_call_arguments.delta",
        {
            "item_id": item_id,
            "output_index": output_index,
            "delta": delta,
            "sequence_number": seq.next(),
        },
    )


def emit_function_call_args_done(
    item_id: str,
    output_index: int,
    name: str,
    arguments: str,
    seq: SequenceCounter,
) -> str:
    return sse_event(
        "response.function_call_arguments.done",
        {
            "item_id": item_id,
            "output_index": output_index,
            "name": name,
            "arguments": arguments,
            "sequence_number": seq.next(),
        },
    )


# ── Close helpers ────────────────────────────────────────────────


def close_reasoning_item_events(
    reasoning_id: str,
    output_index: int,
    summary_texts: list[str],
    thinking_texts: list[str],
    seq: SequenceCounter,
) -> list[str]:
    """Build the events to close a reasoning output item."""
    item = build_reasoning_item(reasoning_id, status="completed")
    item["summary"] = [
        {"type": "summary_text", "text": t} for t in summary_texts
    ]
    item["content"] = [
        {"type": "reasoning_text", "text": t} for t in thinking_texts
    ]
    return [emit_output_item_done(output_index, item, seq)]


def close_message_item_events(
    msg_id: str,
    output_index: int,
    full_text: str,
    seq: SequenceCounter,
) -> list[str]:
    """Build the events to close a message output item."""
    events: list[str] = []
    events.append(emit_output_text_done(msg_id, output_index, 0, full_text, seq))
    events.append(emit_content_part_done(msg_id, output_index, 0, full_text, seq))
    events.append(
        emit_output_item_done(
            output_index, build_message_item(msg_id, full_text), seq
        )
    )
    return events


# ── Main streaming generator ────────────────────────────────────


async def responses_sse_generator(
    queue: asyncio.Queue,
    resp_id: str,
    model: str,
    *,
    keepalive_interval: float = 5.0,
) -> AsyncIterator[str]:
    """Async generator that reads internal events from a queue and yields
    Responses API SSE event strings.

    Internal event types from the graph runner:
      {"type": "reasoning", "content": "..."}  — planner/tools/reflector output
      {"type": "thinking",  "content": "..."}  — Claude extended thinking blocks
      {"type": "text",      "content": "..."}  — final answer text
      {"type": "tool_calls", "tool_calls": [...]} — function calls to emit
      {"type": "finish",    "reason": "stop"}  — end stream
      {"type": "error",     "content": "..."}  — error
    """
    seq = SequenceCounter()
    reasoning_id = f"rs_{uuid.uuid4().hex[:12]}"
    msg_id = f"msg_{uuid.uuid4().hex[:12]}"

    # Accumulated state
    full_text = ""
    summary_texts: list[str] = []
    thinking_texts: list[str] = []
    summary_index = 0
    thinking_content_index = 0
    output_items: list[dict[str, Any]] = []
    state = "REASONING"  # REASONING → TEXT

    skeleton = build_response_skeleton(resp_id, model)

    # 1. Response lifecycle start
    yield emit_response_created(skeleton, seq)
    yield emit_response_in_progress(skeleton, seq)

    # 2. Open reasoning output item
    yield emit_output_item_added(
        0, build_reasoning_item(reasoning_id), seq
    )

    phrase_idx = 0

    while True:
        try:
            event = await asyncio.wait_for(
                queue.get(), timeout=keepalive_interval
            )
        except asyncio.TimeoutError:
            yield sse_keepalive()
            phrase = KEEPALIVE_PHRASES[phrase_idx % len(KEEPALIVE_PHRASES)]
            if state == "REASONING":
                summary_texts.append(phrase)
                yield emit_reasoning_summary_part_added(
                    reasoning_id, 0, summary_index, seq
                )
                yield emit_reasoning_summary_text_delta(
                    reasoning_id, 0, summary_index, phrase, seq
                )
                yield emit_reasoning_summary_text_done(
                    reasoning_id, 0, summary_index, phrase, seq
                )
                yield emit_reasoning_summary_part_done(
                    reasoning_id, 0, summary_index, phrase, seq
                )
                summary_index += 1
            elif state == "TEXT":
                words = phrase.split(" ")
                for i, word in enumerate(words):
                    token = word + (" " if i < len(words) - 1 else "")
                    full_text += token
                    yield emit_output_text_delta(msg_id, 1, 0, token, seq)
                    await asyncio.sleep(STREAM_WORD_DELAY)
            phrase_idx += 1
            continue

        etype = event["type"]

        # ── REASONING state ──────────────────────────────────────

        if state == "REASONING":
            if etype == "reasoning":
                content = event["content"]
                summary_texts.append(content)
                yield emit_reasoning_summary_part_added(
                    reasoning_id, 0, summary_index, seq
                )
                yield emit_reasoning_summary_text_delta(
                    reasoning_id, 0, summary_index, content, seq
                )
                yield emit_reasoning_summary_text_done(
                    reasoning_id, 0, summary_index, content, seq
                )
                yield emit_reasoning_summary_part_done(
                    reasoning_id, 0, summary_index, content, seq
                )
                summary_index += 1

            elif etype == "thinking":
                content = event["content"]
                thinking_texts.append(content)
                yield emit_reasoning_text_delta(
                    reasoning_id, 0, thinking_content_index, content, seq
                )
                yield emit_reasoning_text_done(
                    reasoning_id, 0, thinking_content_index, content, seq
                )
                thinking_content_index += 1

            elif etype == "text":
                # Close reasoning, switch to TEXT
                for e in close_reasoning_item_events(
                    reasoning_id, 0, summary_texts, thinking_texts, seq
                ):
                    yield e
                output_items.append(
                    _build_completed_reasoning(
                        reasoning_id, summary_texts, thinking_texts
                    )
                )

                # Open message item
                state = "TEXT"
                yield emit_output_item_added(
                    1,
                    build_message_item(msg_id, "", status="in_progress"),
                    seq,
                )
                yield emit_content_part_added(msg_id, 1, 0, seq)

                # Stream the text word-by-word
                content = event["content"]
                words = content.split(" ")
                for i, word in enumerate(words):
                    token = word + (" " if i < len(words) - 1 else "")
                    full_text += token
                    yield emit_output_text_delta(msg_id, 1, 0, token, seq)
                    await asyncio.sleep(STREAM_WORD_DELAY)

            elif etype == "tool_calls":
                # Close reasoning, emit function calls, complete
                for e in close_reasoning_item_events(
                    reasoning_id, 0, summary_texts, thinking_texts, seq
                ):
                    yield e
                output_items.append(
                    _build_completed_reasoning(
                        reasoning_id, summary_texts, thinking_texts
                    )
                )
                fc_events, fc_items = _emit_function_calls(
                    event["tool_calls"], len(output_items), seq
                )
                for e in fc_events:
                    yield e
                output_items.extend(fc_items)
                yield emit_response_completed(
                    _build_final_response(resp_id, model, output_items),
                    seq,
                )
                break

            elif etype == "finish":
                for e in close_reasoning_item_events(
                    reasoning_id, 0, summary_texts, thinking_texts, seq
                ):
                    yield e
                output_items.append(
                    _build_completed_reasoning(
                        reasoning_id, summary_texts, thinking_texts
                    )
                )
                yield emit_response_completed(
                    _build_final_response(resp_id, model, output_items),
                    seq,
                )
                break

            elif etype == "error":
                for e in close_reasoning_item_events(
                    reasoning_id, 0, summary_texts, thinking_texts, seq
                ):
                    yield e
                yield emit_response_failed(
                    _build_failed_response(resp_id, model, event["content"]),
                    seq,
                )
                break

        # ── TEXT state ───────────────────────────────────────────

        elif state == "TEXT":
            if etype == "text":
                content = event["content"]
                words = content.split(" ")
                for i, word in enumerate(words):
                    token = word + (" " if i < len(words) - 1 else "")
                    full_text += token
                    yield emit_output_text_delta(msg_id, 1, 0, token, seq)
                    await asyncio.sleep(STREAM_WORD_DELAY)

            elif etype == "reasoning":
                # Late reasoning (reflector revision) — emit as text
                content = f"\n\n*{event['content']}*\n\n"
                words = content.split(" ")
                for i, word in enumerate(words):
                    token = word + (" " if i < len(words) - 1 else "")
                    full_text += token
                    yield emit_output_text_delta(msg_id, 1, 0, token, seq)
                    await asyncio.sleep(STREAM_WORD_DELAY)

            elif etype == "tool_calls":
                # Close message, emit function calls, complete
                for e in close_message_item_events(msg_id, 1, full_text, seq):
                    yield e
                output_items.append(build_message_item(msg_id, full_text))
                fc_events, fc_items = _emit_function_calls(
                    event["tool_calls"], len(output_items), seq
                )
                for e in fc_events:
                    yield e
                output_items.extend(fc_items)
                yield emit_response_completed(
                    _build_final_response(resp_id, model, output_items),
                    seq,
                )
                break

            elif etype == "finish":
                for e in close_message_item_events(msg_id, 1, full_text, seq):
                    yield e
                output_items.append(build_message_item(msg_id, full_text))
                yield emit_response_completed(
                    _build_final_response(resp_id, model, output_items),
                    seq,
                )
                break

            elif etype == "error":
                for e in close_message_item_events(msg_id, 1, full_text, seq):
                    yield e
                yield emit_response_failed(
                    _build_failed_response(resp_id, model, event["content"]),
                    seq,
                )
                break


# ── Private helpers ──────────────────────────────────────────────


def _build_completed_reasoning(
    item_id: str, summary_texts: list[str], thinking_texts: list[str]
) -> dict[str, Any]:
    """Build a completed reasoning output item."""
    item = build_reasoning_item(item_id, status="completed")
    item["summary"] = [{"type": "summary_text", "text": t} for t in summary_texts]
    item["content"] = [{"type": "reasoning_text", "text": t} for t in thinking_texts]
    return item


def _emit_function_calls(
    tool_calls: list[dict[str, Any]],
    start_index: int,
    seq: SequenceCounter,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Emit SSE events for function calls.

    Returns (sse_events, completed_items) so items can be included in the
    final response object.
    """
    events: list[str] = []
    items: list[dict[str, Any]] = []
    for i, tc in enumerate(tool_calls):
        output_idx = start_index + i
        fc_id = f"fc_{uuid.uuid4().hex[:12]}"
        call_id = tc["id"]
        fn_name = tc["function"]["name"]
        fn_args = tc["function"]["arguments"]

        fc_item_open = build_function_call_item(
            fc_id, call_id, fn_name, "", status="in_progress"
        )
        events.append(emit_output_item_added(output_idx, fc_item_open, seq))
        events.append(emit_function_call_args_delta(fc_id, output_idx, fn_args, seq))
        events.append(
            emit_function_call_args_done(fc_id, output_idx, fn_name, fn_args, seq)
        )
        fc_item_done = build_function_call_item(
            fc_id, call_id, fn_name, fn_args, status="completed"
        )
        events.append(emit_output_item_done(output_idx, fc_item_done, seq))
        items.append(fc_item_done)
    return events, items


def _build_final_response(
    resp_id: str,
    model: str,
    output_items: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build the complete response object for the completed event."""
    resp = build_response_skeleton(resp_id, model, status="completed")
    resp["output"] = list(output_items)
    return resp


def _build_failed_response(
    resp_id: str, model: str, error_message: str
) -> dict[str, Any]:
    """Build a failed response object."""
    resp = build_response_skeleton(resp_id, model, status="failed")
    resp["error"] = {"code": "graph_error", "message": error_message}
    return resp
