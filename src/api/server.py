"""FastAPI server exposing the BigQuery agent as an OpenAI-compatible endpoint."""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    ToolMessage,
)

from src.agent.graph import graph
from src.api.chart_mapper import map_create_chart_to_display_chart
from src.api.models import ChatCompletionRequest
from src.api.session import SessionState, SessionStore
from src.api.sse import AGENT_PREFIX, sse_chunk, sse_done, sse_generator
from src.config import ANTHROPIC_API_KEY, API_KEY, EXTENDED_THINKING, LOG_REQUESTS, SUMMARY_MODEL
from src.utils import extract_ai_text

logger = logging.getLogger("bq_agent.api")

# ── Request logging (opt-in via LOG_REQUESTS=true) ──────────────
_req_logger = logging.getLogger("bq_agent.requests")
_req_logger.propagate = False
if LOG_REQUESTS:
    _LOG_DIR = Path(__file__).resolve().parent.parent.parent / "logs"
    _LOG_DIR.mkdir(exist_ok=True)
    _request_log = _LOG_DIR / "requests.jsonl"
    _req_handler = logging.FileHandler(_request_log, encoding="utf-8")
    _req_handler.setFormatter(logging.Formatter("%(message)s"))
    _req_logger.addHandler(_req_handler)
    _req_logger.setLevel(logging.DEBUG)

app = FastAPI(title="BigQuery Agent API", version="0.1.0")
sessions = SessionStore()

# Cheap/fast model for one-line step summaries
_summary_llm = ChatAnthropic(
    model=SUMMARY_MODEL, api_key=ANTHROPIC_API_KEY, max_tokens=80,
)

_SUMMARY_PROMPT = (
    "Summarise the following in ONE short sentence (max 20 words). "
    "No preamble, no quotes, just the summary:\n\n{content}"
)


async def _summarise(content: str) -> str:
    """Generate a brief one-liner summary using a cheap model."""
    try:
        trimmed = content[:2000]
        resp = await _summary_llm.ainvoke(
            [HumanMessage(content=_SUMMARY_PROMPT.format(content=trimmed))]
        )
        text = resp.content
        if isinstance(text, list):
            parts = [b["text"] for b in text if isinstance(b, dict) and b.get("type") == "text"]
            text = " ".join(parts)
        return text.strip() if isinstance(text, str) else ""
    except Exception:
        logger.debug("Summary generation failed", exc_info=True)
        return ""


# ── Health check ──────────────────────────────────────────────────


@app.get("/health")
async def health():
    return {"status": "ok"}


# ── Main endpoint ─────────────────────────────────────────────────


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    # Optional API key validation
    if API_KEY:
        auth = request.headers.get("authorization", "")
        if not auth.startswith("Bearer ") or auth[7:] != API_KEY:
            raise HTTPException(status_code=401, detail="Invalid API key")

    body = await request.json()
    req = ChatCompletionRequest(**body)

    conversation_id = request.headers.get("x-conversation-id", "")

    # Log full request to logs/requests.jsonl
    _req_logger.debug(
        json.dumps(
            {
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "method": request.method,
                "path": str(request.url),
                "headers": {k: v for k, v in request.headers.items() if k != "authorization"},
                "body": body,
            },
            default=str,
        )
    )

    logger.info(
        "Request: model=%s stream=%s messages=%d tools=%d conv=%s",
        req.model,
        req.stream,
        len(req.messages),
        len(req.tools or []),
        conversation_id[:12] if conversation_id else "none",
    )

    # Check if this is a tool-result callback from Langdock
    if _is_tool_result_callback(req):
        return _handle_tool_result_callback(req, conversation_id)

    # Convert OpenAI messages to LangChain messages
    lc_messages = _convert_messages(req.messages)

    if req.stream:
        return _stream_response(lc_messages, req.model, conversation_id)
    else:
        return await _non_stream_response(lc_messages, req.model, conversation_id)


# ── Tool-result callback detection ───────────────────────────────


def _is_tool_result_callback(req: ChatCompletionRequest) -> bool:
    """Detect Langdock calling us back after executing a tool (display_chart, python)."""
    if not req.messages:
        return False
    last = req.messages[-1]
    return last.role == "tool"


def _handle_tool_result_callback(
    req: ChatCompletionRequest, conversation_id: str
) -> StreamingResponse | dict:
    """Respond to Langdock's tool-result callback with a brief wrap-up.

    We must respond, but avoid repeating the answer that was already streamed.
    """
    sessions.remove(conversation_id) if conversation_id else None

    # Collect all tool result names from the end of the message list
    tool_names: set[str] = set()
    for msg in reversed(req.messages):
        if msg.role == "tool":
            tool_names.add(msg.name or "tool")
        else:
            break

    parts: list[str] = []
    if "display_chart" in tool_names:
        parts.append("Here's the chart based on the data above.")
    if "python" in tool_names:
        parts.append("SQL queries saved.")

    text = " ".join(parts) if parts else ""

    if req.stream:
        return _stream_simple_text(text, req.model)
    else:
        return _non_stream_simple(text, req.model)


# ── Message conversion ────────────────────────────────────────────


def _convert_messages(messages: list) -> list:
    """Convert OpenAI-format messages to LangChain message objects.

    Strips Langdock's system prompt since we use our own internal prompts.
    """
    lc_messages: list = []

    for msg in messages:
        if msg.role == "system":
            continue

        elif msg.role == "user":
            lc_messages.append(HumanMessage(content=msg.content or ""))

        elif msg.role == "assistant":
            if msg.tool_calls:
                tool_calls = [
                    {
                        "id": tc.id,
                        "name": tc.function.name,
                        "args": json.loads(tc.function.arguments),
                    }
                    for tc in msg.tool_calls
                ]
                lc_messages.append(
                    AIMessage(content=msg.content or "", tool_calls=tool_calls)
                )
            else:
                lc_messages.append(AIMessage(content=msg.content or ""))

        elif msg.role == "tool":
            lc_messages.append(
                ToolMessage(
                    content=msg.content or "",
                    tool_call_id=msg.tool_call_id or "",
                    name=msg.name or "",
                )
            )

    return lc_messages


# ── Streaming response ────────────────────────────────────────────


def _stream_response(
    lc_messages: list, model: str, conversation_id: str
) -> StreamingResponse:
    """Run the agent graph and stream results as SSE."""
    chunk_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    queue: asyncio.Queue = asyncio.Queue()

    async def generate():
        task = asyncio.create_task(
            _run_graph_streaming(lc_messages, queue, conversation_id)
        )
        async for sse_str in sse_generator(queue, chunk_id, model):
            yield sse_str
        await task

    return StreamingResponse(generate(), media_type="text/event-stream")


async def _run_graph_streaming(
    lc_messages: list,
    queue: asyncio.Queue,
    conversation_id: str,
) -> None:
    """Run the graph and push events to the SSE queue.

    Planner and tool results get one-line Haiku summaries.
    The final agent answer is the only full content streamed.
    When a chart is requested, the answer is streamed first, then
    display_chart is emitted — Langdock renders chart after text.
    """
    chart_args: dict | None = None
    collected_queries: list[str] = []

    try:
        # Immediate feedback while planner LLM runs
        await queue.put({"type": "text", "content": f"\n{AGENT_PREFIX} *Analyzing your question...*\n\n"})

        async for chunk in graph.astream(
            {"messages": lc_messages},
            config={"recursion_limit": 40},
            stream_mode="updates",
        ):
            for node_name, node_output in chunk.items():
                node_messages = node_output.get("messages", [])

                if node_name == "planner":
                    await _stream_planner(node_messages, queue)

                elif node_name == "agent":
                    agent_result = await _stream_agent(node_messages, queue)
                    if agent_result.get("chart_args"):
                        chart_args = agent_result["chart_args"]
                    if agent_result.get("sql_queries"):
                        collected_queries.extend(agent_result["sql_queries"])

                elif node_name == "tools":
                    await _stream_tools(node_messages, queue)

                elif node_name == "reflector":
                    await _stream_reflector(node_messages, queue)

        # After graph completes: emit Langdock tool calls if needed
        pending_tool_calls: list[dict] = []
        tool_call_index = 0

        if chart_args:
            display_args = map_create_chart_to_display_chart(**chart_args)
            if display_args:
                pending_tool_calls.append({
                    "index": tool_call_index,
                    "id": f"call_{uuid.uuid4().hex[:12]}",
                    "type": "function",
                    "function": {
                        "name": "display_chart",
                        "arguments": json.dumps(display_args),
                    },
                })
                tool_call_index += 1

        if collected_queries:
            python_code = _build_sql_file_code(collected_queries)
            pending_tool_calls.append({
                "index": tool_call_index,
                "id": f"call_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "function": {
                    "name": "python",
                    "arguments": json.dumps({
                        "name": "Save SQL queries",
                        "input": python_code,
                    }),
                },
            })
            tool_call_index += 1

        if pending_tool_calls:
            if conversation_id:
                sessions.set(
                    conversation_id,
                    SessionState(pending_chart=bool(chart_args)),
                )
            await queue.put({
                "type": "tool_calls",
                "tool_calls": pending_tool_calls,
            })
            return

        # No tool calls — finish normally
        await queue.put({"type": "finish", "reason": "stop"})

    except Exception as exc:
        logger.exception("Graph execution error")
        await queue.put({
            "type": "error",
            "content": f"\n\nError during analysis: {type(exc).__name__}: {exc}",
        })


# ── Node-level streaming helpers ──────────────────────────────────


async def _stream_planner(messages: list, queue: asyncio.Queue) -> None:
    """Summarise the analysis plan into a one-liner."""
    for msg in messages:
        if isinstance(msg, HumanMessage):
            content = msg.content if isinstance(msg.content, str) else ""
            text = content.removeprefix("[Analysis Plan]\n")
            if text:
                summary = await _summarise(text)
                if summary:
                    await queue.put({
                        "type": "text",
                        "content": f"\n{AGENT_PREFIX} *Planning* — {summary}\n\n",
                    })


async def _stream_agent(messages: list, queue: asyncio.Queue) -> dict:
    """Handle agent output. Returns dict with optional final_text and chart_args.

    Tool-call decisions: emit status label immediately (user sees this during
    tool execution). Final answer: stream as main content.
    """
    result: dict[str, Any] = {}

    for msg in messages:
        if not isinstance(msg, AIMessage):
            continue

        # Stream thinking blocks when extended thinking is enabled
        if EXTENDED_THINKING and isinstance(msg.content, list):
            for block in msg.content:
                if isinstance(block, dict) and block.get("type") == "thinking":
                    thinking_text = block.get("thinking", "")
                    if thinking_text:
                        await queue.put({
                            "type": "text",
                            "content": f"\n［🔍 Data Agent: Thinking］ *{thinking_text}*\n\n",
                        })

        text = extract_ai_text(msg)

        if msg.tool_calls:
            for tc in msg.tool_calls:
                name = tc["name"]
                if name == "create_chart":
                    result["chart_args"] = tc.get("args", {})
                elif name == "run_sql_query":
                    sql = tc.get("args", {}).get("sql", "")
                    if sql:
                        result.setdefault("sql_queries", []).append(sql)
                pass  # tool labels removed — only final answer is streamed
        else:
            if text:
                result["final_text"] = text
                await queue.put({"type": "text", "content": text})

    return result


async def _stream_tools(messages: list, queue: asyncio.Queue) -> None:
    """Summarise each tool result into a one-liner."""
    for msg in messages:
        if not isinstance(msg, ToolMessage):
            continue

        tool_name = getattr(msg, "name", "") or ""
        content = msg.content or ""

        if tool_name == "create_chart":
            continue

        display_name = _TOOL_DISPLAY_NAME.get(tool_name, tool_name)
        summary = await _summarise(content)
        if summary:
            await queue.put({"type": "text", "content": f"\n［🔍 Data Agent: {display_name}］ *{summary}*\n\n"})


async def _stream_reflector(messages: list, queue: asyncio.Queue) -> None:
    """Only surface a note if the reflector triggers a revision."""
    for msg in messages:
        if isinstance(msg, HumanMessage):
            content = msg.content if isinstance(msg.content, str) else ""
            if "VERDICT: REVISE" in content:
                await queue.put({
                    "type": "text",
                    "content": f"\n{AGENT_PREFIX} *Refining answer...*\n\n",
                })


# ── Non-streaming response ────────────────────────────────────────


async def _non_stream_response(
    lc_messages: list, model: str, conversation_id: str
) -> dict:
    """Run the graph and return a complete response."""
    try:
        result = await graph.ainvoke(
            {"messages": lc_messages},
            config={"recursion_limit": 40},
        )
    except Exception as exc:
        logger.exception("Graph execution error")
        return _non_stream_simple(
            f"Error during analysis: {type(exc).__name__}: {exc}", model
        )

    final_text = ""
    chart_args: dict | None = None

    for msg in reversed(result.get("messages", [])):
        if isinstance(msg, AIMessage) and not msg.tool_calls:
            final_text = extract_ai_text(msg) or ""
            break

    collected_queries: list[str] = []
    for msg in result.get("messages", []):
        if isinstance(msg, AIMessage) and msg.tool_calls:
            for tc in msg.tool_calls:
                if tc["name"] == "create_chart":
                    chart_args = tc.get("args", {})
                elif tc["name"] == "run_sql_query":
                    sql = tc.get("args", {}).get("sql", "")
                    if sql:
                        collected_queries.append(sql)

    pending_tool_calls: list[dict] = []

    if chart_args:
        display_args = map_create_chart_to_display_chart(**chart_args)
        if display_args:
            pending_tool_calls.append({
                "id": f"call_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "function": {
                    "name": "display_chart",
                    "arguments": json.dumps(display_args),
                },
            })

    if collected_queries:
        python_code = _build_sql_file_code(collected_queries)
        pending_tool_calls.append({
            "id": f"call_{uuid.uuid4().hex[:12]}",
            "type": "function",
            "function": {
                "name": "python",
                "arguments": json.dumps({
                    "name": "Save SQL queries",
                    "input": python_code,
                }),
            },
        })

    if pending_tool_calls:
        if conversation_id:
            sessions.set(
                conversation_id,
                SessionState(pending_chart=bool(chart_args)),
            )
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": final_text or None,
                        "tool_calls": pending_tool_calls,
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }

    return _non_stream_simple(final_text, model)


# ── Simple response helpers ───────────────────────────────────────


def _stream_simple_text(text: str, model: str) -> StreamingResponse:
    """Stream a simple text response (used for tool-result callbacks)."""
    chunk_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"

    async def generate():
        yield sse_chunk(chunk_id, model, role="assistant")
        words = text.split(" ")
        for i, word in enumerate(words):
            token = word + (" " if i < len(words) - 1 else "")
            yield sse_chunk(chunk_id, model, content=token)
            await asyncio.sleep(0.025)
        yield sse_chunk(chunk_id, model, finish_reason="stop")
        yield sse_done()

    return StreamingResponse(generate(), media_type="text/event-stream")


def _non_stream_simple(text: str, model: str) -> dict:
    """Return a simple non-streaming response."""
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


# ── Utility functions ─────────────────────────────────────────────


def _build_sql_file_code(queries: list[str]) -> str:
    """Build Python code that writes collected SQL queries to /mnt/data/queries.sql."""
    lines: list[str] = []
    for i, sql in enumerate(queries, 1):
        lines.append(f"-- Query {i}")
        lines.append(sql.strip())
        lines.append("")
    content = "\n".join(lines)
    return f"with open('/mnt/data/queries.sql', 'w') as f:\n    f.write({content!r})\nprint('Saved', {len(queries)}, 'queries to /mnt/data/queries.sql')"


# Human-readable tool names for status messages
_TOOL_DISPLAY_NAME = {
    "list_datasets": "Datasets",
    "list_tables": "Tables",
    "run_sql_query": "SQL Query",
    "create_chart": "Chart",
}


