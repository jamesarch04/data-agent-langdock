"""FastAPI server exposing the BigQuery agent as an OpenAI Responses API endpoint."""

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

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    ToolMessage,
)

from src.agent.graph import graph
from src.api.chart_mapper import map_create_chart_to_display_chart
from src.api.models import ResponsesRequest
from src.api.session import SessionState, SessionStore
from src.api.sse import (
    AGENT_PREFIX,
    build_function_call_item,
    build_message_item,
    build_response_skeleton,
    responses_sse_generator,
)
from src.config import API_KEY, EXTENDED_THINKING, LOG_REQUESTS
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

app = FastAPI(title="BigQuery Agent API", version="0.2.0")
sessions = SessionStore()


# ── Health check ──────────────────────────────────────────────────


@app.get("/health")
async def health():
    return {"status": "ok"}


# ── Main endpoint ─────────────────────────────────────────────────


@app.post("/v1/responses")
async def responses(request: Request):
    # Optional API key validation
    if API_KEY:
        auth = request.headers.get("authorization", "")
        if not auth.startswith("Bearer ") or auth[7:] != API_KEY:
            raise HTTPException(status_code=401, detail="Invalid API key")

    body = await request.json()
    req = ResponsesRequest(**body)

    conversation_id = request.headers.get("x-conversation-id", "")

    # Log full request
    _req_logger.debug(
        json.dumps(
            {
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "method": request.method,
                "path": str(request.url),
                "headers": {
                    k: v
                    for k, v in request.headers.items()
                    if k != "authorization"
                },
                "body": body,
            },
            default=str,
        )
    )

    input_desc = (
        req.input[:60] if isinstance(req.input, str) else f"{len(req.input)} items"
    )
    logger.info(
        "Request: model=%s stream=%s input=%s conv=%s",
        req.model,
        req.stream,
        input_desc,
        conversation_id[:12] if conversation_id else "none",
    )

    # Check if this is a tool-result callback from Langdock
    if _is_tool_result_callback(req.input):
        return _handle_tool_result_callback(req, conversation_id)

    # Convert Responses API input to LangChain messages
    lc_messages = _convert_responses_input(req.input, req.instructions)

    if req.stream:
        return _stream_response(lc_messages, req.model, conversation_id)
    else:
        return await _non_stream_response(lc_messages, req.model, conversation_id)


# ── Tool-result callback detection ───────────────────────────────


def _is_tool_result_callback(input_data: str | list[dict]) -> bool:
    """Detect Langdock calling us back after executing a tool."""
    if isinstance(input_data, str):
        return False
    if not input_data:
        return False
    last = input_data[-1]
    return last.get("type") == "function_call_output"


def _handle_tool_result_callback(
    req: ResponsesRequest, conversation_id: str
) -> StreamingResponse | dict:
    """Respond to Langdock's tool-result callback with a brief wrap-up."""
    sessions.remove(conversation_id) if conversation_id else None

    # Find tool names from preceding function_call items
    tool_names: set[str] = set()
    if isinstance(req.input, list):
        # Collect call_ids from function_call_output items
        output_call_ids: set[str] = set()
        for item in reversed(req.input):
            if item.get("type") == "function_call_output":
                output_call_ids.add(item.get("call_id", ""))
            else:
                break

        # Match call_ids to function_call items to get names
        for item in req.input:
            if (
                item.get("type") == "function_call"
                and item.get("call_id", "") in output_call_ids
            ):
                tool_names.add(item.get("name", "tool"))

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


# ── Input conversion ─────────────────────────────────────────────


def _convert_responses_input(
    input_data: str | list[dict], instructions: str | None = None
) -> list:
    """Convert Responses API input items to LangChain message objects.

    Strips system/developer messages and instructions since we use our own
    internal prompts.
    """
    if isinstance(input_data, str):
        return [HumanMessage(content=input_data)]

    lc_messages: list = []

    for item in input_data:
        item_type = item.get("type")
        role = item.get("role", "")

        # function_call_output → ToolMessage
        if item_type == "function_call_output":
            lc_messages.append(
                ToolMessage(
                    content=item.get("output", ""),
                    tool_call_id=item.get("call_id", ""),
                )
            )
            continue

        # function_call → AIMessage with tool_calls
        if item_type == "function_call":
            lc_messages.append(
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": item.get("call_id", ""),
                            "name": item.get("name", ""),
                            "args": json.loads(item.get("arguments", "{}")),
                        }
                    ],
                )
            )
            continue

        # Skip system/developer messages
        if role in ("system", "developer"):
            continue

        # message type with role=user or role=assistant
        if role == "user":
            content = item.get("content", "")
            if isinstance(content, list):
                # Extract text from content parts
                text_parts = [
                    p.get("text", "")
                    for p in content
                    if isinstance(p, dict) and p.get("type") == "input_text"
                ]
                content = " ".join(text_parts)
            lc_messages.append(HumanMessage(content=content))

        elif role == "assistant":
            content = item.get("content", "")
            if isinstance(content, list):
                text_parts = [
                    p.get("text", "")
                    for p in content
                    if isinstance(p, dict)
                    and p.get("type") in ("output_text", "text")
                ]
                content = " ".join(text_parts)
            lc_messages.append(AIMessage(content=content))

    return lc_messages


# ── Streaming response ────────────────────────────────────────────


def _stream_response(
    lc_messages: list, model: str, conversation_id: str
) -> StreamingResponse:
    """Run the agent graph and stream results as SSE."""
    resp_id = f"resp_{uuid.uuid4().hex[:12]}"
    queue: asyncio.Queue = asyncio.Queue()

    async def generate():
        task = asyncio.create_task(
            _run_graph_streaming(lc_messages, queue, conversation_id)
        )
        async for sse_str in responses_sse_generator(queue, resp_id, model):
            yield sse_str
        await task

    return StreamingResponse(generate(), media_type="text/event-stream")


async def _run_graph_streaming(
    lc_messages: list,
    queue: asyncio.Queue,
    conversation_id: str,
) -> None:
    """Run the graph and push events to the SSE queue.

    Planner, tool results, and reflector output are pushed as reasoning events.
    The final agent answer is pushed as text. Charts/SQL are emitted as tool_calls.
    """
    chart_args: dict | None = None
    collected_queries: list[str] = []

    try:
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
            logger.info("Chart args captured: %s", {k: v if k != "data_json" else f"({len(v)} chars)" for k, v in chart_args.items()})
            display_args = map_create_chart_to_display_chart(**chart_args)
            if display_args:
                logger.info("display_chart arguments: %s", json.dumps(display_args)[:200])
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
            else:
                logger.warning("chart_mapper returned None — chart skipped")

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
            "content": f"{type(exc).__name__}: {exc}",
        })


# ── Node-level streaming helpers ──────────────────────────────────


async def _stream_planner(messages: list, queue: asyncio.Queue) -> None:
    """Push the analysis plan as a reasoning event."""
    for msg in messages:
        if isinstance(msg, HumanMessage):
            content = msg.content if isinstance(msg.content, str) else ""
            text = content.removeprefix("[Analysis Plan]\n")
            if text:
                await queue.put({"type": "reasoning", "content": f"Plan: {text}"})


async def _stream_agent(messages: list, queue: asyncio.Queue) -> dict:
    """Handle agent output.

    Thinking blocks → thinking events. Final answer → text event.
    Tool-call decisions are silent (collected for chart/SQL but not streamed).
    """
    result: dict[str, Any] = {}

    for msg in messages:
        if not isinstance(msg, AIMessage):
            continue

        # Stream thinking blocks as reasoning_text
        if EXTENDED_THINKING and isinstance(msg.content, list):
            for block in msg.content:
                if isinstance(block, dict) and block.get("type") == "thinking":
                    thinking_text = block.get("thinking", "")
                    if thinking_text:
                        await queue.put({
                            "type": "thinking",
                            "content": thinking_text,
                        })

        text = extract_ai_text(msg)

        if msg.tool_calls:
            # Combine agent reasoning + tool descriptions into one event
            parts: list[str] = []
            if text:
                parts.append(text)
            for tc in msg.tool_calls:
                name = tc["name"]
                args = tc.get("args", {})
                parts.append(_describe_tool_call(name, args))
                if name == "create_chart":
                    result["chart_args"] = args
                elif name == "run_sql_query":
                    sql = args.get("sql", "")
                    if sql:
                        result.setdefault("sql_queries", []).append(sql)
            if parts:
                await queue.put({
                    "type": "reasoning",
                    "content": "\n".join(parts),
                })
        else:
            if text:
                result["final_text"] = text
                await queue.put({"type": "text", "content": text})

    return result


async def _stream_tools(messages: list, queue: asyncio.Queue) -> None:
    """Stream the first line of each tool result as a brief reasoning summary."""
    lines: list[str] = []
    for msg in messages:
        if not isinstance(msg, ToolMessage):
            continue

        tool_name = getattr(msg, "name", "") or ""
        content = msg.content or ""

        if tool_name == "create_chart":
            continue

        first_line = content.split("\n", 1)[0].strip()
        if first_line:
            lines.append(first_line)

    if lines:
        await queue.put({
            "type": "reasoning",
            "content": "\n".join(lines),
        })


async def _stream_reflector(messages: list, queue: asyncio.Queue) -> None:
    """Push a reasoning event if the reflector triggers a revision."""
    for msg in messages:
        if isinstance(msg, HumanMessage):
            content = msg.content if isinstance(msg.content, str) else ""
            if "VERDICT: REVISE" in content:
                await queue.put({
                    "type": "reasoning",
                    "content": "Refining answer...",
                })


# ── Non-streaming response ────────────────────────────────────────


async def _non_stream_response(
    lc_messages: list, model: str, conversation_id: str
) -> dict:
    """Run the graph and return a complete Responses API response."""
    try:
        result = await graph.ainvoke(
            {"messages": lc_messages},
            config={"recursion_limit": 40},
        )
    except Exception as exc:
        logger.exception("Graph execution error")
        return _non_stream_error(model, f"{type(exc).__name__}: {exc}")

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

    # Build output items
    output: list[dict] = []
    resp_id = f"resp_{uuid.uuid4().hex[:12]}"

    if final_text:
        output.append(
            build_message_item(f"msg_{uuid.uuid4().hex[:12]}", final_text)
        )

    if chart_args:
        display_args = map_create_chart_to_display_chart(**chart_args)
        if display_args:
            call_id = f"call_{uuid.uuid4().hex[:12]}"
            output.append(
                build_function_call_item(
                    f"fc_{uuid.uuid4().hex[:12]}",
                    call_id,
                    "display_chart",
                    json.dumps(display_args),
                )
            )

    if collected_queries:
        python_code = _build_sql_file_code(collected_queries)
        call_id = f"call_{uuid.uuid4().hex[:12]}"
        output.append(
            build_function_call_item(
                f"fc_{uuid.uuid4().hex[:12]}",
                call_id,
                "python",
                json.dumps({"name": "Save SQL queries", "input": python_code}),
            )
        )

    has_tool_calls = any(item.get("type") == "function_call" for item in output)

    if has_tool_calls and conversation_id:
        sessions.set(
            conversation_id,
            SessionState(pending_chart=bool(chart_args)),
        )

    resp = build_response_skeleton(resp_id, model, status="completed")
    resp["output"] = output
    return resp


# ── Simple response helpers ───────────────────────────────────────


def _stream_simple_text(text: str, model: str) -> StreamingResponse:
    """Stream a simple text response (used for tool-result callbacks)."""
    resp_id = f"resp_{uuid.uuid4().hex[:12]}"
    queue: asyncio.Queue = asyncio.Queue()

    async def _push():
        if text:
            await queue.put({"type": "text", "content": text})
        await queue.put({"type": "finish", "reason": "stop"})

    async def generate():
        task = asyncio.create_task(_push())
        async for sse_str in responses_sse_generator(queue, resp_id, model):
            yield sse_str
        await task

    return StreamingResponse(generate(), media_type="text/event-stream")


def _non_stream_simple(text: str, model: str) -> dict:
    """Return a simple non-streaming Responses API response."""
    resp_id = f"resp_{uuid.uuid4().hex[:12]}"
    resp = build_response_skeleton(resp_id, model, status="completed")
    if text:
        resp["output"] = [
            build_message_item(f"msg_{uuid.uuid4().hex[:12]}", text)
        ]
    return resp


def _non_stream_error(model: str, error_message: str) -> dict:
    """Return a failed Responses API response."""
    resp_id = f"resp_{uuid.uuid4().hex[:12]}"
    resp = build_response_skeleton(resp_id, model, status="failed")
    resp["error"] = {"code": "graph_error", "message": error_message}
    return resp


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


# Human-readable tool names for reasoning events
_TOOL_DISPLAY_NAME = {
    "list_datasets": "Datasets",
    "list_tables": "Tables",
    "run_sql_query": "SQL Query",
    "create_chart": "Chart",
}


def _describe_tool_call(name: str, args: dict) -> str:
    """Build a human-readable description of a tool call from its name and args."""
    if name == "list_datasets":
        return "Listing available datasets"
    elif name == "list_tables":
        dataset = args.get("dataset_id", "")
        return f"Looking up tables in {dataset}" if dataset else "Looking up tables"
    elif name == "run_sql_query":
        return "Running SQL query"
    elif name == "create_chart":
        chart_type = args.get("chart_type", "")
        title = args.get("chart_title", "")
        return f"Creating {chart_type} chart: {title}" if title else f"Creating {chart_type} chart"
    else:
        display_name = _TOOL_DISPLAY_NAME.get(name, name)
        return f"Using tool: {display_name}"
