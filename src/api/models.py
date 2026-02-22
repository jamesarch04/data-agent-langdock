"""Pydantic models matching OpenAI's ChatCompletion request/response schemas."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel


# ── Request models ────────────────────────────────────────────────


class FunctionCall(BaseModel):
    name: str
    arguments: str  # JSON string


class ToolCall(BaseModel):
    id: str
    type: str = "function"
    function: FunctionCall


class Message(BaseModel):
    role: str
    content: str | None = None
    name: str | None = None
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None


class ChatCompletionRequest(BaseModel):
    model: str = "bigquery-agent"
    messages: list[Message]
    stream: bool = False
    tools: list[dict[str, Any]] | None = None
    temperature: float | None = None
    max_tokens: int | None = None
