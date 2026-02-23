"""Pydantic models for the OpenAI Responses API request schema."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel


class ResponsesRequest(BaseModel):
    model: str = "bigquery-agent"
    input: str | list[dict[str, Any]]
    stream: bool = False
    tools: list[dict[str, Any]] | None = None
    instructions: str | None = None
    temperature: float | None = None
    max_output_tokens: int | None = None
    previous_response_id: str | None = None
