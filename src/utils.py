"""Shared utilities."""

from langchain_core.messages import AIMessage


def extract_ai_text(msg: AIMessage) -> str | None:
    """Extract readable text from an AIMessage, handling list-style content."""
    content = msg.content
    if not content:
        return None
    if isinstance(content, list):
        parts = [
            b["text"]
            for b in content
            if isinstance(b, dict) and b.get("type") == "text"
        ]
        return "\n\n".join(parts) if parts else None
    if isinstance(content, str):
        stripped = content.strip()
        if not stripped:
            return None
        if msg.tool_calls and (stripped.startswith("[") or stripped.startswith("{")):
            return None
        return content
    return None
