"""Convert create_chart tool call args to Langdock's display_chart format."""

from __future__ import annotations

import json
import logging

logger = logging.getLogger("bq_agent.api")

# Mapping from our chart types to Langdock display_chart types
_TYPE_MAP = {
    "bar": "bar",
    "line": "line",
    "pie": "pie",
    "scatter": "line",  # fallback: scatter → line
}


def map_create_chart_to_display_chart(
    chart_type: str,
    chart_title: str,
    x_column: str,
    y_column: str,
    data_json: str,
) -> dict | None:
    """Convert create_chart args to display_chart args for Langdock.

    Returns a dict suitable for use as display_chart function arguments,
    or None if conversion fails.

    Langdock display_chart schema:
        title: string
        type: "bar" | "line" | "pie"
        data: array of objects, each with "x" required + additional numeric keys
    """
    display_type = _TYPE_MAP.get(chart_type.lower())
    if display_type is None:
        logger.warning("Unsupported chart type for display_chart: %s", chart_type)
        return None

    try:
        rows = json.loads(data_json)
    except (json.JSONDecodeError, TypeError) as exc:
        logger.warning("Failed to parse data_json for chart mapping: %s", exc)
        return None

    if not isinstance(rows, list) or not rows:
        return None

    # Remap columns: x_column → "x" (string), y_column → "y"
    display_data = []
    for row in rows:
        entry = {"x": str(row.get(x_column, ""))}
        y_val = row.get(y_column)
        if y_val is not None:
            entry["y"] = y_val
        display_data.append(entry)

    logger.info(
        "display_chart args: title=%s type=%s data_points=%d",
        chart_title, display_type, len(display_data),
    )

    return {
        "title": chart_title,
        "type": display_type,
        "data": display_data,
    }
