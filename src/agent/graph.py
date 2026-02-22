from datetime import datetime, timezone
from typing import Dict, List, Literal, cast

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import StateGraph
from langgraph.prebuilt import ToolNode

from src.agent.state import AgentState, InputState
from src.agent.tools import TOOLS
from src.utils import extract_ai_text
from src.config import (
    AGENT_MODE,
    ANTHROPIC_API_KEY,
    ANTHROPIC_MODEL,
    EXTENDED_THINKING,
    PLANNER_MODEL,
    REFLECTOR_MODEL,
    SIMPLE_MODEL,
)

MAX_REFLECTIONS = 1

SYSTEM_PROMPT = """You are a helpful data analyst assistant with access to Google BigQuery.
You help users explore and analyze their BigQuery data.

Your capabilities:
- List available datasets and tables
- Run SQL queries against BigQuery
- Summarize and explain query results
- Create charts and visualizations from data

When answering questions:
1. First understand what the user is asking about.
2. Follow the analysis plan if one has been provided earlier in the conversation.
3. If you need to explore the data, start by listing datasets, then tables.
4. Write clear, efficient SQL queries with LIMIT clauses.
5. Explain results in plain language.
6. Offer to create visualizations when data is suitable for charting.

If you receive feedback from a quality review, address the specific points raised and improve your answer.

You are connected to Google BigQuery public datasets (project: bigquery-public-data).
Always use fully qualified table names: `bigquery-public-data.dataset.table`.
Current time: {system_time}
"""

PLANNER_SYSTEM_PROMPT = """You are a data analysis planning assistant. Your job is to outline \
a clear, step-by-step analysis plan BEFORE any tools or queries are executed.

You have access to Google BigQuery through the following capabilities (but you do NOT execute them yourself):
- Listing available datasets and tables
- Running SQL queries against BigQuery
- Creating charts and visualizations (bar, line, scatter, pie)

Given the user's question, produce a concise analysis plan that covers:
1. What data needs to be explored or discovered (datasets, tables, schemas)
2. What SQL queries will likely be needed (describe them, don't write exact SQL yet)
3. What form the final answer should take (summary, table, chart, etc.)
4. Any potential issues or edge cases to watch for

Keep the plan brief (4-8 bullet points). Do NOT execute anything -- just plan.
Current time: {system_time}
"""

REFLECTOR_SYSTEM_PROMPT = """You are a quality evaluator for data analysis responses. Your job is to \
review the assistant's final answer and decide whether it adequately addresses the user's question.

Evaluate the response on these criteria:
1. **Completeness** - Does it fully answer what the user asked?
2. **Accuracy** - Are the SQL results interpreted correctly?
3. **Clarity** - Is the explanation clear and easy to understand?
4. **Actionability** - If relevant, does it suggest visualizations or next steps?

You MUST end your response with exactly one of these two verdicts on its own line:
VERDICT: APPROVE
VERDICT: REVISE

Use APPROVE if the answer is satisfactory (it does not need to be perfect, just adequate).
Use REVISE if there are significant gaps, misinterpretations, or missing information that \
would meaningfully improve the response.

When you choose REVISE, briefly explain what is missing or could be improved so the agent \
can address it in the next attempt. Be specific and actionable in your feedback.

Current time: {system_time}
"""


# ---------------------------------------------------------------------------
# Agent nodes
# ---------------------------------------------------------------------------

def _make_agent_node(model_id: str, max_tokens: int, thinking: dict | None = None):
    """Factory for agent nodes — same logic, different model/token config."""
    def node(state: AgentState) -> Dict[str, List[AIMessage]]:
        model = ChatAnthropic(
            model=model_id, api_key=ANTHROPIC_API_KEY,
            max_tokens=max_tokens, thinking=thinking,
        ).bind_tools(TOOLS)

        system_message = SystemMessage(
            content=SYSTEM_PROMPT.format(system_time=datetime.now(tz=timezone.utc).isoformat())
        )
        response = cast(AIMessage, model.invoke([system_message, *state.messages]))

        if state.is_last_step and response.tool_calls:
            return {"messages": [AIMessage(
                id=response.id,
                content="Unable to complete analysis within the allowed steps. Try a simpler question.",
            )]}
        return {"messages": [response]}
    return node


_thinking_config = {"type": "adaptive"} if EXTENDED_THINKING else None

agent_node = _make_agent_node(ANTHROPIC_MODEL, 16000 if EXTENDED_THINKING else 4096, thinking=_thinking_config)
simple_agent_node = _make_agent_node(SIMPLE_MODEL, 16000 if EXTENDED_THINKING else 8192, thinking=_thinking_config)


# ---------------------------------------------------------------------------
# Graph-mode only nodes
# ---------------------------------------------------------------------------

def planner_node(state: AgentState) -> Dict:
    model = ChatAnthropic(
        model=PLANNER_MODEL, api_key=ANTHROPIC_API_KEY, max_tokens=2048,
    )
    system_message = SystemMessage(
        content=PLANNER_SYSTEM_PROMPT.format(
            system_time=datetime.now(tz=timezone.utc).isoformat()
        )
    )
    response = cast(AIMessage, model.invoke([system_message, *state.messages]))
    content = extract_ai_text(response) or ""
    plan_message = HumanMessage(content=f"[Analysis Plan]\n{content}")
    return {"messages": [plan_message], "planning_done": True}


def reflector_node(state: AgentState) -> Dict:
    model = ChatAnthropic(
        model=REFLECTOR_MODEL, api_key=ANTHROPIC_API_KEY, max_tokens=1024,
    )
    system_message = SystemMessage(
        content=REFLECTOR_SYSTEM_PROMPT.format(
            system_time=datetime.now(tz=timezone.utc).isoformat()
        )
    )
    eval_prompt = HumanMessage(
        content="Please evaluate the above response for quality and completeness."
    )
    response = cast(
        AIMessage,
        model.invoke([system_message, *state.messages, eval_prompt]),
    )
    content = extract_ai_text(response) or ""
    review_message = HumanMessage(content=f"[Quality Review]\n{content}")
    return {"messages": [review_message], "reflection_count": state.reflection_count + 1}


# ---------------------------------------------------------------------------
# Routing helpers
# ---------------------------------------------------------------------------

def route_model_output(state: AgentState) -> Literal["reflector", "tools"]:
    last_message = state.messages[-1]
    if not isinstance(last_message, AIMessage):
        raise ValueError(f"Expected AIMessage, got {type(last_message).__name__}")
    return "tools" if last_message.tool_calls else "reflector"


def route_reflector_output(state: AgentState) -> Literal["__end__", "agent"]:
    if state.reflection_count >= MAX_REFLECTIONS + 1:
        return "__end__"

    last_message = state.messages[-1]
    content = last_message.content
    if isinstance(content, list):
        text_parts = [
            block["text"] for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        content = "\n".join(text_parts)

    if "VERDICT: APPROVE" in content:
        return "__end__"
    elif "VERDICT: REVISE" in content:
        return "agent"
    return "__end__"


def route_simple_output(state: AgentState) -> Literal["__end__", "tools"]:
    last_message = state.messages[-1]
    if not isinstance(last_message, AIMessage):
        raise ValueError(f"Expected AIMessage, got {type(last_message).__name__}")
    return "tools" if last_message.tool_calls else "__end__"


# ---------------------------------------------------------------------------
# Graph builders
# ---------------------------------------------------------------------------

def _build_simple_graph():
    """ReAct loop: agent ↔ tools. No planner, no reflector."""
    builder = StateGraph(AgentState, input_schema=InputState)
    builder.add_node("agent", simple_agent_node)
    builder.add_node("tools", ToolNode(TOOLS))
    builder.add_edge("__start__", "agent")
    builder.add_conditional_edges("agent", route_simple_output)
    builder.add_edge("tools", "agent")
    return builder.compile()


def _build_graph():
    """Full pipeline: planner → agent ↔ tools → reflector."""
    builder = StateGraph(AgentState, input_schema=InputState)
    builder.add_node("planner", planner_node)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", ToolNode(TOOLS))
    builder.add_node("reflector", reflector_node)
    builder.add_edge("__start__", "planner")
    builder.add_edge("planner", "agent")
    builder.add_conditional_edges("agent", route_model_output)
    builder.add_edge("tools", "agent")
    builder.add_conditional_edges("reflector", route_reflector_output)
    return builder.compile()


# ---------------------------------------------------------------------------
# Module-level export — consumers just `from src.agent.graph import graph`
# ---------------------------------------------------------------------------

graph = _build_simple_graph() if AGENT_MODE == "simple" else _build_graph()
