# BigQuery Data Agent

A natural language interface for exploring and analyzing Google BigQuery public datasets. Built with LangGraph, Claude, and FastAPI.

Ask questions in plain English — the agent plans an approach, writes SQL, runs queries, and explains the results.

## Architecture

```
User question
     │
     ▼
  Planner ─── outlines analysis steps
     │
     ▼
   Agent ◄──┐ reasons about the question, calls tools
     │      │
     ▼      │
   Tools ───┘ BigQuery queries, schema lookups, charting
     │
     ▼
 Reflector ─── evaluates answer quality
     │
     ├─ APPROVE → done
     └─ REVISE  → back to Agent (max 1 retry)
```

**Planner** creates a brief analysis plan before any tools run. **Agent** executes the plan using BigQuery tools in a ReAct loop. **Reflector** reviews the final answer and can send it back for revision.

## Tools

| Tool | Description |
|------|-------------|
| `list_datasets` | Lists available datasets in `bigquery-public-data` |
| `list_tables` | Lists tables with row counts and column schemas |
| `run_sql_query` | Executes read-only SQL (DML blocked) |
| `create_chart` | Generates Plotly charts (bar, line, scatter, pie) |

## Setup

### Prerequisites

- Python 3.10+
- A Google Cloud project with BigQuery API enabled
- [Application Default Credentials](https://cloud.google.com/docs/authentication/provide-credentials-adc) configured (`gcloud auth application-default login`)
- An Anthropic API key

### Install

```bash
pip install -e .
```

### Configure

Copy the example env file and fill in your values:

```bash
cp .env.example .env
```

```env
ANTHROPIC_API_KEY=sk-ant-...
GOOGLE_CLOUD_PROJECT=your-gcp-project-id
ANTHROPIC_MODEL=claude-sonnet-4-6       # optional, defaults to claude-sonnet-4-5-20250929
```

Your GCP project is used for billing — queries run against `bigquery-public-data` but costs are billed to your project.

## Usage

### API Server

```bash
python api_main.py              # local only
python api_main.py --ngrok      # with ngrok tunnel for Langdock
```

The API exposes an OpenAI Responses API endpoint (`/v1/responses`) with SSE streaming. Register in Langdock with SDK: OpenAI, API Type: Responses API, Base URL: `<your-url>/v1`, Model ID: `bigquery-agent`.

Set `API_KEY` in `.env` to require Bearer token authentication.

## Project Structure

```
├── api_main.py            # Uvicorn entry point (local or ngrok)
├── pyproject.toml         # Dependencies and project metadata
├── .env.example           # Environment variable template
└── src/
    ├── config.py          # Loads and validates env vars
    ├── agent/
    │   ├── graph.py       # LangGraph StateGraph (planner, agent, reflector)
    │   ├── state.py       # AgentState dataclass
    │   └── tools.py       # BigQuery tool definitions
    └── api/
        ├── server.py      # FastAPI endpoint (OpenAI Responses API)
        ├── models.py      # Pydantic request/response schemas
        ├── sse.py         # Responses API SSE event builders + streaming
        ├── session.py     # Session state for tool callbacks
        └── chart_mapper.py # Converts charts to Langdock format
```

## Dependencies

- **langgraph** — graph-based agent orchestration
- **langchain-anthropic** — Claude LLM with tool binding
- **google-cloud-bigquery** — BigQuery client
- **fastapi** / **uvicorn** — API server
- **plotly** / **pandas** — charting and data manipulation
