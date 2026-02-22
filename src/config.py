import os
from dotenv import load_dotenv

load_dotenv()

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY")
GOOGLE_CLOUD_PROJECT = os.environ.get("GOOGLE_CLOUD_PROJECT")
ANTHROPIC_MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-5-20250929")

API_HOST = os.environ.get("API_HOST", "0.0.0.0")
API_PORT = int(os.environ.get("API_PORT", "8100"))
API_KEY = os.environ.get("API_KEY", "")
SUMMARY_MODEL = os.environ.get("SUMMARY_MODEL", "claude-haiku-4-5-20251001")
PLANNER_MODEL = os.environ.get("PLANNER_MODEL", "claude-haiku-4-5-20251001")
REFLECTOR_MODEL = os.environ.get("REFLECTOR_MODEL", "claude-haiku-4-5-20251001")

AGENT_MODE = os.environ.get("AGENT_MODE", "graph")  # "simple" or "graph"
SIMPLE_MODEL = os.environ.get("SIMPLE_MODEL", "claude-opus-4-6")
EXTENDED_THINKING = os.environ.get("EXTENDED_THINKING", "false").lower() == "true"
LOG_REQUESTS = os.environ.get("LOG_REQUESTS", "false").lower() == "true"

if not ANTHROPIC_API_KEY:
    raise EnvironmentError("ANTHROPIC_API_KEY is required in .env")
if not GOOGLE_CLOUD_PROJECT:
    raise EnvironmentError("GOOGLE_CLOUD_PROJECT is required in .env")
