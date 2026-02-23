"""Uvicorn entry point for the BigQuery Agent API.

Run:
    python api_main.py              # local only
    python api_main.py --ngrok      # with ngrok tunnel for Langdock

Environment:
    API_HOST  (default: 0.0.0.0)
    API_PORT  (default: 8100)
    API_KEY   (optional, for Bearer auth)
"""

import argparse
import logging

import uvicorn

from src.config import API_HOST, API_PORT

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("bq_agent.api")


def main():
    parser = argparse.ArgumentParser(description="BigQuery Agent API")
    parser.add_argument("--ngrok", action="store_true", help="Start ngrok tunnel")
    args = parser.parse_args()

    if args.ngrok:
        try:
            from pyngrok import ngrok

            public_url = ngrok.connect(API_PORT, "http").public_url
            print("\n" + "=" * 60)
            print("BigQuery Agent API (with ngrok)")
            print("=" * 60)
            print(f"\nPublic URL: {public_url}")
            print(f"\nRegister in Langdock:")
            print(f"  - SDK: OpenAI")
            print(f"  - Base URL: {public_url}/v1")
            print(f"  - API Type: Responses API")
            print(f"  - Model ID: bigquery-agent")
            print(f"  - Context Size: 128000")
            print("=" * 60 + "\n")
        except ImportError:
            logger.error("pyngrok not installed. Run: pip install pyngrok")
            return
    else:
        print(f"\nStarting BigQuery Agent API on {API_HOST}:{API_PORT}")
        print(f"  Endpoint: http://{API_HOST}:{API_PORT}/v1/responses")
        print(f"  Health:   http://{API_HOST}:{API_PORT}/health\n")

    uvicorn.run(
        "src.api.server:app",
        host=API_HOST,
        port=API_PORT,
        log_level="info",
    )


if __name__ == "__main__":
    main()
