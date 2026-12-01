"""Backward-compatible ASGI entrypoint for SleepAI (`uvicorn main:app`)."""

import logging

from sleep_ai.api import create_app

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

app = create_app()
