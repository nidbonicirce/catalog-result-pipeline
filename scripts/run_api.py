from __future__ import annotations

import logging
import sys
from pathlib import Path

import uvicorn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.api.app import app
from src.config.settings import get_settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("retrieval_api.runner")


def main() -> int:
    settings = get_settings()
    validation = settings.assert_runtime_ready()
    logger.info(
        "starting retrieval-api host=%s port=%s cors_origins=%s artifacts_found=%s/%s",
        settings.api_host,
        settings.api_port,
        len(settings.cors_allow_origins),
        validation.artifacts_found,
        validation.artifacts_total,
    )
    uvicorn.run(app, host=settings.api_host, port=settings.api_port, reload=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
