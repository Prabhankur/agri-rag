from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.services.container import Container, build_container


def make_container() -> Container:
    settings = get_settings()
    configure_logging(settings.app.log_level, settings.app.log_json)
    return build_container(settings)
