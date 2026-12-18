from typing import Any

from rolefit_ai.api import app as _app_module
from rolefit_ai.api.app import create_app, serve

__all__ = ["app", "create_app", "serve"]


def __getattr__(name: str) -> Any:
    if name == "app":
        return _app_module.app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
