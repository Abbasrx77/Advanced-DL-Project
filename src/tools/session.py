"""Per-request context for LangChain tools (PIL images, last generation)."""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, field

from PIL import Image

from src.interfaces import GenerationResult

_current_session: ContextVar[ToolSession | None] = ContextVar("tool_session", default=None)


@dataclass
class ToolSession:
    """Mutable state shared by tools invoked in one orchestration run."""

    image: Image.Image | None = None
    generated_images: list[Image.Image] = field(default_factory=list)
    last_generation: GenerationResult | None = None


def get_tool_session() -> ToolSession:
    session = _current_session.get()
    if session is None:
        session = ToolSession()
        _current_session.set(session)
    return session


def reset_tool_session() -> ToolSession:
    session = ToolSession()
    _current_session.set(session)
    return session


def tool_session_scope(session: ToolSession | None = None):
    """Context manager resetting the session for one orchestrator call."""

    class _Scope:
        def __enter__(self) -> ToolSession:
            self._token = _current_session.set(session or ToolSession())
            return _current_session.get()  # type: ignore[return-value]

        def __exit__(self, *args: object) -> None:
            _current_session.reset(self._token)

    return _Scope()
