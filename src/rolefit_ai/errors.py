"""User-facing errors. The CLI prints these as one clear message instead of a traceback."""


class RolefitError(Exception):
    """Base class for expected, user-actionable failures."""


class DocumentError(RolefitError):
    """An input file is missing, unreadable, unsupported or contains no text."""


class LLMError(RolefitError):
    """The LLM endpoint is unreachable, the model is missing, or the output is invalid."""
