class RolefitError(Exception):
    pass


class DocumentError(RolefitError):
    pass


class LLMError(RolefitError):
    pass


class QueueFullError(RolefitError):
    pass
