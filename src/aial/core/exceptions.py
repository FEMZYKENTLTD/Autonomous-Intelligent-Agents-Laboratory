"""Exception types raised by AIAL. All derive from :class:`AIALError`."""


class AIALError(Exception):
    """Base class for all AIAL errors."""


class ConfigurationError(AIALError, ValueError):
    """An environment, scenario or training configuration is invalid."""


class InvalidNodeError(AIALError, KeyError):
    """A search request referred to a location that does not exist."""

    def __str__(self) -> str:  # KeyError would otherwise repr() the message
        return str(self.args[0]) if self.args else "invalid node"
