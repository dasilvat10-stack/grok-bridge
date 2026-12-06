"""Expected failures. These are printed, not traced, unless debugging."""


class GrokBridgeError(Exception):
    """Base class for errors the CLI knows how to report."""


class ConfigError(GrokBridgeError):
    """The config file is missing a usable value."""


class RequestError(GrokBridgeError):
    """The caller's prompt or JSON body cannot be routed."""


class BackendError(GrokBridgeError):
    """A model server failed. Retryable failures may fall back."""

    def __init__(
        self,
        message: str,
        *,
        retryable: bool,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.status_code = status_code
