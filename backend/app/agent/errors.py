from langchain_core.exceptions import (
    ContextOverflowError,
    ModelAuthenticationError,
    ModelConnectionError,
    ModelNotFoundError,
    ModelPermissionDeniedError,
    ModelRateLimitError,
    ModelTimeoutError,
)


class AgentError(Exception):
    """An agent failure with a message that is safe to show to the user."""


def to_agent_error(error: Exception) -> AgentError:
    """Turn a model error into an AgentError with a clear message."""
    match error:
        case ModelRateLimitError():
            message = "The model is busy right now. Please try again in a minute."
        case ModelTimeoutError() | TimeoutError():
            message = "The model took too long to reply. Please try again."
        case ModelAuthenticationError() | ModelPermissionDeniedError():
            message = "The model rejected the API key. Check MODEL_API_KEY."
        case ModelNotFoundError():
            message = "The model was not found. Check MODEL_NAME."
        case ModelConnectionError():
            message = "Could not reach the model server. Check MODEL_BASE_API."
        case ContextOverflowError():
            message = "The conversation is too long for the model."
        case _:
            message = "The model request failed. Please try again."
    return AgentError(message)
