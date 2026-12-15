"""Errors translated by input adapters."""


class ChatError(Exception):
    code = "chat_error"


class NotFoundError(ChatError):
    code = "not_found"


class ForbiddenError(ChatError):
    code = "forbidden"


class AuthenticationError(ChatError):
    code = "authentication_required"


class ToolNotAllowedError(ChatError):
    code = "tool_not_allowed"


class ProposalConflictError(ChatError):
    code = "proposal_conflict"


class ProposalExpiredError(ChatError):
    code = "proposal_expired"


class ModelUnavailableError(ChatError):
    code = "model_unavailable"


class ExecutionInDoubtError(ChatError):
    code = "execution_in_doubt"
