"""FastAPI REST and SSE contract."""

from __future__ import annotations

import traceback
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import asyncio

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from application.service import ChatService, RequestContext
from domain.errors import (
    ChatError,
    AuthenticationError,
    ExecutionInDoubtError,
    ForbiddenError,
    ModelUnavailableError,
    NotFoundError,
    ProposalConflictError,
    ProposalExpiredError,
    ToolNotAllowedError,
)
from domain.models import (
    ChatEvent,
    ChatSession,
    MutationProposal,
    OnboardingProgress,
    OnboardingReadiness,
)
from infrastructure.audit import AuditLogger
from infrastructure.auth import RequestAuthenticator


class MessageRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    content: str = Field(min_length=1, max_length=12_000)


class ConfirmRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    confirmation_digest: str = Field(min_length=64, max_length=64)


def build_app(
    service: ChatService,
    authenticator: RequestAuthenticator,
    *,
    initialize: Callable[[], Any] | None = None,
    close: Callable[[], Any] | None = None,
    readiness: Callable[[], Any] | None = None,
    audit: AuditLogger | None = None,
) -> FastAPI:
    audit_logger = audit or AuditLogger()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if initialize is not None:
            await initialize()
        yield
        if close is not None:
            await close()

    documentation: dict[str, Any] = (
        {}
        if authenticator.expose_documentation
        else {
            "docs_url": None,
            "redoc_url": None,
            "openapi_url": None,
        }
    )
    app = FastAPI(
        title="Rekipe Chat Agent",
        version="0.1.0",
        lifespan=lifespan,
        **documentation,
    )

    def context(request: Request) -> RequestContext:
        return authenticator.authenticate(
            request.headers,
            client_host=request.client.host if request.client else None,
        )

    @app.exception_handler(ChatError)
    async def chat_error_handler(_request: Request, exc: ChatError) -> JSONResponse:
        status = _status_for(exc)
        return JSONResponse(
            status_code=status,
            content={"error": {"code": exc.code, "message": _public_message(exc)}},
        )

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/ready")
    async def ready() -> dict[str, str]:
        if readiness is not None:
            try:
                await asyncio.wait_for(readiness(), timeout=2.0)
            except Exception as exc:
                raise HTTPException(
                    status_code=503, detail="storage_unavailable"
                ) from exc
        return {"status": "ready"}

    @app.post("/v1/chat/sessions", response_model=ChatSession, status_code=201)
    async def create_session(
        ctx: RequestContext = Depends(context),
    ) -> ChatSession:
        session = await service.create_session(ctx)
        audit_logger.record(
            ctx,
            action="session.create",
            outcome="success",
            session_id=session.uuid,
        )
        return session

    @app.get("/v1/onboarding/readiness", response_model=OnboardingReadiness)
    async def onboarding_readiness(
        ctx: RequestContext = Depends(context),
    ) -> OnboardingReadiness:
        result = await service.onboarding_readiness(ctx)
        audit_logger.record(
            ctx,
            action="onboarding.readiness",
            outcome="ready" if result.ready else "incomplete",
        )
        return result

    @app.post("/v1/onboarding/sessions", response_model=OnboardingProgress)
    async def start_onboarding(
        ctx: RequestContext = Depends(context),
    ) -> OnboardingProgress:
        progress = await service.start_onboarding(ctx)
        audit_logger.record(
            ctx,
            action="onboarding.start",
            outcome=progress.status.value,
            session_id=progress.session.uuid,
        )
        return progress

    @app.get(
        "/v1/onboarding/sessions/current",
        response_model=OnboardingProgress,
    )
    async def current_onboarding(
        ctx: RequestContext = Depends(context),
    ) -> OnboardingProgress:
        return await service.current_onboarding(ctx)

    @app.post(
        "/v1/onboarding/sessions/{session_id}/refresh",
        response_model=OnboardingProgress,
    )
    async def refresh_onboarding(
        session_id: str,
        ctx: RequestContext = Depends(context),
    ) -> OnboardingProgress:
        progress = await service.refresh_onboarding(session_id, ctx)
        audit_logger.record(
            ctx,
            action="onboarding.refresh",
            outcome=progress.status.value,
            session_id=session_id,
        )
        return progress

    @app.post(
        "/v1/onboarding/sessions/{session_id}/cancel",
        response_model=OnboardingProgress,
    )
    async def cancel_onboarding(
        session_id: str,
        ctx: RequestContext = Depends(context),
    ) -> OnboardingProgress:
        progress = await service.cancel_onboarding(session_id, ctx)
        audit_logger.record(
            ctx,
            action="onboarding.cancel",
            outcome=progress.status.value,
            session_id=session_id,
        )
        return progress

    @app.get("/v1/chat/sessions", response_model=list[ChatSession])
    async def list_sessions(
        limit: int = 20,
        ctx: RequestContext = Depends(context),
    ) -> list[ChatSession]:
        return await service.list_sessions(ctx, limit=limit)

    @app.get("/v1/chat/sessions/{session_id}", response_model=ChatSession)
    async def get_session(
        session_id: str,
        ctx: RequestContext = Depends(context),
    ) -> ChatSession:
        return await service.get_session(session_id, ctx)

    @app.post("/v1/chat/sessions/{session_id}/messages/stream")
    async def stream_message(
        session_id: str,
        payload: MessageRequest,
        ctx: RequestContext = Depends(context),
    ) -> StreamingResponse:
        async def events() -> AsyncIterator[str]:
            outcome = "success"
            model_usage: dict[str, int] = {}
            failure_metadata: dict[str, str] = {}
            try:
                async for event in service.stream_turn(
                    session_id, payload.content, ctx
                ):
                    if event.event == "completed":
                        candidate = event.data.get("model_usage")
                        if isinstance(candidate, dict):
                            model_usage = {
                                str(key): int(value)
                                for key, value in candidate.items()
                                if isinstance(value, int)
                            }
                    yield _sse(event)
            except ChatError as exc:
                outcome = exc.code
                error = ChatEvent(
                    event="error",
                    session_id=session_id,
                    turn_id="unknown",
                    request_id=ctx.request_id,
                    data={"code": exc.code, "message": _public_message(exc)},
                )
                yield _sse(error)
            except Exception as exc:
                outcome = "internal_error"
                failure_metadata = {
                    "error_type": type(exc).__name__,
                    "error_source": _safe_error_source(exc),
                }
                error = ChatEvent(
                    event="error",
                    session_id=session_id,
                    turn_id="unknown",
                    request_id=ctx.request_id,
                    data={
                        "code": "internal_error",
                        "message": _internal_error_message(payload.content),
                    },
                )
                yield _sse(error)
            finally:
                audit_logger.record(
                    ctx,
                    action="turn.stream",
                    outcome=outcome,
                    session_id=session_id,
                    model_usage=model_usage,
                    **failure_metadata,
                )

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/v1/chat/proposals/{proposal_id}", response_model=MutationProposal)
    async def get_proposal(
        proposal_id: str,
        ctx: RequestContext = Depends(context),
    ) -> MutationProposal:
        return await service.get_proposal(proposal_id, ctx)

    @app.post(
        "/v1/chat/proposals/{proposal_id}/confirm", response_model=MutationProposal
    )
    async def confirm_proposal(
        proposal_id: str,
        payload: ConfirmRequest,
        ctx: RequestContext = Depends(context),
    ) -> MutationProposal:
        try:
            proposal = await service.confirm_proposal(
                proposal_id, payload.confirmation_digest, ctx
            )
        except ChatError as exc:
            audit_logger.record(
                ctx,
                action="proposal.confirm",
                outcome=exc.code,
                proposal_id=proposal_id,
            )
            raise
        audit_logger.record(
            ctx,
            action="proposal.confirm",
            outcome=proposal.status.value,
            session_id=proposal.session_id,
            proposal_id=proposal.uuid,
            tool=proposal.tool.name,
        )
        return proposal

    @app.post(
        "/v1/chat/proposals/{proposal_id}/cancel", response_model=MutationProposal
    )
    async def cancel_proposal(
        proposal_id: str,
        ctx: RequestContext = Depends(context),
    ) -> MutationProposal:
        proposal = await service.cancel_proposal(proposal_id, ctx)
        audit_logger.record(
            ctx,
            action="proposal.cancel",
            outcome=proposal.status.value,
            session_id=proposal.session_id,
            proposal_id=proposal.uuid,
            tool=proposal.tool.name,
        )
        return proposal

    return app


def _sse(event: ChatEvent) -> str:
    payload = event.model_dump_json()
    return f"event: {event.event}\ndata: {payload}\n\n"


def _safe_error_source(exc: Exception) -> str:
    """Return code location only, without exception text or business payloads."""

    frames = traceback.extract_tb(exc.__traceback__)
    if not frames:
        return "unknown"
    frame = frames[-1]
    return f"{Path(frame.filename).name}:{frame.lineno}:{frame.name}"


def _internal_error_message(content: str) -> str:
    normalized = content.casefold()
    move_markers = (
        "avance",
        "décale",
        "decale",
        "déplace",
        "deplace",
        "passe",
        "reporte",
    )
    if any(marker in normalized for marker in move_markers):
        return (
            "Je n’ai pas pu préparer ce déplacement à partir de la conversation "
            "en cours. Rien n’a été modifié. Reprenez en précisant la recette, "
            "le jour et le repas de départ, puis le jour et le repas d’arrivée."
        )
    return (
        "Un problème a interrompu l’analyse avant qu’une action puisse être "
        "préparée. Rien n’a été modifié. Reformulez en précisant l’élément "
        "concerné et le résultat attendu."
    )


def _status_for(exc: ChatError) -> int:
    if isinstance(exc, AuthenticationError):
        return 401
    if isinstance(exc, ForbiddenError):
        return 403
    if isinstance(exc, NotFoundError):
        return 404
    if isinstance(exc, (ProposalConflictError, ProposalExpiredError)):
        return 409
    if isinstance(exc, ExecutionInDoubtError):
        return 503
    return 422


def _public_message(exc: ChatError) -> str:
    """Keep protocol and infrastructure details out of the user-facing API."""

    if isinstance(exc, ExecutionInDoubtError):
        return (
            "Je ne peux pas confirmer que la modification a été enregistrée. "
            "Vérifiez le planning avant de réessayer."
        )
    if isinstance(exc, ModelUnavailableError):
        return (
            "Le chatbot n’est pas disponible pour le moment. "
            "Réessayez dans quelques instants."
        )
    if isinstance(exc, ToolNotAllowedError):
        return "Cette action n’est pas disponible depuis le chatbot."
    if isinstance(exc, ProposalConflictError):
        return (
            "Le planning a changé depuis votre demande. "
            "Relancez l’action pour utiliser les informations à jour."
        )
    if isinstance(exc, ProposalExpiredError):
        return (
            "Cette confirmation est restée en attente trop longtemps et a expiré. "
            "Rien n’a été modifié. Redemandez l’action pour obtenir une nouvelle "
            "confirmation."
        )
    if isinstance(exc, NotFoundError):
        return "L’élément demandé n’a pas été trouvé."
    if isinstance(exc, ForbiddenError):
        return "Vous n’avez pas accès à cette action."
    return "Je n’ai pas pu terminer cette demande."
