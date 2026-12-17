from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import timedelta
from fastapi.testclient import TestClient

from adapters.input.api import build_app
from application.service import RequestContext
from domain.errors import ExecutionInDoubtError, NotFoundError
from domain.models import (
    ChatEvent,
    ChatSession,
    ChatSessionKind,
    MutationProposal,
    OnboardingProgress,
    OnboardingReadiness,
    OnboardingStatus,
    ProposalStatus,
    ReadinessEvidence,
    ReadinessLevel,
    ReadinessState,
    ToolCall,
    utc_now,
)
from infrastructure.auth import RequestAuthenticator
from infrastructure.config import RuntimeSettings


def session() -> ChatSession:
    return ChatSession(
        tenant_id="foyer",
        user_id="alice",
        expires_at=utc_now() + timedelta(days=7),
    )


def proposal() -> MutationProposal:
    now = utc_now()
    return MutationProposal(
        session_id="session-1",
        turn_id="turn-1",
        tenant_id="foyer",
        user_id="alice",
        tool=ToolCall(name="shopping_create_shopping_list", arguments={"name": "X"}),
        target={"kind": "shopping", "identifier": None},
        before_digest="a" * 64,
        confirmation_digest="b" * 64,
        expires_at=now + timedelta(minutes=15),
        purge_at=now + timedelta(days=30),
    )


class StubService:
    def __init__(self) -> None:
        self.session = session()
        self.proposal = proposal()

    async def create_session(self, _ctx: RequestContext) -> ChatSession:
        return self.session

    async def list_sessions(
        self, _ctx: RequestContext, *, limit: int = 20
    ) -> list[ChatSession]:
        assert limit > 0
        return [self.session]

    async def onboarding_readiness(self, _ctx: RequestContext) -> OnboardingReadiness:
        return OnboardingReadiness(
            ready=False,
            estimated_minutes=5,
            evidence=(
                ReadinessEvidence(
                    key="first_recipe",
                    level=ReadinessLevel.REQUIRED,
                    state=ReadinessState.MISSING,
                    owner="recipe",
                    read_tool="recipe_list_recipes",
                    message="Créez votre première recette.",
                ),
            ),
            next_question="Comment souhaitez-vous créer votre recette ?",
        )

    async def start_onboarding(self, ctx: RequestContext) -> OnboardingProgress:
        self.session.kind = ChatSessionKind.ONBOARDING
        self.session.onboarding_status = OnboardingStatus.COLLECTING
        return OnboardingProgress(
            session=self.session,
            status=OnboardingStatus.COLLECTING,
            readiness=await self.onboarding_readiness(ctx),
        )

    async def current_onboarding(self, ctx: RequestContext) -> OnboardingProgress:
        return await self.start_onboarding(ctx)

    async def refresh_onboarding(
        self, _session_id: str, ctx: RequestContext
    ) -> OnboardingProgress:
        return await self.start_onboarding(ctx)

    async def cancel_onboarding(
        self, _session_id: str, ctx: RequestContext
    ) -> OnboardingProgress:
        progress = await self.start_onboarding(ctx)
        progress.session.onboarding_status = OnboardingStatus.CANCELLED
        return progress.model_copy(
            update={
                "session": progress.session,
                "status": OnboardingStatus.CANCELLED,
            }
        )

    async def get_session(self, session_id: str, _ctx: RequestContext) -> ChatSession:
        if session_id == "missing":
            raise NotFoundError("Conversation introuvable")
        return self.session

    async def stream_turn(
        self, session_id: str, content: str, ctx: RequestContext
    ) -> AsyncIterator[ChatEvent]:
        if content == "error":
            raise NotFoundError("Tour introuvable")
        if content == "in_doubt":
            raise ExecutionInDoubtError(
                "Résultat MCP incertain; l'écriture ne sera pas rejouée"
            )
        if content == "passe internal":
            raise RuntimeError("sensitive downstream detail")
        yield ChatEvent(
            event="text_delta",
            session_id=session_id,
            turn_id="turn",
            request_id=ctx.request_id,
            data={"text": "Bonjour"},
        )
        yield ChatEvent(
            event="completed",
            session_id=session_id,
            turn_id="turn",
            request_id=ctx.request_id,
        )

    async def get_proposal(
        self, _proposal_id: str, _ctx: RequestContext
    ) -> MutationProposal:
        return self.proposal

    async def confirm_proposal(
        self, _proposal_id: str, digest: str, _ctx: RequestContext
    ) -> MutationProposal:
        assert digest == "b" * 64
        self.proposal.status = ProposalStatus.APPLIED
        return self.proposal

    async def cancel_proposal(
        self, _proposal_id: str, _ctx: RequestContext
    ) -> MutationProposal:
        self.proposal.status = ProposalStatus.CANCELLED
        return self.proposal


TENANT_ID = "fc880718-cfc4-57e4-b7c5-2ceaad4199af"
MEMBERSHIP_ID = "8ec10692-f31b-5aba-9771-1b9da653c33e"
HEADERS = {"X-User-ID": "alice", "X-Rekipe-Tenant-Id": TENANT_ID}


def local_authenticator() -> RequestAuthenticator:
    return RequestAuthenticator(
        RuntimeSettings(
            environment="local",
            auth_disabled=True,
            local_tenant_id=TENANT_ID,
            local_membership_id=MEMBERSHIP_ID,
        )
    )


class CapturingAudit:
    def __init__(self) -> None:
        self.records: list[dict[str, object]] = []

    def record(self, _ctx: RequestContext, **metadata: object) -> None:
        self.records.append(metadata)


def test_api_contract_and_sse() -> None:
    initialized: list[str] = []

    async def initialize() -> None:
        initialized.append("start")

    async def close() -> None:
        initialized.append("stop")

    service = StubService()
    app = build_app(
        service,  # type: ignore[arg-type]
        local_authenticator(),
        initialize=initialize,
        close=close,
    )
    with TestClient(app, client=("127.0.0.1", 50000)) as client:
        assert client.get("/health").json() == {"status": "ok"}
        assert client.get("/ready").json() == {"status": "ready"}
        created = client.post("/v1/chat/sessions", headers=HEADERS)
        assert created.status_code == 201
        assert client.get("/v1/chat/sessions", headers=HEADERS).status_code == 200
        readiness = client.get("/v1/onboarding/readiness", headers=HEADERS)
        assert readiness.status_code == 200
        assert readiness.json()["ready"] is False
        assert readiness.json()["evidence"][0]["owner"] == "recipe"
        onboarding = client.post("/v1/onboarding/sessions", headers=HEADERS)
        assert onboarding.status_code == 200
        assert onboarding.json()["status"] == "collecting"
        current = client.get(
            "/v1/onboarding/sessions/current", headers=HEADERS
        )
        assert current.json()["session"]["kind"] == "onboarding"
        refreshed = client.post(
            f"/v1/onboarding/sessions/{service.session.uuid}/refresh",
            headers=HEADERS,
        )
        assert refreshed.json()["status"] == "collecting"
        cancelled_onboarding = client.post(
            f"/v1/onboarding/sessions/{service.session.uuid}/cancel",
            headers=HEADERS,
        )
        assert cancelled_onboarding.json()["status"] == "cancelled"
        assert (
            client.get(
                f"/v1/chat/sessions/{service.session.uuid}", headers=HEADERS
            ).status_code
            == 200
        )
        stream = client.post(
            f"/v1/chat/sessions/{service.session.uuid}/messages/stream",
            headers=HEADERS,
            json={"content": "bonjour"},
        )
        assert stream.headers["content-type"].startswith("text/event-stream")
        assert "event: text_delta" in stream.text
        assert "event: completed" in stream.text
        assert (
            client.get(
                f"/v1/chat/proposals/{service.proposal.uuid}", headers=HEADERS
            ).status_code
            == 200
        )
        confirmed = client.post(
            f"/v1/chat/proposals/{service.proposal.uuid}/confirm",
            headers=HEADERS,
            json={"confirmation_digest": "b" * 64},
        )
        assert confirmed.json()["status"] == "applied"
        cancelled = client.post(
            f"/v1/chat/proposals/{service.proposal.uuid}/cancel", headers=HEADERS
        )
        assert cancelled.json()["status"] == "cancelled"
    assert initialized == ["start", "stop"]


def test_readiness_is_unavailable_when_tenant_storage_fails() -> None:
    async def unavailable() -> None:
        raise RuntimeError("vault detail must stay private")

    app = build_app(
        StubService(),  # type: ignore[arg-type]
        local_authenticator(),
        readiness=unavailable,
    )

    with TestClient(app, client=("127.0.0.1", 50000)) as client:
        response = client.get("/ready")

    assert response.status_code == 503
    assert response.json() == {"detail": "storage_unavailable"}
    assert "vault detail" not in response.text


def test_api_errors_are_sanitized() -> None:
    service = StubService()
    app = build_app(
        service,  # type: ignore[arg-type]
        local_authenticator(),
    )
    client = TestClient(app, client=("127.0.0.1", 50000))
    missing = client.get("/v1/chat/sessions/missing", headers=HEADERS)
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "not_found"
    unauthorized = client.get("/v1/chat/sessions")
    assert unauthorized.status_code == 401
    stream = client.post(
        "/v1/chat/sessions/id/messages/stream",
        headers=HEADERS,
        json={"content": "error"},
    )
    assert "event: error" in stream.text
    assert "not_found" in stream.text
    uncertain = client.post(
        "/v1/chat/sessions/id/messages/stream",
        headers=HEADERS,
        json={"content": "in_doubt"},
    )
    assert "event: error" in uncertain.text
    assert "Vérifiez le planning avant de réessayer" in uncertain.text
    assert "MCP" not in uncertain.text


def test_internal_move_error_explains_recovery_without_leaking_details() -> None:
    service = StubService()
    audit = CapturingAudit()
    app = build_app(
        service,  # type: ignore[arg-type]
        local_authenticator(),
        audit=audit,  # type: ignore[arg-type]
    )
    client = TestClient(app, client=("127.0.0.1", 50000))

    stream = client.post(
        "/v1/chat/sessions/id/messages/stream",
        headers=HEADERS,
        json={"content": "passe internal"},
    )

    assert "Je n’ai pas pu préparer ce déplacement" in stream.text
    assert "le jour et le repas de départ" in stream.text
    assert "Rien n’a été modifié" in stream.text
    assert "sensitive downstream detail" not in stream.text
    assert "RuntimeError" not in stream.text
    turn_audit = audit.records[-1]
    assert turn_audit["outcome"] == "internal_error"
    assert turn_audit["error_type"] == "RuntimeError"
    assert str(turn_audit["error_source"]).endswith("stream_turn")
