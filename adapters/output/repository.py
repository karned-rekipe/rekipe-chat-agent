"""MongoDB production repository and in-memory test adapter."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from copy import deepcopy
from typing import Any
from pymongo import ASCENDING, DESCENDING, AsyncMongoClient, ReturnDocument

from domain.models import (
    ChatSession,
    ChatSessionKind,
    MutationProposal,
    ProposalStatus,
    utc_now,
)


class MemoryConversationRepository:
    def __init__(self) -> None:
        self.sessions: dict[str, ChatSession] = {}
        self.proposals: dict[str, MutationProposal] = {}
        self._lock = asyncio.Lock()

    async def create_session(self, session: ChatSession) -> ChatSession:
        self.sessions[session.uuid] = deepcopy(session)
        return deepcopy(session)

    async def get_session(
        self, session_id: str, *, tenant_id: str, user_id: str
    ) -> ChatSession | None:
        session = self.sessions.get(session_id)
        if (
            session is None
            or session.tenant_id != tenant_id
            or session.user_id != user_id
        ):
            return None
        return deepcopy(session)

    async def save_session(self, session: ChatSession) -> ChatSession:
        self.sessions[session.uuid] = deepcopy(session)
        return deepcopy(session)

    async def list_sessions(
        self, *, tenant_id: str, user_id: str, limit: int
    ) -> list[ChatSession]:
        sessions = [
            deepcopy(item)
            for item in self.sessions.values()
            if item.tenant_id == tenant_id and item.user_id == user_id
        ]
        return sorted(sessions, key=lambda item: item.updated_at, reverse=True)[:limit]

    async def get_latest_onboarding_session(
        self, *, tenant_id: str, user_id: str
    ) -> ChatSession | None:
        sessions = [
            item
            for item in self.sessions.values()
            if item.tenant_id == tenant_id
            and item.user_id == user_id
            and item.kind is ChatSessionKind.ONBOARDING
        ]
        if not sessions:
            return None
        return deepcopy(max(sessions, key=lambda item: item.updated_at))

    async def save_proposal(self, proposal: MutationProposal) -> MutationProposal:
        self.proposals[proposal.uuid] = deepcopy(proposal)
        return deepcopy(proposal)

    async def get_proposal(
        self, proposal_id: str, *, tenant_id: str, user_id: str
    ) -> MutationProposal | None:
        proposal = self.proposals.get(proposal_id)
        if (
            proposal is None
            or proposal.tenant_id != tenant_id
            or proposal.user_id != user_id
        ):
            return None
        return deepcopy(proposal)

    async def claim_proposal(
        self,
        proposal_id: str,
        *,
        tenant_id: str,
        user_id: str,
        confirmation_digest: str,
    ) -> MutationProposal | None:
        async with self._lock:
            proposal = self.proposals.get(proposal_id)
            if (
                proposal is None
                or proposal.tenant_id != tenant_id
                or proposal.user_id != user_id
                or proposal.confirmation_digest != confirmation_digest
                or proposal.status is not ProposalStatus.PENDING
                or proposal.expires_at <= utc_now()
            ):
                return None
            proposal.status = ProposalStatus.EXECUTING
            proposal.updated_at = utc_now()
            return deepcopy(proposal)


class MongoConversationRepository:
    def __init__(
        self,
        mongodb_url: str | None = None,
        database: str | None = None,
        *,
        tenant_resolver: Callable[[str], Awaitable[tuple[str, str]]] | None = None,
        readiness_tenant_id: str | None = None,
    ) -> None:
        if tenant_resolver is None and (not mongodb_url or not database):
            raise ValueError("MongoDB statique ou tenant_resolver requis")
        self._tenant_resolver = tenant_resolver
        self._readiness_tenant_id = readiness_tenant_id
        self._clients: dict[tuple[str, str], AsyncMongoClient[dict[str, Any]]] = {}
        self._collections: dict[str, tuple[Any, Any]] = {}
        self._initialized: set[str] = set()
        self._initialization_lock = asyncio.Lock()
        self._static_tenant_key = "__local_static__"
        if mongodb_url and database:
            client: AsyncMongoClient[dict[str, Any]] = AsyncMongoClient(
                mongodb_url,
                tz_aware=True,
            )
            self._clients[(mongodb_url, database)] = client
            db = client[database]
            self._collections[self._static_tenant_key] = (
                db["chat_sessions"],
                db["mutation_proposals"],
            )

    async def initialize(self) -> None:
        if self._tenant_resolver is None:
            await self._ensure_indexes(self._static_tenant_key)

    async def check_readiness(self) -> None:
        client = await self._readiness_client()
        await client.admin.command("ping")

    async def _readiness_client(self) -> AsyncMongoClient[dict[str, Any]]:
        if self._tenant_resolver is None:
            return next(iter(self._clients.values()))
        if not self._readiness_tenant_id:
            raise RuntimeError("Tenant de readiness absent")
        mongodb_url, database = await self._tenant_resolver(self._readiness_tenant_id)
        client_key = (mongodb_url, database)
        cached = self._clients.get(client_key)
        if cached is not None:
            return cached
        client: AsyncMongoClient[dict[str, Any]] = AsyncMongoClient(
            mongodb_url, tz_aware=True
        )
        self._clients[client_key] = client
        return client

    async def _ensure_indexes(self, tenant_id: str) -> tuple[Any, Any]:
        sessions, proposals = await self._for_tenant(tenant_id)
        if tenant_id in self._initialized:
            return sessions, proposals
        async with self._initialization_lock:
            if tenant_id in self._initialized:
                return sessions, proposals
            await sessions.create_index(
                [("expires_at", ASCENDING)], expireAfterSeconds=0
            )
            await sessions.create_index(
                [
                    ("tenant_id", ASCENDING),
                    ("user_id", ASCENDING),
                    ("updated_at", DESCENDING),
                ]
            )
            await sessions.create_index(
                [
                    ("tenant_id", ASCENDING),
                    ("user_id", ASCENDING),
                    ("kind", ASCENDING),
                    ("updated_at", DESCENDING),
                ]
            )
            await proposals.create_index(
                [("purge_at", ASCENDING)], expireAfterSeconds=0
            )
            await proposals.create_index(
                [
                    ("tenant_id", ASCENDING),
                    ("user_id", ASCENDING),
                    ("uuid", ASCENDING),
                ],
                unique=True,
            )
            self._initialized.add(tenant_id)
        return sessions, proposals

    async def _for_tenant(self, tenant_id: str) -> tuple[Any, Any]:
        key = self._static_tenant_key if self._tenant_resolver is None else tenant_id
        cached = self._collections.get(key)
        if cached is not None:
            return cached
        if self._tenant_resolver is None:
            raise RuntimeError("Stockage MongoDB local absent")
        mongodb_url, database = await self._tenant_resolver(tenant_id)
        client_key = (mongodb_url, database)
        client = self._clients.get(client_key)
        if client is None:
            client = AsyncMongoClient(mongodb_url, tz_aware=True)
            self._clients[client_key] = client
        db = client[database]
        collections = (db["chat_sessions"], db["mutation_proposals"])
        self._collections[key] = collections
        return collections

    async def close(self) -> None:
        for client in self._clients.values():
            await client.close()

    async def create_session(self, session: ChatSession) -> ChatSession:
        sessions, _ = await self._ensure_indexes(session.tenant_id)
        await sessions.insert_one(session.model_dump(mode="python"))
        return session

    async def get_session(
        self, session_id: str, *, tenant_id: str, user_id: str
    ) -> ChatSession | None:
        sessions, _ = await self._ensure_indexes(tenant_id)
        document = await sessions.find_one(
            {"uuid": session_id, "tenant_id": tenant_id, "user_id": user_id},
            {"_id": 0},
        )
        return ChatSession.model_validate(document) if document else None

    async def save_session(self, session: ChatSession) -> ChatSession:
        sessions, _ = await self._ensure_indexes(session.tenant_id)
        await sessions.replace_one(
            {
                "uuid": session.uuid,
                "tenant_id": session.tenant_id,
                "user_id": session.user_id,
            },
            session.model_dump(mode="python"),
            upsert=True,
        )
        return session

    async def list_sessions(
        self, *, tenant_id: str, user_id: str, limit: int
    ) -> list[ChatSession]:
        sessions, _ = await self._ensure_indexes(tenant_id)
        cursor = (
            sessions.find({"tenant_id": tenant_id, "user_id": user_id}, {"_id": 0})
            .sort("updated_at", DESCENDING)
            .limit(limit)
        )
        return [ChatSession.model_validate(item) async for item in cursor]

    async def get_latest_onboarding_session(
        self, *, tenant_id: str, user_id: str
    ) -> ChatSession | None:
        sessions, _ = await self._ensure_indexes(tenant_id)
        document = await sessions.find_one(
            {
                "tenant_id": tenant_id,
                "user_id": user_id,
                "kind": ChatSessionKind.ONBOARDING.value,
            },
            {"_id": 0},
            sort=[("updated_at", DESCENDING)],
        )
        return ChatSession.model_validate(document) if document else None

    async def save_proposal(self, proposal: MutationProposal) -> MutationProposal:
        _, proposals = await self._ensure_indexes(proposal.tenant_id)
        await proposals.replace_one(
            {
                "uuid": proposal.uuid,
                "tenant_id": proposal.tenant_id,
                "user_id": proposal.user_id,
            },
            proposal.model_dump(mode="python"),
            upsert=True,
        )
        return proposal

    async def get_proposal(
        self, proposal_id: str, *, tenant_id: str, user_id: str
    ) -> MutationProposal | None:
        _, proposals = await self._ensure_indexes(tenant_id)
        document = await proposals.find_one(
            {"uuid": proposal_id, "tenant_id": tenant_id, "user_id": user_id},
            {"_id": 0},
        )
        return MutationProposal.model_validate(document) if document else None

    async def claim_proposal(
        self,
        proposal_id: str,
        *,
        tenant_id: str,
        user_id: str,
        confirmation_digest: str,
    ) -> MutationProposal | None:
        now = utc_now()
        _, proposals = await self._ensure_indexes(tenant_id)
        document = await proposals.find_one_and_update(
            {
                "uuid": proposal_id,
                "tenant_id": tenant_id,
                "user_id": user_id,
                "confirmation_digest": confirmation_digest,
                "status": ProposalStatus.PENDING.value,
                "expires_at": {"$gt": now},
            },
            {
                "$set": {
                    "status": ProposalStatus.EXECUTING.value,
                    "updated_at": now,
                }
            },
            projection={"_id": 0},
            return_document=ReturnDocument.AFTER,
        )
        return MutationProposal.model_validate(document) if document else None
