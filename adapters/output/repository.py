"""MongoDB production repository and in-memory test adapter."""

from __future__ import annotations

import asyncio
from copy import deepcopy
from typing import Any
from pymongo import ASCENDING, DESCENDING, AsyncMongoClient, ReturnDocument

from domain.models import ChatSession, MutationProposal, ProposalStatus, utc_now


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
    def __init__(self, mongodb_url: str, database: str) -> None:
        self._client: AsyncMongoClient[dict[str, Any]] = AsyncMongoClient(
            mongodb_url,
            tz_aware=True,
        )
        db = self._client[database]
        self._sessions = db["chat_sessions"]
        self._proposals = db["mutation_proposals"]

    async def initialize(self) -> None:
        await self._sessions.create_index(
            [("expires_at", ASCENDING)], expireAfterSeconds=0
        )
        await self._sessions.create_index(
            [("tenant_id", ASCENDING), ("user_id", ASCENDING), ("updated_at", DESCENDING)]
        )
        await self._proposals.create_index(
            [("purge_at", ASCENDING)], expireAfterSeconds=0
        )
        await self._proposals.create_index(
            [("tenant_id", ASCENDING), ("user_id", ASCENDING), ("uuid", ASCENDING)],
            unique=True,
        )

    async def close(self) -> None:
        await self._client.close()

    async def create_session(self, session: ChatSession) -> ChatSession:
        await self._sessions.insert_one(session.model_dump(mode="python"))
        return session

    async def get_session(
        self, session_id: str, *, tenant_id: str, user_id: str
    ) -> ChatSession | None:
        document = await self._sessions.find_one(
            {"uuid": session_id, "tenant_id": tenant_id, "user_id": user_id},
            {"_id": 0},
        )
        return ChatSession.model_validate(document) if document else None

    async def save_session(self, session: ChatSession) -> ChatSession:
        await self._sessions.replace_one(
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
        cursor = (
            self._sessions.find(
                {"tenant_id": tenant_id, "user_id": user_id}, {"_id": 0}
            )
            .sort("updated_at", DESCENDING)
            .limit(limit)
        )
        return [ChatSession.model_validate(item) async for item in cursor]

    async def save_proposal(self, proposal: MutationProposal) -> MutationProposal:
        await self._proposals.replace_one(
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
        document = await self._proposals.find_one(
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
        document = await self._proposals.find_one_and_update(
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
