from unittest.mock import AsyncMock, Mock, patch

from adapters.output.repository import MongoConversationRepository


def test_mongo_client_preserves_utc_timezone() -> None:
    database = Mock()
    client = Mock()
    client.__getitem__ = Mock(return_value=database)
    database.__getitem__ = Mock(return_value=Mock())
    with patch(
        "adapters.output.repository.AsyncMongoClient", return_value=client
    ) as factory:
        MongoConversationRepository("mongodb://example", "chat")
    factory.assert_called_once_with("mongodb://example", tz_aware=True)


async def test_tenant_readiness_resolves_coordinates_and_pings_mongodb() -> None:
    resolver = AsyncMock(return_value=("mongodb://tenant", "chat_tenant"))
    client = Mock()
    client.admin.command = AsyncMock()
    with patch(
        "adapters.output.repository.AsyncMongoClient", return_value=client
    ) as factory:
        repository = MongoConversationRepository(
            tenant_resolver=resolver,
            readiness_tenant_id="fc880718-cfc4-57e4-b7c5-2ceaad4199af",
        )
        await repository.check_readiness()

    resolver.assert_awaited_once_with("fc880718-cfc4-57e4-b7c5-2ceaad4199af")
    factory.assert_called_once_with("mongodb://tenant", tz_aware=True)
    client.admin.command.assert_awaited_once_with("ping")
