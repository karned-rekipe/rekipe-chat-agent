from unittest.mock import Mock, patch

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
