from unittest.mock import MagicMock, patch


def _mock_fraud_store_init(self) -> None:
    """Stub de FraudFeatureStore.__init__ sem I/O externo."""
    self._feature_refs_cache = {}
    self.store = MagicMock()


# Aplicado no nível de módulo para que o proxy lazy nunca tente conectar
# a S3, PostgreSQL ou criar arquivos de registry durante os testes.
_feast_patcher = patch(
    "src.features.feature_store.FraudFeatureStore.__init__",
    _mock_fraud_store_init,
)
_feast_patcher.start()
