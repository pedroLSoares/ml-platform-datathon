from unittest.mock import MagicMock, patch
from pathlib import Path

from src.agent.rag_pipeline import _build_documents, _FRAUD_PATTERNS


class TestBuildDocuments:
    def test_returns_one_document_per_pattern(self):
        docs = _build_documents()
        assert len(docs) == len(_FRAUD_PATTERNS)

    def test_document_content_contains_title(self):
        docs = _build_documents()
        for doc, pattern in zip(docs, _FRAUD_PATTERNS):
            assert pattern["title"] in doc.page_content

    def test_document_metadata_has_title_key(self):
        docs = _build_documents()
        for doc in docs:
            assert "title" in doc.metadata

    def test_document_content_contains_risk_signals(self):
        docs = _build_documents()
        first = docs[0]
        for signal in _FRAUD_PATTERNS[0]["risk_signals"]:
            assert signal in first.page_content

    def test_document_content_contains_recommendation(self):
        docs = _build_documents()
        first = docs[0]
        assert _FRAUD_PATTERNS[0]["recommendation"] in first.page_content


class TestGetRagRetriever:
    @patch("src.agent.rag_pipeline._INDEX_PATH")
    @patch("src.agent.rag_pipeline.FAISS")
    @patch("src.agent.rag_pipeline.GoogleGenerativeAIEmbeddings")
    def test_loads_existing_index_when_path_exists(self, mock_embeddings, mock_faiss, mock_path):
        from src.agent.rag_pipeline import get_rag_retriever
        get_rag_retriever.cache_clear()

        mock_path.exists.return_value = True
        mock_vectorstore = MagicMock()
        mock_faiss.load_local.return_value = mock_vectorstore

        retriever = get_rag_retriever(k=3)

        mock_faiss.load_local.assert_called_once()
        mock_vectorstore.as_retriever.assert_called_once_with(search_kwargs={"k": 3})
        get_rag_retriever.cache_clear()

    @patch("src.agent.rag_pipeline._INDEX_PATH")
    @patch("src.agent.rag_pipeline.FAISS")
    @patch("src.agent.rag_pipeline.GoogleGenerativeAIEmbeddings")
    def test_builds_and_saves_index_when_not_exists(self, mock_embeddings, mock_faiss, mock_path):
        from src.agent.rag_pipeline import get_rag_retriever
        get_rag_retriever.cache_clear()

        mock_path.exists.return_value = False
        mock_path.parent.mkdir = MagicMock()
        mock_vectorstore = MagicMock()
        mock_faiss.from_documents.return_value = mock_vectorstore

        retriever = get_rag_retriever(k=2)

        mock_faiss.from_documents.assert_called_once()
        mock_vectorstore.save_local.assert_called_once()
        get_rag_retriever.cache_clear()


class TestRebuildIndex:
    @patch("src.agent.rag_pipeline.get_rag_retriever")
    @patch("src.agent.rag_pipeline._INDEX_PATH")
    @patch("src.agent.rag_pipeline.shutil")
    def test_removes_existing_index_and_rebuilds(self, mock_shutil, mock_path, mock_retriever):
        mock_path.exists.return_value = True
        from src.agent.rag_pipeline import rebuild_index
        rebuild_index()
        mock_shutil.rmtree.assert_called_once_with(mock_path)
        mock_retriever.assert_called_once()

    @patch("src.agent.rag_pipeline.get_rag_retriever")
    @patch("src.agent.rag_pipeline._INDEX_PATH")
    @patch("src.agent.rag_pipeline.shutil")
    def test_skips_rmtree_when_index_absent(self, mock_shutil, mock_path, mock_retriever):
        mock_path.exists.return_value = False
        from src.agent.rag_pipeline import rebuild_index
        rebuild_index()
        mock_shutil.rmtree.assert_not_called()
        mock_retriever.assert_called_once()
