import pytest
from src.config import settings
from src.knowledge import LocalKnowledgeBase
from unittest.mock import patch
import pytest
from src.knowledge import Text
from src.resilience import generate_with_validation_feedback


@pytest.fixture
def kb(tmp_path):
    """Provide isolated LocalKnowledgeBase instance with temporary Chroma DB path."""
    db_path = tmp_path / "test_chroma_db"
    return LocalKnowledgeBase(db_path=str(db_path))


def test_knowledge_base_initialization(kb):
    """Test knowledge base initializes with correct configuration settings."""
    assert kb.embedding_model == settings.embedding_model
    assert kb.chat_model == settings.chat_model
    assert kb.chunk_size == settings.chunk_size
    assert kb.chunk_overlap == settings.chunk_overlap
    
    # Verify text splitter separators are configured correctly
    expected_seps = list(("\n\n", "\n", ".", "?", "!", ",", " ", ""))
    assert kb.splitter._separators == expected_seps


def test_count_document(kb):
    """Test document addition and verify chunk count increases appropriately."""
    text = """
    # Technology and Education
    Technology has changed the way people learn and communicate. Today, students
    can access thousands of educational resources through the internet.

    Online courses, digital libraries, and AI-powered applications help students
    improve their knowledge.

    ## Benefits of Technology
    1. Flexibility
    2. Accessibility
    3. Cost reduction

    Despite these benefits, technology has some disadvantages. Spending too much
    time in front of screens may cause eye strain.
    """

    kb.add_document(text)
    doc_count = kb.count_document()
    # Verify at least one chunk was created
    assert doc_count > 0


def test_answer_query_flow(kb):
    """Test end-to-end flow: ingest text -> query -> verify extraction and fallback."""
    # Ingest test document with specific facts
    test_text = "The secret code for the vault is 12345. The weather in Mars is always red."
    kb.add_document(test_text)

    # Query for information present in text
    question = "What is the vault code?"
    answer = kb.answer_query(question)

    # Assert correct answer extraction
    assert "12345" in answer

    # Query for information NOT present in text
    unknown_question = "What is the capital of France?"
    unknown_answer = kb.answer_query(unknown_question)

    # Verify LLM indicates lack of information
    expected_phrases = [
        "not enough information",
        "don't have enough information",
        "do not have enough information",
        "don't know",
        "not mentioned",
    ]
    assert any(phrase in unknown_answer.lower() for phrase in expected_phrases)


def test_add_document_with_chunking_and_metadata(kb):
    """Test documents split into chunks with metadata properly persisted."""
    sample_text = (
        "FastAPI is a modern, fast web framework for building APIs with Python "
        "3.8+ based on standard Python type hints. The key features are high "
        "performance, easy to learn, fast to code, and ready for production.\n\n"
        "Chroma is the open-source embedding database. Chroma makes it easy to "
        "build LLM apps by making knowledge, facts, and skills pluggable for "
        "LLMs. It runs completely locally inside your Python application."
    )

    sample_metadata = {"source": "ai_stack_overview.txt", "author": "tyler"}

    # Add document with custom chunk parameters
    chunks_count = kb.add_document(
        text=sample_text,
        chunk_size=120,
        chunk_overlap=25,
        metadata=sample_metadata,
    )

    # Verify document was split into multiple chunks
    assert chunks_count > 1

    # Query and verify metadata is attached
    results = kb.query("FastAPI", n_results=1)
    assert results["metadatas"][0][0]["source"] == "ai_stack_overview.txt"


def test_query_with_metadata_filter(kb):
    """Test filtering query results by metadata attributes."""
    # Add first document with Python metadata
    doc1 = (
        "Python is a versatile programming language used in web and data "
        "science.\n\nIt emphasizes code readability and developer productivity."
    )
    doc1_metadata = {"source": "python_guide.txt"}

    # Add second document with Linux metadata
    doc2 = (
        "Linux is an open-source operating system kernel widely used in "
        "servers.\n\nIt provides strong security, multi-user support, and "
        "command-line control."
    )
    doc2_metadata = {"source": "linux_guide.txt"}

    kb.add_document(text=doc1, metadata=doc1_metadata)
    kb.add_document(text=doc2, metadata=doc2_metadata)

    # Query with metadata filter to get only Linux results
    results = kb.query(
        query_text="operating system",
        where={"source": "linux_guide.txt"},
        n_results=5,
    )

    # Verify results contain only Linux documents
    assert len(results["documents"][0]) > 0
    assert results["metadatas"][0][0]["chunk_index"] == 0
    assert results["metadatas"][0][0]["total_chunks"] > 0
    for result in results["metadatas"][0]:
        assert result["source"] == "linux_guide.txt"


def test_answer_query_retries_on_transient_failure():
    """Verify answer_query survives temporary LLM network glitch via retry."""
    kb = LocalKnowledgeBase(db_path=":memory:")

    # Simulate: first call fails, second call succeeds
    fake_chat_responses = [
        ConnectionError("Ollama connection timed out!"),
        {"message": {"content": "Tehran is the capital of Iran."}},
    ]

    # Mock embeddings to avoid real server calls
    with patch(
        "src.knowledge.ollama.embeddings", return_value={"embedding": [0.1] * 768}
    ):
        kb.add_document("Tehran is the capital of Iran.")

        # Mock chat with failure then success pattern
        with patch(
            "src.knowledge.ollama.chat", side_effect=fake_chat_responses
        ) as mock_chat:
            answer = kb.answer_query("What is the capital of Iran?")

            # Verify answer recovered after retry
            assert "Tehran" in answer
            # Verify function was called twice (first failed, second succeeded)
            assert mock_chat.call_count == 2


def test_get_embedding_retries_on_failure():
    """Verify _get_embedding retries and recovers from transient network errors."""
    kb = LocalKnowledgeBase(db_path=":memory:")

    # Simulate: first call fails, second call succeeds
    fake_embedding_responses = [
        ConnectionError("Ollama embedding service busy"),
        {"embedding": [0.2] * 768},
    ]

    with patch(
        "src.knowledge.ollama.embeddings", side_effect=fake_embedding_responses
    ) as mock_emb:
        emb = kb._get_embedding("sample text")

        # Verify correct embedding returned after retry
        assert len(emb) == 768
        # Verify function was called twice (first failed, second succeeded)
        assert mock_emb.call_count == 2

def validate(raw: str) -> str:
    """Validate raw LLM output with the Text model."""
    return Text(text=raw).text


def test_success_first_attempt():
    calls = []

    def fake_llm(prompt: str) -> str:
        calls.append(prompt)
        return "  valid answer  "

    result = generate_with_validation_feedback("q?", fake_llm, validate)
    assert result == "valid answer"
    assert len(calls) == 1


def test_success_second_attempt_after_feedback():
    prompts = []
    responses = iter(["   ", "corrected answer"])

    def fake_llm(prompt: str) -> str:
        prompts.append(prompt)
        return next(responses)

    result = generate_with_validation_feedback(
        "q?", fake_llm, validate, max_attempts=3
    )
    assert result == "corrected answer"
    assert len(prompts) == 2
    assert "previous response was invalid" in prompts[1].lower()
    assert "can not be empty" in prompts[1].lower()


def test_raises_runtime_error_after_max_attempts():
    calls = {"n": 0}

    def fake_llm(prompt: str) -> str:
        calls["n"] += 1
        return ""

    with pytest.raises(RuntimeError):
        generate_with_validation_feedback(
            "q?", fake_llm, validate, max_attempts=3
        )
    assert calls["n"] == 3


def test_invalid_max_attempts():
    with pytest.raises(ValueError):
        generate_with_validation_feedback(
            "q?", lambda p: "x", validate, max_attempts=0
        )