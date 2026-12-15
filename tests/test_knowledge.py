import pytest
from src.config import settings
from src.knowledge import LocalKnowledgeBase


@pytest.fixture
def kb(tmp_path):
    """Provide an isolated LocalKnowledgeBase instance with a temporary Chroma DB path per test."""
    db_path = tmp_path / "test_chroma_db"
    return LocalKnowledgeBase(db_path=str(db_path))


def test_knowledge_base_initialization(kb):
    """Test that knowledge base initializes with correct configuration settings."""
    assert kb.embedding_model == settings.embedding_model
    assert kb.chat_model == settings.chat_model
    assert kb.chunk_size == settings.chunk_size
    assert kb.chunk_overlap == settings.chunk_overlap
    assert kb.splitter._separators == list(("\n\n", "\n", ".", "?", "!", ",", " ", ""))


def test_count_document(kb):
    """Test document addition and check that chunk count increases appropriately."""
    text = """
    # Technology and Education
    Technology has changed the way people learn and communicate. Today, students can access thousands of educational resources through the internet. 
    
    Online courses, digital libraries, and AI-powered applications help students improve their knowledge.
    
    ## Benefits of Technology
    1. Flexibility
    2. Accessibility
    3. Cost reduction
    
    Despite these benefits, technology has some disadvantages. Spending too much time in front of screens may cause eye strain.
    """

    kb.add_document(text)
    doc_count = kb.count_document()
    assert doc_count > 0  


def test_answer_query_flow(kb):
    """Test the end-to-end flow: ingest text -> query answer -> verify correct extraction and fallback behavior."""
    # 1. Ingest test document with specific facts
    test_text = "The secret code for the vault is 12345. The weather in Mars is always red."
    kb.add_document(test_text)
    
    # 2. Query for information present in the text
    question = "What is the vault code?"
    answer = kb.answer_query(question)
    
    # 3. Assert correct answer extraction
    assert "12345" in answer
    # 4. Query for information NOT present in the text
    unknown_question = "What is the capital of France?"
    unknown_answer = kb.answer_query(unknown_question)
    
    expected_phrases = [
        "not enough information",
        "don't have enough information",
        "do not have enough information",
        "don't know",
        "not mentioned",
    ]
    assert any(phrase in unknown_answer.lower() for phrase in expected_phrases)


def test_add_document_with_chunking_and_metadata(kb):
    """Test that documents are split into chunks with metadata properly persisted."""
    sample_text = (
    "FastAPI is a modern, fast web framework for building APIs with Python 3.8+ based on standard Python type hints. "
    "The key features are high performance, easy to learn, fast to code, and ready for production.\n\n"
    "Chroma is the open-source embedding database. Chroma makes it easy to build LLM apps by making knowledge, "
    "facts, and skills pluggable for LLMs. It runs completely locally inside your Python application."
    )

    sample_metadata = {"source": "ai_stack_overview.txt", "author": "tyler"}

    chunks_count = kb.add_document(text=sample_text, 
                                   chunk_size=120,
                                   chunk_overlap=25, 
                                   metadata=sample_metadata
                                   )
    
    assert chunks_count > 1 

    results = kb.query("FastAPI", n_results=1)

    assert results["metadatas"][0][0]["source"] == "ai_stack_overview.txt"


def test_query_with_metadata_filter(kb): 
        doc1 = "Python is a versatile programming language used in web and data science.\n\nIt emphasizes code readability and developer productivity."
        doc1_metadata = {"source": "python_guide.txt"}

        doc2 = "Linux is an open-source operating system kernel widely used in servers.\n\nIt provides strong security, multi-user support, and command-line control."
        doc2_metadata = {"source": "linux_guide.txt"}

        kb.add_document(text=doc1, metadata=doc1_metadata)
        kb.add_document(text=doc2, metadata=doc2_metadata)

        results = kb.query(query_text="operating system", where={"source": "linux_guide.txt"}, n_results=5)

        assert len(results["documents"][0]) > 0 
        assert results["metadatas"][0][0]["chunk_index"] == 0
        assert results["metadatas"][0][0]["total_chunks"] > 0
        for result in results["metadatas"][0]:
             assert result["source"] == "linux_guide.txt"
             


