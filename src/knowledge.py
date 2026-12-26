import hashlib
import chromadb
import ollama
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.config import settings
from pydantic import BaseModel, field_validator
from src.resilience import retry_with_backoff, generate_with_validation_feedback

class Text(BaseModel):
    """Pydantic model for validating non-empty text input."""

    text: str

    @field_validator("text")
    @classmethod
    def text_must_not_be_empty(cls, value: str) -> str:
        """Ensure text is not empty or whitespace-only."""
        if not value.strip():
            raise ValueError("text can not be empty")
        return value.strip()


class LocalKnowledgeBase:
    """Manages document chunking, embeddings storage in ChromaDB, and local LLM queries."""

    def __init__(
        self,
        embedding_model: str = settings.embedding_model,
        chat_model: str = settings.chat_model,
        chunk_size: int = settings.chunk_size,
        chunk_overlap: int = settings.chunk_overlap,
        separators: tuple = ("\n\n", "\n", ".", "?", "!", ",", " ", ""),
        db_path: str = settings.chroma_persist_dir,
    ):
        """Initialize knowledge base with models, chunker parameters, and persistent Chroma DB."""
        self.embedding_model = embedding_model
        self.chat_model = chat_model
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators
        
        # Configure text splitter for RAG pipeline ingestion
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=list(separators),
        )

        # Initialize persistent ChromaDB client and collection
        self.chroma_client = chromadb.PersistentClient(path=db_path)
        self.collection = self.chroma_client.get_or_create_collection(
            name="knowledge_base"
        )

    @retry_with_backoff(max_retries=3, initial_delay=0.5, backoff_factor=2.0)
    def _get_embedding(self, text: str) -> list[float]:
        """Generate embedding vector for text using local embedding model."""
        response = ollama.embeddings(model=self.embedding_model, prompt=text)
        return response["embedding"]

    def add_document(
        self,
        text: str,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        metadata: dict | None = None,
    ) -> int:
        """Validate, split, embed, and store document chunks with metadata."""
        # Validate input text
        valid_text = text
        c_size = chunk_size or self.chunk_size
        c_overlap = chunk_overlap or self.chunk_overlap
        
        # Create splitter with custom parameters if provided
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=c_size,
            chunk_overlap=c_overlap,
            separators=list(self.separators),
        )
        chunks = splitter.split_text(valid_text)

        for idx, chunk in enumerate(chunks):
            # Generate unique MD5 hash ID for each chunk to prevent duplication
            chunk_id = hashlib.md5(chunk.encode("utf-8")).hexdigest()
            existing = self.collection.get(ids=[chunk_id])

            # Skip if chunk already exists in collection
            if existing["ids"]:
                print(f"⏭️ Skipping chunk (already exists): {chunk_id[:8]}...")
                continue

            # Compute embedding vector for the chunk
            embedding = self._get_embedding(text=chunk)

            # Prepare arguments for adding to collection
            add_kwargs = {
                "ids": [chunk_id],
                "embeddings": [embedding],
                "documents": [chunk],
            }

            # Add metadata if provided with chunk index tracking
            if metadata:
                chunk_metadata = metadata.copy()
                chunk_metadata["chunk_index"] = idx
                chunk_metadata["total_chunks"] = len(chunks)
                add_kwargs["metadatas"] = [chunk_metadata]

            self.collection.add(**add_kwargs)

        print("✅ Document indexed and saved to disk.")
        return len(chunks)

    def count_document(self) -> int:
        """Return total number of stored chunks/documents in collection."""
        return self.collection.count()

    def query(
        self,
        query_text: str,
        where: dict | None = None,
        n_results: int = 5,
    ) -> dict:
        """Query ChromaDB and return raw results with documents, metadata, and distances."""
        total_docs = self.collection.count()
        
        # Return empty results if no documents exist
        if total_docs == 0:
            return {
                "documents": [[]],
                "metadatas": [[]],
                "distances": [[]],
                "ids": [[]],
            }

        # Generate embedding for query text
        query_embedding = self._get_embedding(text=query_text.lower())

        # Build query arguments
        query_args = {
            "query_embeddings": [query_embedding],
            "n_results": min(n_results, total_docs),
        }

        # Add optional where filter
        if where:
            query_args["where"] = where

        return self.collection.query(**query_args)

    def find_relevant_chunks(self, query: str, top_k: int = 10) -> list[str]:
        """Retrieve up to top_k relevant chunks based on semantic similarity."""
        results = self.query(query_text=query, n_results=top_k)
        return results["documents"][0] if results["documents"] else []

    @retry_with_backoff(max_retries=3, initial_delay=0.5, backoff_factor=2.0)
    def _call_llm(self, prompt: str) -> str:
        """Call local LLM with prompt and return generated response."""
        response = ollama.chat(
            model=self.chat_model,
            messages=[{"role": "user", "content": prompt}],
        )
        answer = response["message"]["content"]
        return answer


    @staticmethod
    def _validate_non_empty_text(raw_text: str) -> str:
        """Validate LLM output using the Text model and return clean text."""
        return Text(text=raw_text).text

    def answer_query(self, query: str) -> str:
        """Construct RAG prompt and generate a validated answer."""
        relevant_chunks = self.find_relevant_chunks(query, top_k=2)
        context = "\n".join(relevant_chunks)

        prompt = f"""
        You are a helpful assistant. Answer the question strictly based on context.
        If the answer is not in the context, say that you do not have enough information.
        Do not provide additional benefits, explanations, or examples unless they are explicitly mentioned in the context.

        Context:
        {context}

        Question: {query}

        Answer:
        """

        # Self-correction loop: validation errors are fed back to the LLM.
        return generate_with_validation_feedback(
            prompt=prompt,
            llm_caller=self._call_llm,
            validator=self._validate_non_empty_text,
            max_attempts=3,
        )


