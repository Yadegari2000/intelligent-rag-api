import hashlib
import chromadb
import ollama
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.config import settings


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
        """Initialize the knowledge base with models, chunker parameters, and persistent Chroma DB."""
        self.embedding_model = embedding_model
        self.chat_model = chat_model
        self.chunk_size = chunk_size          
        self.chunk_overlap = chunk_overlap
        
        # Configure the text splitter for RAG pipeline ingestion
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=list(separators),
        )

        # Initialize persistent Chroma client and collection
        self.chroma_client = chromadb.PersistentClient(path=db_path)
        self.collection = self.chroma_client.get_or_create_collection(
            name="knowledge_base"
        )

    def add_document(self, text: str) -> None:
        """Split a document into chunks, compute embeddings via Ollama, and store unique chunks in Chroma."""
        chunks = self.splitter.split_text(text)

        for chunk in chunks:
            # Generate a unique MD5 hash ID for each chunk to prevent duplication
            chunk_id = hashlib.md5(chunk.encode("utf-8")).hexdigest()
            existing = self.collection.get(ids=[chunk_id])

            if existing["ids"]:
                print(f"⏭️ Skipping chunk (already exists): {chunk_id[:8]}...")
                continue

            # Compute embedding vector for the text chunk
            embedding = ollama.embeddings(
                model=self.embedding_model,
                prompt=chunk,
            )["embedding"]

            # Store chunk and its embedding in the vector database
            self.collection.add(
                ids=[chunk_id],
                embeddings=[embedding],
                documents=[chunk],
            )

        print("✅ Document indexed and saved to disk.")

    def count_document(self) -> int:
        """Return the total number of stored chunks/documents in the collection."""
        return self.collection.count()

    def find_relevant_chunks(self, query: str, top_k: int = 10) -> list[str]:
        """Retrieve up to top_k relevant text chunks based on semantic similarity to the query."""
        if top_k <= 0 or self.collection.count() == 0:
            return []

        # Generate embedding for the search query
        query_embedding = ollama.embeddings(
            model=self.embedding_model,
            prompt=query.lower(),
        )["embedding"]

        # Query Chroma collection for nearest neighbors
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self.collection.count()),
        )

        return results["documents"][0]

    def answer_query(self, query: str) -> str:
        """Construct a RAG prompt using retrieved context and generate an answer via the local LLM."""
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

        response = ollama.chat(
            model=self.chat_model,
            messages=[{"role": "user", "content": prompt}],
        )

        answer = response["message"]["content"]
        print(answer)
        return answer
