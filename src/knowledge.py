import hashlib

import chromadb
import ollama
from langchain_text_splitters import RecursiveCharacterTextSplitter


class LocalKnowledgeBase:
    """Store text chunks in Chroma and answer questions using retrieved context."""

    def __init__(
        self,
        embedding_model="mxbai-embed-large",
        chat_model="llama3",
        chunk_size=100,
        chunk_overlap=20,
        separators=("\n\n", "\n", ".", "?", "!", ",", " ", ""),
        db_path="./my_vector_db",
    ):
        self.embedding_model = embedding_model
        self.chat_model = chat_model
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=list(separators),
        )

        self.chroma_client = chromadb.PersistentClient(path=db_path)
        self.collection = self.chroma_client.get_or_create_collection(
            name="knowledge_base"
        )

    def add_document(self, text: str) -> None:
        """Split and store a document, skipping chunks already in the collection."""
        chunks = self.splitter.split_text(text)

        for chunk in chunks:
            # ایجاد شناسه یکتا (Idempotency) بر اساس محتوای متن
            chunk_id = hashlib.md5(chunk.encode("utf-8")).hexdigest()
            existing = self.collection.get(ids=[chunk_id])

            if existing["ids"]:
                print(f"⏭️ Skipping chunk (already exists): {chunk_id[:8]}...")
                continue

            # دریافت Embedding از مدل اولاما
            embedding = ollama.embeddings(
                model=self.embedding_model,
                prompt=chunk,
            )["embedding"]

            self.collection.add(
                ids=[chunk_id],
                embeddings=[embedding],
                documents=[chunk],
            )

        print("✅ Document indexed and saved to disk.")

    def find_relevant_chunks(self, query: str, top_k: int = 10) -> list[str]:
        """Return up to top_k relevant chunks, or an empty list if none exist."""
        if top_k <= 0 or self.collection.count() == 0:
            return []

        query_embedding = ollama.embeddings(
            model=self.embedding_model,
            prompt=query.lower(),
        )["embedding"]

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self.collection.count()),
        )

        return results["documents"][0]

    def answer_query(self, query: str) -> str:
        """Answer a query using the most relevant stored chunks."""
        relevant_chunks = self.find_relevant_chunks(query, top_k=2)
        context = "\n".join(relevant_chunks)

        prompt = f"""
        You are a helpful assistant. Answer the question using only the context below.
        If the answer is not in the context, say that you do not have enough information.
        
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
