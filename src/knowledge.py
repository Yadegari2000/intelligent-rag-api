import hashlib
import chromadb
import ollama
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.config import settings
from pydantic import BaseModel, field_validator


class Text(BaseModel):
    text: str

    @field_validator("text")
    @classmethod
    def text_must_not_be_empty(cls, value:str) -> str:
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
        """Initialize the knowledge base with models, chunker parameters, and persistent Chroma DB."""
        self.embedding_model = embedding_model
        self.chat_model = chat_model
        self.chunk_size = chunk_size          
        self.chunk_overlap = chunk_overlap
        self.separators = separators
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


    def add_document(self, text: str, chunk_size: int | None = None, chunk_overlap: int | None = None, metadata: dict | None = None) -> int:
        """Validate, split, embed, and store document chunks with metadata in ChromaDB."""
        valid_text = Text(text=text).text
        c_size = chunk_size or self.chunk_size
        c_overlap = chunk_overlap or self.chunk_overlap
        splitter = RecursiveCharacterTextSplitter(
         chunk_size=c_size,
         chunk_overlap=c_overlap,
         separators=list(self.separators),
        )
        chunks = splitter.split_text(valid_text)

        for idx, chunk in enumerate(chunks):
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

            add_kwargs = {
                        "ids": [chunk_id],
                        "embeddings": [embedding],
                        "documents": [chunk],
                        }
            

            if metadata:
                chunk_metadata = metadata.copy()
                chunk_metadata["chunk_index"] = idx
                chunk_metadata["total_chunks"] = len(chunks)
                add_kwargs["metadatas"] = [chunk_metadata]

            self.collection.add(**add_kwargs)


        print("✅ Document indexed and saved to disk.")
        
        return len(chunks)            
        

    def count_document(self) -> int:
        """Return the total number of stored chunks/documents in the collection."""
        return self.collection.count()


    def query(self, query_text: str, where:dict |None = None,  n_results: int = 5) -> dict:
        """Query ChromaDB directly and return raw results including documents and metadatas."""
        total_docs = self.collection.count()
        if total_docs == 0:
            return {"documents": [[]], "metadatas": [[]], "distances": [[]], "ids": [[]]}

        query_embedding = ollama.embeddings(
            model=self.embedding_model,
            prompt=query_text.lower(),
        )["embedding"]

        query_args = {
                    "query_embeddings":[query_embedding],
                    "n_results":min(n_results, total_docs)
                    }

        if where:
            query_args["where"] = where


        return self.collection.query(**query_args)


    def find_relevant_chunks(self, query: str, top_k: int = 10) -> list[str]:
        """Retrieve up to top_k relevant text chunks based on semantic similarity."""
        results = self.query(query_text=query, n_results=top_k)
        return results["documents"][0] if results["documents"] else []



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
