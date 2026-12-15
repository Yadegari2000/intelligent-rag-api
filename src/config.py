from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration settings loaded from environment variables."""
    
    app_name: str = "Intelligent RAG API"
    chroma_persist_dir: str = "./my_vector_db"
    embedding_model: str = "mxbai-embed-large"
    chat_model: str = "llama3"
    chunk_size: int = 100
    chunk_overlap: int = 20

    model_config = SettingsConfigDict(env_file=".env")


# Create a global singleton instance for settings across the application
settings = Settings()
