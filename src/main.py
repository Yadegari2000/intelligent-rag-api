import logging
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, field_validator, ValidationError
from src.config import settings
from src.knowledge import LocalKnowledgeBase

# Configure logging for production-grade observability
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Pydantic Schemas for request and response validation
class QueryRequest(BaseModel):
    question: str

    @field_validator("question")
    @classmethod
    def text_must_not_be_empty(cls, value: str) -> str:
        """Ensure question is not empty or whitespace-only."""
        if not value.strip():
            raise ValueError("Question can not be empty")
        return value.strip()


class QueryResponse(BaseModel):
    answer: str

    @field_validator("answer")
    @classmethod
    def text_must_not_be_empty(cls, value: str) -> str:
        """Ensure response is not empty or whitespace-only."""
        if not value.strip():
            raise ValueError("Answer can not be empty")
        return value.strip()    


class UploadRequest(BaseModel):
    text: str

    @field_validator("text")
    @classmethod
    def text_must_not_be_empty(cls, v: str) -> str:
        """Validate that the uploaded text is not empty or consisting only of whitespace."""
        if not v.strip():
            raise ValueError("Text cannot be empty")
        return v.strip()


# Initialize FastAPI application using loaded settings
app = FastAPI(
    title=settings.app_name,
    description="An API to upload documents and query them using LLM and Vector DB",
    version="1.0.0"
)

# Initialize KnowledgeBase component safely
try:
    kb = LocalKnowledgeBase()
    logger.info("✅ LocalKnowledgeBase initialized successfully.")
except Exception as e:
    logger.error(f"❌ Failed to initialize KnowledgeBase: {e}")
    raise e


@app.get("/", tags=["Health Check"])
async def health_check():
    """Check the service health and operational status."""
    return {"status": "online", "service": settings.app_name}


@app.post(
    "/query", 
    response_model=QueryResponse, 
    status_code=status.HTTP_200_OK,
    tags=["AI Engine"],
    summary="Ask a question based on uploaded context"
)
async def ask_question(request: QueryRequest):
    """Retrieve an answer from the LLM using relevant context stored in the vector database."""
    logger.info(f"Incoming query: {request.question}")
    try:
        answer = kb.answer_query(request.question)
        if not answer:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, 
                detail="I couldn't find a relevant answer in the context."
            )
        return {"answer": answer}
    except HTTPException as http_exc:
        raise http_exc
    except Exception as e:
        logger.error(f"Error during query processing: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, 
            detail="An error occurred while processing your request."
        )


@app.post("/upload", tags=["Data Ingestion"])
async def upload_text(request: UploadRequest):
    """Ingest and index a text document into the local vector knowledge base."""
    try:
        kb.add_document(request.text)
        return {"message": "Document added successfully!"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
