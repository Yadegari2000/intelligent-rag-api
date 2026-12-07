import logging
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel
from knowledge import LocalKnowledgeBase
from fastapi import Form

# Configure logging for production-grade observability
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Pydantic Schemas for request/response validation
class QueryRequest(BaseModel):
    question: str

class UploadRequest(BaseModel):
    text: str



class QueryResponse(BaseModel):
    answer: str

# Initialize FastAPI application
app = FastAPI(
    title="Intelligent RAG API",
    description="An API to upload documents and query them using LLM and Vector DB",
    version="1.0.0"
)

# Initialize KnowledgeBase
try:
    kb = LocalKnowledgeBase()
    logger.info("✅ LocalKnowledgeBase initialized successfully.")
except Exception as e:
    logger.error(f"❌ Failed to initialize KnowledgeBase: {e}")
    raise e

@app.get("/", tags=["Health Check"])
async def health_check():
    """Check the service health status"""
    return {"status": "online", "service": "Intelligent RAG API"}

@app.post(
    "/query", 
    response_model=QueryResponse, 
    status_code=status.HTTP_200_OK,
    tags=["AI Engine"],
    summary="Ask a question based on uploaded context"
)
async def ask_question(request: QueryRequest):
    """
    Retrieve an answer from the LLM using the relevant context stored in the vector database.
    """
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
async def upload_text(text: str = Form(...)): 
    if not text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    
    try:
        kb.add_document(text)
        return {"message": "Document added successfully!"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))