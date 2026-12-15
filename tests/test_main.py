from fastapi.testclient import TestClient
from src.main import app

# Create a test client for the FastAPI app
client = TestClient(app)


def test_health_check():
    """Test the root health check endpoint returns online status."""
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {
        "status": "online",
        "service": "Intelligent RAG API"
    }


def test_upload_empty_text_validation():
    """Test that uploading empty text returns a 422 Unprocessable Entity error via Pydantic validation."""
    response = client.post("/upload", json={"text": "   "})
    assert response.status_code == 422
    assert "Text cannot be empty" in str(response.json())


def test_upload_valid_text_success():
    """Test that uploading valid text payload via JSON succeeds with 200 OK."""
    response = client.post("/upload", json={"text": "این یک متن تستی برای پایگاه دانش است."})
    assert response.status_code == 200
    assert response.json() == {"message": "Document added successfully!"}


def test_query_endpoint_success():
    # 1. آپلود سند حاوی کد
    upload_res = client.post("/upload", json={"text": "The secret code is 98765. Python is great."})
    assert upload_res.status_code == 200

    # 2. ارسال سوال
    response = client.post("/query", json={"question": "What is the secret code?"})
    assert response.status_code == 200
    
    data = response.json()
    assert "98765" in data["answer"]
