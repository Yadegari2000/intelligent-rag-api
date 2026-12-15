# 🧠 Intelligent RAG-based API Service

An advanced, production-ready API built to provide context-aware answers using Large Language Models (LLMs) and Vector Databases.

## 🌟 Overview
This project implements a **Retrieval-Augmented Generation (RAG)** pipeline. It allows users to upload text data, which is then chunked, embedded, and stored in a vector database (**ChromaDB**). Users can then query this data via a RESTful API, receiving accurate answers based solely on the provided context.

## 🚀 Key Features (In Progress)
- [x] **Text Ingestion:** Intelligent text chunking and processing.
- [x] **Idempotent Storage:** Uses MD5 hashing to prevent duplicate data in the vector store.
- [x] **Vector Search:** Fast and accurate similarity search using ChromaDB.
- [x] **API Layer:** Robust and scalable REST API built with FastAPI.
- [ ] **Automated Testing:** Comprehensive unit and integration tests (Coming Soon).
- [ ] **Containerization:** Docker support for easy deployment (Coming Soon).

## 🛠️ Tech Stack
- **Language:** Python 3.12
- **LLM Framework:** Ollama
- **Vector Database:** ChromaDB
- **API Framework:** FastAPI
- **Data Validation:** Pydantic

## ⚙️ Installation & Setup (Local)

1. **Clone the repository:**
```bash
    git clone [https://github.com/Yadegari2000]
    cd [intelligent-rag-api]
```

2.Create and activate virtual environment:
```bash
    python -m venv venv
    source venv/bin/activate
```

3.Install dependencies:
```bash
    pip install -r requirements.txt
```   

4.Run the server:
```bash
    uvicorn src.main:app --reload
``` 


   
