# SalesMind AI Backend - Quick Start Guide

## 🚀 Complete Setup Instructions

### Step 1: Set Up PostgreSQL

**Choose one option:**

#### Option A: Docker (Recommended - Easiest!) 🐳

No PostgreSQL installation needed!

```powershell
# Start PostgreSQL with pgvector in Docker
docker-compose up -d postgres

# Wait 10 seconds, then verify it's running
docker-compose ps
```

✅ Done! Database is ready. Skip to Step 2.

See `DOCKER_SETUP.md` for detailed Docker instructions.

#### Option B: Manual Installation

1. **Install PostgreSQL 14+**
   - Download from: https://www.postgresql.org/download/windows/
   - During installation, remember your postgres password
   - Default port: 5432

2. **Install pgvector extension**
   - Download latest release: https://github.com/pgvector/pgvector/releases
   - Extract and follow Windows installation instructions

3. **Set Up Database**

Open PowerShell and run:

```powershell
# Connect to PostgreSQL
psql -U postgres

# In psql, run these commands:
CREATE DATABASE salesmind_db;
CREATE USER salesmind_user WITH PASSWORD 'YourSecurePassword123!';
GRANT ALL PRIVILEGES ON DATABASE salesmind_db TO salesmind_user;
\c salesmind_db
CREATE EXTENSION IF NOT EXISTS vector;
GRANT ALL ON SCHEMA public TO salesmind_user;
\q
```

See `DATABASE_SETUP.md` for detailed manual setup.

### Step 2: Set Up Python Environment

```powershell
# Create virtual environment
python -m venv venv

# Activate it
.\venv\Scripts\Activate.ps1

# Upgrade pip
python -m pip install --upgrade pip

# Install dependencies
pip install -r requirements.txt
```

**Note**: Installing torch and sentence-transformers may take 5-10 minutes.

### Step 3: Configure Environment Variables

```powershell
# Copy example environment file
copy .env.example .env

# Edit .env file
notepad .env
```

**Update these values in .env:**

```env
# If using Docker (Option A):
# Already set correctly in .env.docker, just copy it!

# If using manual PostgreSQL (Option B):
# Replace with your actual database password
DATABASE_URL=postgresql+asyncpg://salesmind_user:YourSecurePassword123!@localhost:5432/salesmind_db
DATABASE_URL_SYNC=postgresql://salesmind_user:YourSecurePassword123!@localhost:5432/salesmind_db

# Get your xAI API key from https://console.x.ai/
XAI_API_KEY=your_actual_xai_api_key_here

# Generate a random secret key (or use: python -c "import secrets; print(secrets.token_hex(32))")
SECRET_KEY=your_random_secret_key_here
```

### Step 4: Initialize Database Schema

```powershell
# Generate initial migration
alembic revision --autogenerate -m "Initial schema with pgvector"

# Apply migrations to database
alembic upgrade head
```

### Step 5: Run the Application

```powershell
# Start the FastAPI server
python app/main.py

# Or use uvicorn directly with auto-reload
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at:
- **API**: http://localhost:8000
- **Interactive Docs**: http://localhost:8000/docs
- **Alternative Docs**: http://localhost:8000/redoc

---

## 📋 Testing the API

### 1. Health Check

```powershell
curl http://localhost:8000/health
```

### 2. Create a Document

```powershell
curl -X POST "http://localhost:8000/api/v1/documents/" `
  -H "Content-Type: application/json" `
  -d '{
    "title": "Product Pricing Guide",
    "content": "Our premium plan costs $99/month and includes unlimited users, 24/7 support, and advanced analytics.",
    "document_type": "pricing",
    "source": "pricing_guide_2024.pdf"
  }'
```

### 3. Chat with AI

```powershell
curl -X POST "http://localhost:8000/api/v1/chat/" `
  -H "Content-Type: application/json" `
  -d '{
    "query": "What is the pricing for the premium plan?",
    "team_id": "team_123"
  }'
```

### 4. Search Documents

```powershell
curl -X POST "http://localhost:8000/api/v1/documents/search?query=pricing&top_k=5"
```

---

## 🔧 Troubleshooting

### "Module not found" errors
```powershell
# Make sure virtual environment is activated
.\venv\Scripts\Activate.ps1

# Reinstall dependencies
pip install -r requirements.txt
```

### Database connection errors
```powershell
# Check PostgreSQL is running
pg_isready

# Verify credentials in .env file
# Test connection manually
psql -U salesmind_user -d salesmind_db
```

### pgvector extension not found
```powershell
# Connect as postgres user
psql -U postgres -d salesmind_db

# Try creating extension as superuser
CREATE EXTENSION vector;
```

### Port 8000 already in use
```powershell
# Change port in .env file
PORT=8001

# Or specify when running
uvicorn app.main:app --port 8001
```

---

## 📁 Project Structure

```
SalesMind/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI application entry point
│   ├── config.py            # Configuration management
│   ├── database.py          # Database connection setup
│   ├── models/              # SQLAlchemy models
│   │   ├── __init__.py
│   │   ├── document.py      # Document model with vectors
│   │   └── conversation.py  # Conversation & Message models
│   ├── routers/             # API endpoints
│   │   ├── __init__.py
│   │   ├── chat.py          # Chat endpoints
│   │   └── documents.py     # Document management endpoints
│   └── services/            # Business logic
│       ├── __init__.py
│       ├── embeddings.py    # Embedding generation
│       ├── grok.py          # xAI Grok integration
│       └── rag.py           # RAG pipeline
├── alembic/                 # Database migrations
├── requirements.txt         # Python dependencies
├── .env                     # Environment variables (create this)
├── .env.example            # Example environment file
├── DATABASE_SETUP.md       # Detailed database setup guide
└── README.md               # This file
```

---

## 🎯 Key Features Implemented

✅ **PostgreSQL + pgvector** - Vector database for semantic search  
✅ **FastAPI + SQLAlchemy** - Modern async Python web framework  
✅ **xAI Grok Integration** - LLM for intelligent responses  
✅ **Sentence Transformers** - Local embedding generation  
✅ **RAG Pipeline** - Retrieval-Augmented Generation  
✅ **Document Management** - Upload and search business documents  
✅ **Conversation History** - Store and retrieve chat history  
✅ **Vector Similarity Search** - Find relevant context automatically  

---

## 🔐 Security Notes

- Change `SECRET_KEY` in production
- Use environment-specific `.env` files
- Never commit `.env` to version control
- Use strong database passwords
- Configure CORS properly for production
- Add authentication/authorization before deploying

---

## 📚 Next Steps

1. **Add Authentication**: Implement JWT token authentication
2. **Document Upload**: Add file upload endpoints for PDFs, Word docs
3. **Team Management**: Create team and user management
4. **Analytics**: Track chat metrics and user interactions
5. **Webhooks**: Integrate with Slack, Teams, etc.
6. **Caching**: Add Redis for response caching
7. **Testing**: Add unit and integration tests
8. **Docker**: Containerize the application

---

## 🆘 Get Help

- Check detailed setup: `DATABASE_SETUP.md`
- API Documentation: http://localhost:8000/docs
- PostgreSQL Docs: https://www.postgresql.org/docs/
- pgvector: https://github.com/pgvector/pgvector
- FastAPI: https://fastapi.tiangolo.com/
- xAI Console: https://console.x.ai/

# SalesMind