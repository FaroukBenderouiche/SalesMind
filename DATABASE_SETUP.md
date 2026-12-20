# SalesMind AI - Database Setup Guide

## Prerequisites

1. **Install PostgreSQL** (version 14 or higher recommended)
   - **Windows**: Download from https://www.postgresql.org/download/windows/
   - **Mac**: `brew install postgresql@14`
   - **Linux**: `sudo apt-get install postgresql postgresql-contrib`

2. **Install pgvector extension**
   - **Windows**: Download from https://github.com/pgvector/pgvector/releases
   - **Mac**: `brew install pgvector`
   - **Linux**: Follow instructions at https://github.com/pgvector/pgvector#installation

## Database Setup Steps

### 1. Start PostgreSQL Service

**Windows:**
```bash
# PostgreSQL should start automatically, or use Services app
# Or from command line:
pg_ctl -D "C:\Program Files\PostgreSQL\14\data" start
```

**Mac/Linux:**
```bash
# Mac
brew services start postgresql@14

# Linux
sudo systemctl start postgresql
sudo systemctl enable postgresql
```

### 2. Create Database and User

Open PostgreSQL command line:

**Windows:**
```bash
psql -U postgres
```

**Mac/Linux:**
```bash
sudo -u postgres psql
```

Then run these SQL commands:

```sql
-- Create database
CREATE DATABASE salesmind_db;

-- Create user
CREATE USER salesmind_user WITH PASSWORD 'your_secure_password_here';

-- Grant privileges
GRANT ALL PRIVILEGES ON DATABASE salesmind_db TO salesmind_user;

-- Connect to the database
\c salesmind_db

-- Enable pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- Grant schema privileges
GRANT ALL ON SCHEMA public TO salesmind_user;

-- Exit
\q
```

### 3. Verify pgvector Installation

```bash
psql -U salesmind_user -d salesmind_db -c "SELECT extversion FROM pg_extension WHERE extname = 'vector';"
```

You should see the version number if pgvector is installed correctly.

### 4. Configure Environment Variables

Copy the example environment file:

```bash
copy .env.example .env
```

Edit `.env` and update:
- `DATABASE_URL`: Replace `your_password_here` with your actual password
- `XAI_API_KEY`: Add your xAI API key from https://console.x.ai/
- `SECRET_KEY`: Generate a random secret key

### 5. Install Python Dependencies

**Create virtual environment:**
```bash
python -m venv venv

# Activate it
# Windows:
venv\Scripts\activate

# Mac/Linux:
source venv/bin/activate
```

**Install requirements:**
```bash
pip install -r requirements.txt
```

### 6. Initialize Database Schema

After setting up the backend code, run:

```bash
# Create migration
alembic revision --autogenerate -m "Initial schema"

# Apply migrations
alembic upgrade head
```

## Troubleshooting

### pgvector not found
If you get an error about pgvector extension:
1. Make sure pgvector is installed on your system
2. Restart PostgreSQL service
3. Try creating the extension as superuser (postgres)

### Connection refused
- Check if PostgreSQL is running: `pg_isready`
- Verify port 5432 is not blocked by firewall
- Check pg_hba.conf allows local connections

### Permission denied
- Ensure salesmind_user has proper privileges
- Run the GRANT commands from the setup section

## Quick Start for Development

**All-in-one setup script (Windows PowerShell):**
```powershell
# Create and activate virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt

# Copy environment file
copy .env.example .env

# Edit .env with your credentials
notepad .env

# Note: Run the SQL commands manually in psql first!
```

## Database Connection String Format

```
postgresql+asyncpg://username:password@host:port/database_name
```

Example:
```
postgresql+asyncpg://salesmind_user:mypassword@localhost:5432/salesmind_db
```

## Next Steps

1. Set up the database models in `app/models/`
2. Configure Alembic for migrations
3. Create the FastAPI application structure
4. Implement RAG pipeline with pgvector
5. Integrate xAI Grok for LLM responses
