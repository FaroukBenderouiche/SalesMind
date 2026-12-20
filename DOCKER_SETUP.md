# SalesMind AI - Docker Setup Guide

## 🐳 Using Docker for PostgreSQL + pgvector

This is the **easiest way** to get started! No manual PostgreSQL installation required.

---

## 🚀 Quick Start (Docker)

### Option 1: PostgreSQL Only (Recommended for Development)

Run PostgreSQL in Docker, run your backend locally:

```powershell
# 1. Start PostgreSQL with pgvector
docker-compose up -d postgres

# 2. Wait for database to be ready (check health)
docker-compose ps

# 3. Set up Python environment locally
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 4. Copy Docker environment file
copy .env.docker .env

# 5. Add your xAI API key to .env
notepad .env
# Update: XAI_API_KEY=your_actual_key_here

# 6. Run database migrations
alembic revision --autogenerate -m "Initial schema"
alembic upgrade head

# 7. Start the backend
python app/main.py
```

### Option 2: Everything in Docker

Run both PostgreSQL and backend in Docker:

```powershell
# 1. Copy Docker environment file
copy .env.docker .env

# 2. Edit .env and add your xAI API key
notepad .env

# 3. Uncomment the backend service in docker-compose.yml

# 4. Start all services
docker-compose up -d

# 5. Run migrations inside the container
docker-compose exec backend alembic revision --autogenerate -m "Initial schema"
docker-compose exec backend alembic upgrade head

# 6. Check logs
docker-compose logs -f backend
```

---

## 📋 Docker Commands Reference

### Start Services
```powershell
# Start PostgreSQL only
docker-compose up -d postgres

# Start all services (if backend is uncommented)
docker-compose up -d

# View logs
docker-compose logs -f postgres
docker-compose logs -f backend
```

### Check Status
```powershell
# Check running containers
docker-compose ps

# Check PostgreSQL health
docker-compose exec postgres pg_isready -U salesmind_user -d salesmind_db
```

### Database Access
```powershell
# Connect to PostgreSQL container
docker-compose exec postgres psql -U salesmind_user -d salesmind_db

# In psql shell:
\dt                    # List tables
\d+ documents          # Describe documents table
SELECT extversion FROM pg_extension WHERE extname = 'vector';  # Check pgvector
\q                     # Quit
```

### Stop Services
```powershell
# Stop all services
docker-compose down

# Stop and remove volumes (WARNING: deletes all data!)
docker-compose down -v
```

### Reset Everything
```powershell
# Remove containers, volumes, and start fresh
docker-compose down -v
docker-compose up -d postgres
```

---

## 🔧 Docker Configuration Details

### PostgreSQL Container
- **Image**: `pgvector/pgvector:pg16` (PostgreSQL 16 with pgvector pre-installed)
- **Port**: `5432` (mapped to host)
- **Database**: `salesmind_db`
- **User**: `salesmind_user`
- **Password**: `salesmind_password_2024`
- **Volume**: `postgres_data` (persists data between restarts)

### Connection Strings
When backend runs **locally** (outside Docker):
```env
DATABASE_URL=postgresql+asyncpg://salesmind_user:salesmind_password_2024@localhost:5432/salesmind_db
```

When backend runs **in Docker**:
```env
DATABASE_URL=postgresql+asyncpg://salesmind_user:salesmind_password_2024@postgres:5432/salesmind_db
```

---

## 🎯 Recommended Workflow

**For Development:**
1. ✅ Run PostgreSQL in Docker (`docker-compose up -d postgres`)
2. ✅ Run backend locally with hot reload (`python app/main.py`)
3. ✅ Edit code with your IDE normally
4. ✅ Fast iteration without rebuilding Docker images

**For Production/Testing:**
1. Run everything in Docker
2. Use environment-specific `.env` files
3. Build and deploy containers

---

## 🐛 Troubleshooting

### Port 5432 already in use
```powershell
# Check what's using the port
netstat -ano | findstr :5432

# Either stop local PostgreSQL service:
# Services → PostgreSQL → Stop

# Or change Docker port in docker-compose.yml:
ports:
  - "5433:5432"  # Use 5433 on host instead

# Then update .env:
DATABASE_URL=postgresql+asyncpg://salesmind_user:salesmind_password_2024@localhost:5433/salesmind_db
```

### Container won't start
```powershell
# Check container logs
docker-compose logs postgres

# Remove old volumes and start fresh
docker-compose down -v
docker-compose up -d postgres
```

### pgvector extension not available
```powershell
# Verify the image includes pgvector
docker-compose exec postgres psql -U salesmind_user -d salesmind_db -c "SELECT extversion FROM pg_extension WHERE extname = 'vector';"

# Should return a version number
```

### Can't connect from local backend
```powershell
# Check container is running
docker-compose ps

# Test connection
docker-compose exec postgres pg_isready

# Verify .env uses localhost:5432
```

---

## 📊 Data Persistence

Data is stored in a Docker volume named `postgres_data`:

```powershell
# View volumes
docker volume ls

# Inspect volume
docker volume inspect salesmind_postgres_data

# Backup database
docker-compose exec postgres pg_dump -U salesmind_user salesmind_db > backup.sql

# Restore database
docker-compose exec -T postgres psql -U salesmind_user salesmind_db < backup.sql
```

---

## 🔄 Switching Between Local and Docker PostgreSQL

### From Local to Docker:
1. Export your data: `pg_dump salesmind_db > backup.sql`
2. Stop local PostgreSQL
3. Start Docker: `docker-compose up -d postgres`
4. Import data: `docker-compose exec -T postgres psql -U salesmind_user salesmind_db < backup.sql`
5. Update `.env` to use `localhost:5432`

### From Docker to Local:
1. Export: `docker-compose exec postgres pg_dump -U salesmind_user salesmind_db > backup.sql`
2. Stop Docker: `docker-compose down`
3. Start local PostgreSQL
4. Import: `psql -U salesmind_user salesmind_db < backup.sql`
5. Update `.env` with local credentials

---

## ✅ Verify Docker Setup

```powershell
# 1. Start PostgreSQL
docker-compose up -d postgres

# 2. Wait 10 seconds for initialization

# 3. Check it's healthy
docker-compose ps
# Should show "healthy" status

# 4. Test pgvector
docker-compose exec postgres psql -U salesmind_user -d salesmind_db -c "SELECT extversion FROM pg_extension WHERE extname = 'vector';"

# 5. If all good, proceed with backend setup!
```

---

## 🎓 Docker Compose Service Options

### Current Setup (PostgreSQL Only)
```yaml
services:
  postgres:  # ✅ Enabled by default
```

### Full Stack (Uncomment backend section)
```yaml
services:
  postgres:  # ✅ Enabled
  backend:   # ✅ Uncomment this section in docker-compose.yml
```

---

## 📦 What's Included

- ✅ **pgvector/pgvector:pg16** - Latest PostgreSQL with pgvector
- ✅ **Automatic initialization** - Database created on first run
- ✅ **Health checks** - Ensures database is ready
- ✅ **Data persistence** - Volumes for data storage
- ✅ **Easy cleanup** - Remove everything with one command
- ✅ **Network isolation** - Services communicate securely

---

## 🌟 Benefits of Docker Approach

1. **No Manual Installation** - No PostgreSQL or pgvector installation needed
2. **Consistent Environment** - Same setup on Windows, Mac, Linux
3. **Easy Cleanup** - Remove everything instantly
4. **Multiple Projects** - Run different database versions
5. **Team Collaboration** - Everyone has identical setup
6. **Quick Reset** - Start fresh anytime

---

## Next Steps

1. ✅ Start PostgreSQL: `docker-compose up -d postgres`
2. ✅ Set up Python environment (see README.md)
3. ✅ Run migrations: `alembic upgrade head`
4. ✅ Start backend: `python app/main.py`
5. ✅ Access API docs: http://localhost:8000/docs

Need the old manual setup? See `DATABASE_SETUP.md`
