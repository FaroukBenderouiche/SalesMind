# SalesMind AI Backend Setup Script
# Run this in PowerShell with: .\setup.ps1

Write-Host "============================================" -ForegroundColor Cyan
Write-Host "   SalesMind AI Backend Setup Script" -ForegroundColor Cyan
Write-Host "============================================" -ForegroundColor Cyan
Write-Host ""

# Check Python installation
Write-Host "Checking Python installation..." -ForegroundColor Yellow
$pythonVersion = python --version 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: Python is not installed or not in PATH" -ForegroundColor Red
    Write-Host "Please install Python 3.9+ from https://www.python.org/downloads/" -ForegroundColor Red
    exit 1
}
Write-Host "✓ Found: $pythonVersion" -ForegroundColor Green

# Check PostgreSQL installation
Write-Host "`nChecking PostgreSQL installation..." -ForegroundColor Yellow
$pgVersion = psql --version 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Host "WARNING: PostgreSQL not found in PATH" -ForegroundColor Yellow
    Write-Host "Make sure PostgreSQL is installed and accessible" -ForegroundColor Yellow
} else {
    Write-Host "✓ Found: $pgVersion" -ForegroundColor Green
}

# Create virtual environment
Write-Host "`nCreating virtual environment..." -ForegroundColor Yellow
if (Test-Path "venv") {
    Write-Host "Virtual environment already exists, skipping..." -ForegroundColor Yellow
} else {
    python -m venv venv
    Write-Host "✓ Virtual environment created" -ForegroundColor Green
}

# Activate virtual environment
Write-Host "`nActivating virtual environment..." -ForegroundColor Yellow
& .\venv\Scripts\Activate.ps1

# Upgrade pip
Write-Host "`nUpgrading pip..." -ForegroundColor Yellow
python -m pip install --upgrade pip --quiet

# Install requirements
Write-Host "`nInstalling dependencies (this may take 5-10 minutes)..." -ForegroundColor Yellow
pip install -r requirements.txt

if ($LASTEXITCODE -eq 0) {
    Write-Host "✓ All dependencies installed successfully" -ForegroundColor Green
} else {
    Write-Host "ERROR: Failed to install dependencies" -ForegroundColor Red
    exit 1
}

# Create .env file if it doesn't exist
Write-Host "`nSetting up environment file..." -ForegroundColor Yellow
if (Test-Path ".env") {
    Write-Host ".env file already exists, skipping..." -ForegroundColor Yellow
} else {
    Copy-Item ".env.example" ".env"
    Write-Host "✓ Created .env file from template" -ForegroundColor Green
    Write-Host "  → Please edit .env and add your credentials!" -ForegroundColor Yellow
}

# Create alembic versions directory
Write-Host "`nSetting up Alembic..." -ForegroundColor Yellow
if (-not (Test-Path "alembic\versions")) {
    New-Item -ItemType Directory -Path "alembic\versions" -Force | Out-Null
}
Write-Host "✓ Alembic directory structure ready" -ForegroundColor Green

Write-Host "`n============================================" -ForegroundColor Cyan
Write-Host "   Setup Complete!" -ForegroundColor Cyan
Write-Host "============================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "Next steps:" -ForegroundColor Yellow
Write-Host ""
Write-Host "OPTION A - Docker (Recommended):" -ForegroundColor Cyan
Write-Host "1. Start PostgreSQL in Docker:" -ForegroundColor White
Write-Host "   docker-compose up -d postgres" -ForegroundColor Gray
Write-Host ""
Write-Host "2. Copy Docker environment file:" -ForegroundColor White
Write-Host "   copy .env.docker .env" -ForegroundColor Gray
Write-Host "   notepad .env  # Add your xAI API key" -ForegroundColor Gray
Write-Host ""
Write-Host "OPTION B - Manual PostgreSQL:" -ForegroundColor Cyan
Write-Host "1. Set up PostgreSQL database manually:" -ForegroundColor White
Write-Host "   psql -U postgres" -ForegroundColor Gray
Write-Host "   CREATE DATABASE salesmind_db;" -ForegroundColor Gray
Write-Host "   CREATE USER salesmind_user WITH PASSWORD 'your_password';" -ForegroundColor Gray
Write-Host "   GRANT ALL PRIVILEGES ON DATABASE salesmind_db TO salesmind_user;" -ForegroundColor Gray
Write-Host "   \c salesmind_db" -ForegroundColor Gray
Write-Host "   CREATE EXTENSION vector;" -ForegroundColor Gray
Write-Host ""
Write-Host "2. Edit .env with your credentials:" -ForegroundColor White
Write-Host "   notepad .env" -ForegroundColor Gray
Write-Host ""
Write-Host "THEN (Both Options):" -ForegroundColor Cyan
Write-Host "3. Initialize database schema:" -ForegroundColor White
Write-Host "   alembic revision --autogenerate -m 'Initial schema'" -ForegroundColor Gray
Write-Host "   alembic upgrade head" -ForegroundColor Gray
Write-Host ""
Write-Host "4. Run the application:" -ForegroundColor White
Write-Host "   python app/main.py" -ForegroundColor Gray
Write-Host ""
Write-Host "For detailed instructions:" -ForegroundColor Cyan
Write-Host "  • Docker setup: DOCKER_SETUP.md" -ForegroundColor White
Write-Host "  • Manual setup: DATABASE_SETUP.md" -ForegroundColor White
Write-Host "  • Quick start: README.md" -ForegroundColor White
Write-Host ""
