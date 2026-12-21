# Data Loading Scripts

This folder contains scripts for loading and managing data in SalesMind AI.

## Scripts

### `load_datasets.py`
Loads product data from CSV files into PostgreSQL with vector embeddings.

**Features:**
- ✅ Automatic vector embedding generation
- ✅ Duplicate detection (safe to re-run)
- ✅ Progress tracking and statistics
- ✅ Error handling and recovery
- ✅ Support for multiple CSV formats

**Usage:**

```bash
# Load all data from CSV files
python scripts/load_datasets.py

# Load with limit (useful for testing)
python scripts/load_datasets.py --limit 10

# Load only first 50 records per CSV
python scripts/load_datasets.py --limit 50
```

**Prerequisites:**
1. PostgreSQL running: `docker-compose up -d postgres`
2. Database migrated: `alembic upgrade head`
3. Environment configured: `.env` file with settings

**What it does:**
1. Reads CSV files from `Datasets/` folder
2. Converts each row to rich text content
3. Generates 384-dimensional embeddings
4. Inserts into PostgreSQL with metadata
5. Skips duplicates automatically
6. Shows detailed progress and statistics

**Supported CSV Files:**
- `products.csv` - General products (id, name, category, brand, price, rating, specs, description, tags)
- `nike_data_2022_09.csv` - Nike products (url, name, sub_title, brand, model, color, price, etc.)

**Example Output:**
```
======================================================================
🚀 SalesMind AI - Data Loader
======================================================================
Started at: 2026-12-21 10:30:00

📦 Loading products.csv...
   Found 100 products
   ✅ [1/100] Loaded: Aurix Aurix Display 32 75Hz
   ✅ [2/100] Loaded: Helix LED TV 65"
   ...

👟 Loading nike_data_2022_09.csv...
   Found 1000 Nike products
   ✅ [1/50] Loaded: Nike Dri-FIT Team...
   ⏭️  [2/50] Skipped (exists): Club América...
   ...

======================================================================
📊 LOADING STATISTICS
======================================================================
✅ Total Loaded: 150
⏭️  Total Skipped: 0
❌ Total Errors: 0
⏱️  Duration: 45.32 seconds
======================================================================
```

## Adding New Data Sources

To load new CSV files with different formats:

1. Add your CSV to `Datasets/` folder
2. Create a parser function in `load_datasets.py`:

```python
def prepare_your_data_document(self, row: pd.Series) -> Dict[str, Any]:
    """Convert your CSV format to Document format"""
    content = f"Product: {row['name']}\n{row['description']}"
    
    return {
        "title": row['name'],
        "content": content,
        "document_type": "your_type",
        "source": "your_file.csv",
        "metadata": {...}
    }
```

3. Add loader method:

```python
async def load_your_csv(self, db):
    """Load your CSV"""
    df = pd.read_csv("Datasets/your_file.csv")
    for idx, row in df.iterrows():
        doc_data = self.prepare_your_data_document(row)
        # ... (follow existing pattern)
```

4. Call in `load_all()`:

```python
async def load_all(self):
    async with AsyncSessionLocal() as db:
        await self.load_products_csv(db)
        await self.load_nike_csv(db)
        await self.load_your_csv(db)  # Add here
```

## Data Persistence

**Where is data stored?**
- PostgreSQL stores data in Docker volume: `postgres_data`
- Volume location: `docker-volumes/postgres-data/` (on your disk)

**Is data persistent?**
- ✅ YES - Data survives container restarts
- ✅ YES - Data survives `docker-compose down`
- ✅ YES - Data survives computer restarts
- ❌ NO - Data is lost if you run `docker-compose down -v` (deletes volumes)

**Re-running the script:**
- Safe to run multiple times
- Automatically skips existing records
- Only loads new data

## Troubleshooting

**Error: "File not found"**
```bash
# Make sure CSV files are in Datasets/ folder
ls Datasets/
```

**Error: "Database connection failed"**
```bash
# Check PostgreSQL is running
docker-compose ps

# Start if needed
docker-compose up -d postgres
```

**Error: "Table does not exist"**
```bash
# Run migrations first
alembic upgrade head
```

**Slow loading:**
```bash
# Use limit for testing
python scripts/load_datasets.py --limit 10

# Then load all once confirmed working
python scripts/load_datasets.py
```

## Performance

**Typical performance:**
- Embedding generation: ~20-30ms per document
- Database insertion: ~10-20ms per document
- Total: ~40-50ms per document
- 100 products: ~5-10 seconds
- 1000 products: ~50-100 seconds

**Optimization tips:**
- Use `--limit` for testing
- Run on SSD for faster database writes
- Ensure PostgreSQL has enough resources
