"""
SalesMind AI - Data Loader Script
==================================
Loads product data from CSV files into PostgreSQL with vector embeddings.

This script:
- Reads CSV files from the Datasets/ folder
- Generates vector embeddings using Sentence Transformers
- Inserts data into PostgreSQL with duplicate detection
- Provides detailed progress tracking and statistics

Usage:
    python scripts/load_datasets.py

Requirements:
    - PostgreSQL running (via docker-compose)
    - Database migrations applied (alembic upgrade head)
    - Python dependencies installed (requirements.txt)
"""

import asyncio
import pandas as pd
import sys
import os
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime
from sqlalchemy import select
from dotenv import load_dotenv

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Load .env file from project root
env_path = PROJECT_ROOT / ".env"
load_dotenv(dotenv_path=env_path)
print(f"Loading environment from: {env_path}")
print(f".env file exists: {env_path.exists()}")

from app.database import AsyncSessionLocal, init_db
from app.models import Document
from app.services import get_embedding_service

# Configure paths
DATASETS_DIR = PROJECT_ROOT / "Datasets"
CSV_FILES = {
    "products": DATASETS_DIR / "products.csv",
    "nike": DATASETS_DIR / "nike_data_2022_09.csv",
    "test_queries": DATASETS_DIR / "test_queries.csv",
}


class DataLoader:
    """Load CSV data into PostgreSQL with vector embeddings"""
    
    def __init__(self, limit: Optional[int] = None):
        """
        Initialize data loader
        
        Args:
            limit: Optional limit for number of records to load (None = all)
        """
        self.embedding_service = get_embedding_service()
        self.limit = limit
        self.stats = {
            "products": {"loaded": 0, "skipped": 0, "errors": 0},
            "nike": {"loaded": 0, "skipped": 0, "errors": 0},
            "total": {"loaded": 0, "skipped": 0, "errors": 0}
        }
        self.start_time = None
    
    def prepare_product_document(self, row: pd.Series) -> Dict[str, Any]:
        """
        Convert products.csv row to Document format
        
        CSV columns: id, name, category, brand, price, rating, specs, description, tags
        
        Args:
            row: Pandas Series with product data
            
        Returns:
            Dictionary with document data ready for database insertion
        """
        # Build rich content for embedding (improves search quality)
        content_parts = [
            f"Product: {row['name']}",
            f"Brand: {row['brand']}",
            f"Category: {row['category']}",
            f"Price: ${row['price']}",
        ]
        
        if pd.notna(row['rating']):
            content_parts.append(f"Rating: {row['rating']}/5 stars")
        
        if pd.notna(row['specs']):
            content_parts.append(f"Specifications: {row['specs']}")
        
        if pd.notna(row['description']):
            content_parts.append(f"Description: {row['description']}")
        
        if pd.notna(row['tags']):
            content_parts.append(f"Tags: {row['tags']}")
        
        content = "\n".join(content_parts)
        
        return {
            "title": f"{row['brand']} {row['name']}",
            "content": content,
            "document_type": "product",
            "source": "products.csv",
            "metadata": {
                "product_id": str(row['id']),
                "category": row['category'],
                "brand": row['brand'],
                "price": float(row['price']),
                "rating": float(row['rating']) if pd.notna(row['rating']) else None,
                "specs": row['specs'] if pd.notna(row['specs']) else None,
                "tags": row['tags'] if pd.notna(row['tags']) else None,
            }
        }
    
    def prepare_nike_document(self, row: pd.Series) -> Dict[str, Any]:
        """
        Convert nike_data_2022_09.csv row to Document format
        
        CSV columns: url, name, sub_title, brand, model, color, price, currency,
                     availability, description, raw_description, avg_rating, 
                     review_count, images, available_sizes, uniq_id, scraped_at
        
        Args:
            row: Pandas Series with Nike product data
            
        Returns:
            Dictionary with document data ready for database insertion
        """
        # Build rich content for embedding
        content_parts = [
            f"Product: {row['name']}",
        ]
        
        if pd.notna(row['sub_title']):
            content_parts.append(f"Type: {row['sub_title']}")
        
        content_parts.append(f"Brand: {row['brand']}")
        
        if pd.notna(row['color']):
            content_parts.append(f"Color: {row['color']}")
        
        if pd.notna(row['price']) and pd.notna(row['currency']):
            content_parts.append(f"Price: {row['price']} {row['currency']}")
        
        if pd.notna(row['availability']):
            content_parts.append(f"Availability: {row['availability']}")
        
        if pd.notna(row['description']):
            # Truncate long descriptions
            desc = row['description'][:1000] if len(str(row['description'])) > 1000 else row['description']
            content_parts.append(f"Description: {desc}")
        
        if pd.notna(row['available_sizes']):
            content_parts.append(f"Available Sizes: {row['available_sizes']}")
        
        if pd.notna(row['avg_rating']):
            content_parts.append(f"Rating: {row['avg_rating']}/5")
        
        if pd.notna(row['review_count']) and row['review_count'] > 0:
            content_parts.append(f"Reviews: {row['review_count']} customer reviews")
        
        content = "\n".join(content_parts)
        
        return {
            "title": row['name'],
            "content": content,
            "document_type": "nike_product",
            "source": "nike_data_2022_09.csv",
            "metadata": {
                "url": row['url'] if pd.notna(row['url']) else None,
                "sub_title": row['sub_title'] if pd.notna(row['sub_title']) else None,
                "brand": row['brand'],
                "model": str(row['model']) if pd.notna(row['model']) else None,
                "color": row['color'] if pd.notna(row['color']) else None,
                "price": float(row['price']) if pd.notna(row['price']) else None,
                "currency": row['currency'] if pd.notna(row['currency']) else None,
                "availability": row['availability'] if pd.notna(row['availability']) else None,
                "avg_rating": float(row['avg_rating']) if pd.notna(row['avg_rating']) else None,
                "review_count": int(row['review_count']) if pd.notna(row['review_count']) else None,
                "available_sizes": row['available_sizes'] if pd.notna(row['available_sizes']) else None,
                "uniq_id": row['uniq_id'] if pd.notna(row['uniq_id']) else None,
            }
        }
    
    async def load_products_csv(self, db):
        """Load products.csv into database"""
        csv_path = CSV_FILES["products"]
        
        if not csv_path.exists():
            print(f"❌ File not found: {csv_path}")
            return
        
        print(f"\n📦 Loading {csv_path.name}...")
        
        # Read CSV
        df = pd.read_csv(csv_path)
        total_rows = len(df)
        print(f"   Found {total_rows} products")
        
        # Apply limit if specified
        if self.limit:
            df = df.head(self.limit)
            print(f"   Limiting to first {self.limit} products")
        
        # Process each row
        for idx, row in df.iterrows():
            try:
                # Prepare document data
                doc_data = self.prepare_product_document(row)
                
                # Check if already exists (by title and source)
                stmt = select(Document).where(
                    Document.title == doc_data["title"],
                    Document.source == "products.csv"
                )
                result = await db.execute(stmt)
                existing = result.scalar_one_or_none()
                
                if existing:
                    self.stats["products"]["skipped"] += 1
                    print(f"   ⏭️  [{idx+1}/{len(df)}] Skipped (exists): {doc_data['title']}")
                    continue
                
                # Generate embedding
                print(f"   🔄 [{idx+1}/{len(df)}] Generating embedding for: {doc_data['title'][:60]}...")
                embedding = self.embedding_service.encode(doc_data["content"])
                
                # Create document
                document = Document(
                    title=doc_data["title"],
                    content=doc_data["content"],
                    document_type=doc_data["document_type"],
                    source=doc_data["source"],
                    embedding=embedding,
                    metadata=doc_data["metadata"],
                    is_active=True
                )
                
                db.add(document)
                await db.commit()
                
                self.stats["products"]["loaded"] += 1
                print(f"   ✅ [{idx+1}/{len(df)}] Loaded: {doc_data['title']}")
                
            except Exception as e:
                self.stats["products"]["errors"] += 1
                print(f"   ❌ [{idx+1}/{len(df)}] Error on row {idx}: {str(e)[:100]}")
                await db.rollback()
                continue
        
        print(f"   ✓ Finished loading products.csv")
    
    async def load_nike_csv(self, db):
        """Load nike_data_2022_09.csv into database"""
        csv_path = CSV_FILES["nike"]
        
        if not csv_path.exists():
            print(f"❌ File not found: {csv_path}")
            return
        
        print(f"\n👟 Loading {csv_path.name}...")
        
        # Read CSV
        df = pd.read_csv(csv_path)
        total_rows = len(df)
        print(f"   Found {total_rows} Nike products")
        
        # Apply limit if specified
        if self.limit:
            df = df.head(self.limit)
            print(f"   Limiting to first {self.limit} Nike products")
        
        # Process each row
        for idx, row in df.iterrows():
            try:
                # Prepare document data
                doc_data = self.prepare_nike_document(row)
                
                # Check if already exists (by uniq_id if available)
                if pd.notna(row.get('uniq_id')):
                    stmt = select(Document).where(
                        Document.metadata['uniq_id'].astext == str(row['uniq_id'])
                    )
                    result = await db.execute(stmt)
                    existing = result.scalar_one_or_none()
                    
                    if existing:
                        self.stats["nike"]["skipped"] += 1
                        print(f"   ⏭️  [{idx+1}/{len(df)}] Skipped (exists): {doc_data['title'][:50]}...")
                        continue
                
                # Generate embedding
                print(f"   🔄 [{idx+1}/{len(df)}] Generating embedding for: {doc_data['title'][:60]}...")
                embedding = self.embedding_service.encode(doc_data["content"])
                
                # Create document
                document = Document(
                    title=doc_data["title"],
                    content=doc_data["content"],
                    document_type=doc_data["document_type"],
                    source=doc_data["source"],
                    embedding=embedding,
                    metadata=doc_data["metadata"],
                    is_active=True
                )
                
                db.add(document)
                await db.commit()
                
                self.stats["nike"]["loaded"] += 1
                print(f"   ✅ [{idx+1}/{len(df)}] Loaded: {doc_data['title'][:50]}...")
                
            except Exception as e:
                self.stats["nike"]["errors"] += 1
                print(f"   ❌ [{idx+1}/{len(df)}] Error on row {idx}: {str(e)[:100]}")
                await db.rollback()
                continue
        
        print(f"   ✓ Finished loading Nike products")
    
    async def load_all(self):
        """Load all datasets"""
        self.start_time = datetime.now()
        
        print("=" * 70)
        print("🚀 SalesMind AI - Data Loader")
        print("=" * 70)
        print(f"Started at: {self.start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        
        if self.limit:
            print(f"⚠️  Limit mode: Loading max {self.limit} records per CSV")
        
        print("\nInitializing database connection...")
        
        # Initialize database
        await init_db()
        print("✓ Database connection established")
        
        # Create session
        async with AsyncSessionLocal() as db:
            # Load products.csv
            await self.load_products_csv(db)
            
            # Load Nike data (commented out - only loading products.csv)
            # await self.load_nike_csv(db)
        
        # Print statistics
        self.print_stats()
    
    def print_stats(self):
        """Print loading statistics"""
        end_time = datetime.now()
        duration = (end_time - self.start_time).total_seconds()
        
        print("\n" + "=" * 70)
        print("📊 LOADING STATISTICS")
        print("=" * 70)
        
        total_loaded = self.stats["products"]["loaded"] + self.stats["nike"]["loaded"]
        total_skipped = self.stats["products"]["skipped"] + self.stats["nike"]["skipped"]
        total_errors = self.stats["products"]["errors"] + self.stats["nike"]["errors"]
        
        print(f"\n📦 Products CSV (products.csv):")
        print(f"   ✅ Loaded:  {self.stats['products']['loaded']}")
        print(f"   ⏭️  Skipped: {self.stats['products']['skipped']}")
        print(f"   ❌ Errors:  {self.stats['products']['errors']}")
        
        print(f"\n👟 Nike Products CSV (nike_data_2022_09.csv):")
        print(f"   ✅ Loaded:  {self.stats['nike']['loaded']}")
        print(f"   ⏭️  Skipped: {self.stats['nike']['skipped']}")
        print(f"   ❌ Errors:  {self.stats['nike']['errors']}")
        
        print(f"\n📈 TOTALS:")
        print(f"   ✅ Total Loaded:  {total_loaded}")
        print(f"   ⏭️  Total Skipped: {total_skipped}")
        print(f"   ❌ Total Errors:  {total_errors}")
        
        print(f"\n⏱️  PERFORMANCE:")
        print(f"   Duration: {duration:.2f} seconds")
        if total_loaded > 0:
            print(f"   Average: {duration/total_loaded:.2f} seconds per document")
        
        print(f"\nCompleted at: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 70)
        
        if total_errors > 0:
            print("⚠️  Warning: Some records failed to load. Check errors above.")
        elif total_loaded == 0 and total_skipped > 0:
            print("ℹ️  All records already exist in database (no new data loaded).")
        else:
            print("✅ Data loading completed successfully!")
        
        print("=" * 70)


async def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Load product data from CSV files into PostgreSQL with vector embeddings"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of records to load per CSV (default: load all)"
    )
    
    args = parser.parse_args()
    
    # Create loader and run
    loader = DataLoader(limit=args.limit)
    await loader.load_all()


if __name__ == "__main__":
    # Run the loader
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n\n⚠️  Loading interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ Fatal error: {e}")
        sys.exit(1)
