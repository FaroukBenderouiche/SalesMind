"""Document model for storing business documents with vector embeddings"""
from sqlalchemy import Column, Integer, String, Text, DateTime, Boolean
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.sql import func
from pgvector.sqlalchemy import Vector
from app.database import Base
from app.config import get_settings

settings = get_settings()


class Document(Base):
    """Business document with vector embeddings for RAG"""
    
    __tablename__ = "documents"
    
    id = Column(Integer, primary_key=True, index=True)
    title = Column(String(500), nullable=False, index=True)
    content = Column(Text, nullable=False)
    source = Column(String(200), nullable=True)  # File path, URL, etc.
    document_type = Column(String(50), nullable=True)  # e.g., "product_info", "sales_script", "faq"
    
    # Vector embedding for semantic search
    embedding = Column(Vector(settings.embedding_dimension), nullable=True)
    
    # Additional metadata (product details, pricing, etc.)
    metadata = Column(JSONB, nullable=True)
    
    # Status and timestamps
    is_active = Column(Boolean, default=True, index=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())
    
    def __repr__(self):
        return f"<Document(id={self.id}, title='{self.title}')>"
