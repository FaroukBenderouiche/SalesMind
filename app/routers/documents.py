"""Document management endpoints"""
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from pydantic import BaseModel, Field
from typing import Optional
import logging

from app.database import get_db
from app.models import Document
from app.services.embeddings import get_embedding_service

logger = logging.getLogger(__name__)
router = APIRouter()


class DocumentCreate(BaseModel):
    """Document creation schema"""
    title: str = Field(..., description="Document title")
    content: str = Field(..., description="Document content")
    source: Optional[str] = Field(None, description="Document source")
    document_type: Optional[str] = Field(None, description="Document type")


class DocumentResponse(BaseModel):
    """Document response schema"""
    id: int
    title: str
    content: str
    source: Optional[str]
    document_type: Optional[str]
    is_active: bool
    
    class Config:
        from_attributes = True


@router.post("/", response_model=DocumentResponse)
async def create_document(
    document: DocumentCreate,
    db: AsyncSession = Depends(get_db)
):
    """
    Create a new document with vector embedding
    
    This endpoint:
    1. Creates the document record
    2. Generates vector embedding for the content
    3. Stores both in the database for RAG retrieval
    """
    try:
        # Generate embedding
        embedding_service = get_embedding_service()
        embedding = embedding_service.encode(document.content)
        
        # Create document
        db_document = Document(
            title=document.title,
            content=document.content,
            source=document.source,
            document_type=document.document_type,
            embedding=embedding,
        )
        
        db.add(db_document)
        await db.commit()
        await db.refresh(db_document)
        
        logger.info(f"Created document: {db_document.id} - {db_document.title}")
        return db_document
        
    except Exception as e:
        logger.error(f"Error creating document: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/{document_id}", response_model=DocumentResponse)
async def get_document(
    document_id: int,
    db: AsyncSession = Depends(get_db)
):
    """Get a specific document by ID"""
    document = await db.get(Document, document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")
    return document


@router.get("/", response_model=list[DocumentResponse])
async def list_documents(
    skip: int = 0,
    limit: int = 50,
    document_type: Optional[str] = None,
    db: AsyncSession = Depends(get_db)
):
    """List all documents with optional filtering"""
    stmt = select(Document).where(Document.is_active == True)
    
    if document_type:
        stmt = stmt.where(Document.document_type == document_type)
    
    stmt = stmt.order_by(Document.created_at.desc()).offset(skip).limit(limit)
    
    result = await db.execute(stmt)
    documents = result.scalars().all()
    
    return documents


@router.put("/{document_id}", response_model=DocumentResponse)
async def update_document(
    document_id: int,
    document: DocumentCreate,
    db: AsyncSession = Depends(get_db)
):
    """Update a document and regenerate its embedding"""
    db_document = await db.get(Document, document_id)
    if not db_document:
        raise HTTPException(status_code=404, detail="Document not found")
    
    try:
        # Update fields
        db_document.title = document.title
        db_document.content = document.content
        db_document.source = document.source
        db_document.document_type = document.document_type
        
        # Regenerate embedding
        embedding_service = get_embedding_service()
        db_document.embedding = embedding_service.encode(document.content)
        
        await db.commit()
        await db.refresh(db_document)
        
        logger.info(f"Updated document: {db_document.id}")
        return db_document
        
    except Exception as e:
        logger.error(f"Error updating document: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/{document_id}")
async def delete_document(
    document_id: int,
    db: AsyncSession = Depends(get_db)
):
    """Soft delete a document"""
    document = await db.get(Document, document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")
    
    document.is_active = False
    await db.commit()
    
    logger.info(f"Deleted document: {document_id}")
    return {"message": "Document deleted successfully"}


@router.post("/search")
async def search_documents(
    query: str,
    top_k: int = 5,
    db: AsyncSession = Depends(get_db)
):
    """Search documents using semantic similarity"""
    try:
        embedding_service = get_embedding_service()
        query_embedding = embedding_service.encode(query)
        
        stmt = select(
            Document,
            Document.embedding.cosine_distance(query_embedding).label("distance")
        ).where(
            Document.is_active == True,
            Document.embedding.isnot(None)
        ).order_by(
            "distance"
        ).limit(top_k)
        
        result = await db.execute(stmt)
        documents = result.all()
        
        return {
            "results": [
                {
                    "document": {
                        "id": doc.id,
                        "title": doc.title,
                        "content": doc.content[:200] + "...",
                        "document_type": doc.document_type,
                    },
                    "similarity": 1 - distance,
                }
                for doc, distance in documents
            ]
        }
        
    except Exception as e:
        logger.error(f"Error searching documents: {e}")
        raise HTTPException(status_code=500, detail=str(e))
