"""Chat endpoints for AI conversations"""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from pydantic import BaseModel, Field
from typing import List, Optional
import logging

from app.database import get_db
from app.services import get_rag_pipeline
from app.models import Conversation, Message
from app.services.embeddings import get_embedding_service

logger = logging.getLogger(__name__)
router = APIRouter()


class ChatMessage(BaseModel):
    """Chat message schema"""
    role: str = Field(..., description="Message role: user or assistant")
    content: str = Field(..., description="Message content")


class ChatRequest(BaseModel):
    """Chat request schema"""
    query: str = Field(..., description="User query")
    team_id: str = Field(..., description="Team identifier")
    conversation_id: Optional[int] = Field(None, description="Existing conversation ID")
    conversation_history: Optional[List[ChatMessage]] = Field(None, description="Recent conversation history")
    dataset_filter: Optional[str] = Field(None, description="Dataset filter (fashion_boutique_dataset.csv, products.csv, nike_data_2022_09.csv)")
    crag_enabled: bool = Field(False, description="Enable Corrective RAG (CRAG) evaluation and rewrite")


class ChatResponse(BaseModel):
    """Chat response schema"""
    answer: str
    conversation_id: int
    message_id: int
    sources: dict
    metadata: Optional[dict] = None


@router.post("/", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    db: AsyncSession = Depends(get_db)
):
    """
    Main chat endpoint - handles user queries with RAG
    
    1. Retrieves relevant documents from vector store
    2. Searches past conversations for context
    3. Generates response using Grok LLM
    4. Stores the conversation in database
    """
    try:
        # Get or create conversation
        if request.conversation_id:
            conversation = await db.get(Conversation, request.conversation_id)
            if not conversation:
                raise HTTPException(status_code=404, detail="Conversation not found")
        else:
            conversation = Conversation(
                team_id=request.team_id,
                subject=request.query[:100]  # First 100 chars as subject
            )
            db.add(conversation)
            await db.flush()
        
        # Convert conversation history to dict format
        history = None
        if request.conversation_history:
            history = [
                {"role": msg.role, "content": msg.content}
                for msg in request.conversation_history
            ]
        
        # Generate RAG response
        rag_pipeline = get_rag_pipeline()
        result = await rag_pipeline.generate_answer(
            db=db,
            query=request.query,
            team_id=request.team_id,
            conversation_history=history,
            dataset_filter=request.dataset_filter,
            crag_enabled=request.crag_enabled,
            crag_shadow_mode=True,  # Default to shadow mode for safety
        )
        
        # Store user message
        embedding_service = get_embedding_service()
        user_embedding = embedding_service.encode(request.query)
        
        user_message = Message(
            conversation_id=conversation.id,
            sender_id="user",
            sender_name="User",
            content=request.query,
            message_type="text",
            embedding=user_embedding,
        )
        db.add(user_message)
        
        # Store AI response
        ai_embedding = embedding_service.encode(result["answer"])
        
        ai_message = Message(
            conversation_id=conversation.id,
            sender_id="ai",
            sender_name="SalesMind AI",
            content=result["answer"],
            message_type="ai_response",
            embedding=ai_embedding,
        )
        db.add(ai_message)
        
        await db.commit()
        await db.refresh(ai_message)
        
        return ChatResponse(
            answer=result["answer"],
            conversation_id=conversation.id,
            message_id=ai_message.id,
            sources=result["sources"],
            metadata=result.get("metadata"),
        )
        
    except Exception as e:
        logger.error(f"Error processing chat request: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/conversations/{team_id}")
async def get_conversations(
    team_id: str,
    skip: int = 0,
    limit: int = 20,
    db: AsyncSession = Depends(get_db)
):
    """Get all conversations for a team"""
    from sqlalchemy import select
    
    stmt = select(Conversation).where(
        Conversation.team_id == team_id,
        Conversation.is_active == True
    ).order_by(
        Conversation.updated_at.desc()
    ).offset(skip).limit(limit)
    
    result = await db.execute(stmt)
    conversations = result.scalars().all()
    
    return {"conversations": conversations}


@router.get("/conversations/{conversation_id}/messages")
async def get_conversation_messages(
    conversation_id: int,
    db: AsyncSession = Depends(get_db)
):
    """Get all messages in a conversation"""
    from sqlalchemy import select
    
    conversation = await db.get(Conversation, conversation_id)
    if not conversation:
        raise HTTPException(status_code=404, detail="Conversation not found")
    
    stmt = select(Message).where(
        Message.conversation_id == conversation_id
    ).order_by(Message.created_at.asc())
    
    result = await db.execute(stmt)
    messages = result.scalars().all()
    
    return {"messages": messages}
