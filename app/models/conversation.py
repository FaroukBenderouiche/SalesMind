"""Conversation and message models for team chat history"""
from sqlalchemy import Column, Integer, String, Text, DateTime, ForeignKey, Boolean
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from pgvector.sqlalchemy import Vector
from app.database import Base
from app.config import get_settings

settings = get_settings()


class Conversation(Base):
    """Team conversation/thread"""
    
    __tablename__ = "conversations"
    
    id = Column(Integer, primary_key=True, index=True)
    team_id = Column(String(100), nullable=False, index=True)
    channel_id = Column(String(100), nullable=True, index=True)
    subject = Column(String(500), nullable=True)
    
    # Relationships
    messages = relationship("Message", back_populates="conversation", cascade="all, delete-orphan")
    
    # Metadata
    is_active = Column(Boolean, default=True, index=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())
    
    def __repr__(self):
        return f"<Conversation(id={self.id}, team_id='{self.team_id}')>"


class Message(Base):
    """Individual message in a conversation"""
    
    __tablename__ = "messages"
    
    id = Column(Integer, primary_key=True, index=True)
    conversation_id = Column(Integer, ForeignKey("conversations.id"), nullable=False, index=True)
    
    # Message data
    sender_id = Column(String(100), nullable=False)
    sender_name = Column(String(200), nullable=True)
    content = Column(Text, nullable=False)
    message_type = Column(String(50), default="text")  # text, ai_response, system
    
    # Vector embedding for semantic search
    embedding = Column(Vector(settings.embedding_dimension), nullable=True)
    
    # Relationships
    conversation = relationship("Conversation", back_populates="messages")
    
    # Metadata
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    
    def __repr__(self):
        return f"<Message(id={self.id}, sender='{self.sender_name}')>"
