"""RAG (Retrieval-Augmented Generation) pipeline"""
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func
from typing import List, Dict, Tuple
import logging

from app.models import Document, Message
from app.services.embeddings import get_embedding_service
from app.services.grok import get_groq_service

logger = logging.getLogger(__name__)


class RAGPipeline:
    """Pipeline for retrieving relevant context and generating responses"""
    
    def __init__(self):
        self.embedding_service = get_embedding_service()
        self.groq_service = get_groq_service()
    
    async def search_documents(
        self,
        db: AsyncSession,
        query: str,
        top_k: int = 5,
        similarity_threshold: float = 0.3,
        dataset_filter: str = None,
    ) -> List[Tuple[Document, float]]:
        """Search for relevant documents using vector similarity"""
        
        # Generate query embedding
        query_embedding = self.embedding_service.encode(query)
        
        # Build where clause
        where_conditions = [
            Document.is_active == True,
            Document.embedding.isnot(None)
        ]
        
        # Add dataset filter if specified
        if dataset_filter:
            where_conditions.append(Document.source == dataset_filter)
        
        # Perform vector similarity search
        stmt = select(
            Document,
            Document.embedding.cosine_distance(query_embedding).label("distance")
        ).where(
            *where_conditions
        ).order_by(
            "distance"
        ).limit(top_k)
        
        result = await db.execute(stmt)
        documents = result.all()
        
        # Filter by similarity threshold (1 - distance = similarity)
        filtered_docs = [
            (doc, 1 - distance) 
            for doc, distance in documents 
            if (1 - distance) >= similarity_threshold
        ]
        
        logger.info(f"Found {len(filtered_docs)} relevant documents for query")
        return filtered_docs
    
    async def search_messages(
        self,
        db: AsyncSession,
        query: str,
        team_id: str,
        top_k: int = 5,
    ) -> List[Tuple[Message, float]]:
        """Search for relevant past messages"""
        
        # Generate query embedding
        query_embedding = self.embedding_service.encode(query)
        
        # Join with conversations to filter by team
        from app.models.conversation import Conversation
        
        stmt = select(
            Message,
            Message.embedding.cosine_distance(query_embedding).label("distance")
        ).join(
            Conversation,
            Message.conversation_id == Conversation.id
        ).where(
            Conversation.team_id == team_id,
            Conversation.is_active == True,
            Message.embedding.isnot(None)
        ).order_by(
            "distance"
        ).limit(top_k)
        
        result = await db.execute(stmt)
        messages = result.all()
        
        return [(msg, 1 - distance) for msg, distance in messages]
    
    def build_context(
        self,
        documents: List[Tuple[Document, float]],
        messages: List[Tuple[Message, float]] = None,
    ) -> str:
        """Build context string from retrieved documents and messages"""
        
        context_parts = []
        
        # Add document context
        if documents:
            context_parts.append("=== Relevant Company Documents ===")
            for doc, similarity in documents:
                context_parts.append(f"\n[{doc.document_type or 'Document'}] {doc.title} (relevance: {similarity:.2f})")
                context_parts.append(f"{doc.content[:500]}...")  # First 500 chars
        
        # Add message context
        if messages:
            context_parts.append("\n\n=== Relevant Past Conversations ===")
            for msg, similarity in messages:
                context_parts.append(f"\n{msg.sender_name}: {msg.content[:200]}...")
        
        return "\n".join(context_parts)
    
    async def generate_answer(
        self,
        db: AsyncSession,
        query: str,
        team_id: str,
        conversation_history: List[Dict[str, str]] = None,
        dataset_filter: str = None,
    ) -> Dict[str, any]:
        """Full RAG pipeline: retrieve context and generate answer"""
        
        # Search for relevant documents
        documents = await self.search_documents(db, query, dataset_filter=dataset_filter)
        
        # Search for relevant past messages
        messages = await self.search_messages(db, query, team_id)
        
        # Build context
        context = self.build_context(documents, messages)
        
        # Generate response using Groq
        response = await self.groq_service.generate_sales_response(
            query=query,
            context=context,
            conversation_history=conversation_history,
            dataset_name=dataset_filter,
        )
        
        return {
            "answer": response,
            "sources": {
                "documents": [
                    {"id": doc.id, "title": doc.title, "similarity": sim}
                    for doc, sim in documents
                ],
                "messages": [
                    {"id": msg.id, "sender": msg.sender_name, "similarity": sim}
                    for msg, sim in messages
                ]
            }
        }


# Global RAG pipeline instance
_rag_pipeline = None


def get_rag_pipeline() -> RAGPipeline:
    """Get or create RAG pipeline instance"""
    global _rag_pipeline
    if _rag_pipeline is None:
        _rag_pipeline = RAGPipeline()
    return _rag_pipeline
