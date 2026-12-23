"""RAG (Retrieval-Augmented Generation) pipeline with CRAG support"""
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func
from typing import List, Dict, Tuple, Optional
import logging
import time

from app.models import Document, Message
from app.services.embeddings import get_embedding_service
from app.services.grok import get_groq_service
from app.services.crag_evaluator import get_crag_evaluator, EvaluationResult
from app.services.query_rewriter import get_query_rewriter
from app.services.web_search import get_web_search_fallback, WebDocument

logger = logging.getLogger(__name__)


class RAGPipeline:
    """Pipeline for retrieving relevant context and generating responses"""
    
    def __init__(self):
        self.embedding_service = get_embedding_service()
        self.groq_service = get_groq_service()
        # CRAG components (lazy-loaded)
        self._crag_evaluator = None
        self._query_rewriter = None
        self._web_search_fallback = None
    
    @property
    def crag_evaluator(self):
        if self._crag_evaluator is None:
            self._crag_evaluator = get_crag_evaluator()
        return self._crag_evaluator
    
    @property
    def query_rewriter(self):
        if self._query_rewriter is None:
            self._query_rewriter = get_query_rewriter()
        return self._query_rewriter
    
    @property
    def web_search_fallback(self):
        if self._web_search_fallback is None:
            self._web_search_fallback = get_web_search_fallback()
        return self._web_search_fallback
    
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
        crag_enabled: bool = False,
        crag_shadow_mode: bool = True,
    ) -> Dict[str, any]:
        """Full RAG pipeline with optional CRAG (Corrective RAG)"""
        
        start_time = time.time()
        crag_log = {
            "enabled": crag_enabled,
            "shadow_mode": crag_shadow_mode,
            "dataset": dataset_filter,
            "score": None,
            "status": None,
            "rewrite_triggered": False,
            "web_fallback_used": False,
        }
        
        # ============================================
        # INITIAL RETRIEVAL
        # ============================================
        documents = await self.search_documents(db, query, dataset_filter=dataset_filter)
        original_documents = list(documents)  # Keep for shadow mode
        
        # Search for relevant past messages (always done)
        messages = await self.search_messages(db, query, team_id)
        
        # ============================================
        # CRAG EVALUATION & CORRECTION (if enabled)
        # ============================================
        if crag_enabled and documents:
            try:
                # Evaluate relevance
                eval_result: EvaluationResult = await self.crag_evaluator.evaluate_relevance(query, documents)
                crag_log["score"] = eval_result.score
                crag_log["status"] = eval_result.status
                
                needs_rewrite = eval_result.status in ("ambiguous", "incorrect")
                
                if needs_rewrite:
                    crag_log["rewrite_triggered"] = True
                    
                    # Rewrite query once (max 1 attempt)
                    rewritten_query = await self.query_rewriter.rewrite(
                        original_query=query,
                        missing_info=eval_result.missing_info,
                        dataset=dataset_filter or "unknown",
                    )
                    
                    # Re-retrieve with rewritten query
                    documents = await self.search_documents(db, rewritten_query, dataset_filter=dataset_filter)
                    
                    # Web search fallback (stub - returns [])
                    web_docs: List[WebDocument] = await self.web_search_fallback.search(
                        query=rewritten_query, 
                        dataset=dataset_filter or "unknown"
                    )
                    
                    if web_docs:
                        crag_log["web_fallback_used"] = True
                        # Convert WebDocument to Document-like tuples for context building
                        # Note: This is a no-op in Phase 1 since web_docs is always []
                        pass
                    
                    # In live mode (shadow_mode=False), apply the corrected docs
                    # In shadow mode, we keep original_documents for generation but log everything
                    if not crag_shadow_mode:
                        if eval_result.status == "incorrect":
                            # Replace: use only new docs
                            pass  # documents already replaced above
                        elif eval_result.status == "ambiguous":
                            # Merge: combine original + new (dedup by id)
                            seen_ids = set()
                            merged = []
                            for doc_list in [original_documents, documents]:
                                for doc, sim in doc_list:
                                    if doc.id not in seen_ids:
                                        merged.append((doc, sim))
                                        seen_ids.add(doc.id)
                            documents = merged
                    # If shadow_mode=True: documents variable holds new docs but we'll use original_documents for generation
                    
            except Exception as e:
                logger.warning(f"CRAG evaluation/correction failed: {e}")
                # Fall through to original generation
        
        # ============================================
        # BUILD CONTEXT & GENERATE
        # ============================================
        # In shadow mode, always use original documents for generation
        generation_docs = original_documents if (crag_enabled and crag_shadow_mode) else documents
        
        context = self.build_context(generation_docs, messages)
        
        # Generate response using Groq
        response = await self.groq_service.generate_sales_response(
            query=query,
            context=context,
            conversation_history=conversation_history,
            dataset_name=dataset_filter,
        )
        
        # ============================================
        # STRUCTURED LOGGING
        # ============================================
        elapsed_ms = (time.time() - start_time) * 1000
        crag_log["total_time_ms"] = round(elapsed_ms, 2)
        
        # Log as structured JSON-like line
        log_parts = [f"{k}={v}" for k, v in crag_log.items()]
        logger.info(f"CRAG_LOG | {' | '.join(log_parts)}")
        
        return {
            "answer": response,
            "sources": {
                "documents": [
                    {"id": doc.id, "title": doc.title, "similarity": sim}
                    for doc, sim in generation_docs
                ],
                "messages": [
                    {"id": msg.id, "sender": msg.sender_name, "similarity": sim}
                    for msg, sim in messages
                ]
            },
            "metadata": {
                "crag": crag_log
            }
        }


# Global RAG pipeline instance
_rag_pipeline = None

# CRAG service instances
_crag_evaluator = None
_query_rewriter = None
_web_search_fallback = None


def get_rag_pipeline() -> RAGPipeline:
    """Get or create RAG pipeline instance"""
    global _rag_pipeline
    if _rag_pipeline is None:
        _rag_pipeline = RAGPipeline()
    return _rag_pipeline


def get_crag_evaluator():
    """Get or create CRAG evaluator instance"""
    global _crag_evaluator
    if _crag_evaluator is None:
        from app.services.crag_evaluator import CRAGEvaluator
        _crag_evaluator = CRAGEvaluator()
    return _crag_evaluator


def get_query_rewriter():
    """Get or create Query rewriter instance"""
    global _query_rewriter
    if _query_rewriter is None:
        from app.services.query_rewriter import QueryRewriter
        _query_rewriter = QueryRewriter()
    return _query_rewriter


def get_web_search_fallback():
    """Get or create Web search fallback instance"""
    global _web_search_fallback
    if _web_search_fallback is None:
        from app.services.web_search import WebSearchFallback
        _web_search_fallback = WebSearchFallback()
    return _web_search_fallback
