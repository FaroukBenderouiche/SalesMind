"""CRAG Evaluator - evaluates retrieval relevance"""
from pydantic import BaseModel, Field
from typing import List, Optional, Literal
import logging
import json

from app.services.grok import get_groq_service

logger = logging.getLogger(__name__)


class EvaluationResult(BaseModel):
    """Result of relevance evaluation"""
    score: float = Field(ge=0.0, le=1.0, description="Relevance score 0-1")
    status: Literal["correct", "ambiguous", "incorrect"] = Field(description="Evaluation status")
    missing_info: List[str] = Field(default_factory=list, description="What info is missing from retrieved docs")
    suggested_rewrite: Optional[str] = Field(default=None, description="Suggested rewritten query")


# Thresholds
CORRECT_THRESHOLD = 0.75
AMBIGUOUS_THRESHOLD = 0.40


class CRAGEvaluator:
    """Evaluates retrieval relevance using Groq LLM with JSON mode"""
    
    def __init__(self):
        self.groq_service = get_groq_service()
        # Use the same model as configured in settings
        from app.config import get_settings
        self.eval_model = get_settings().groq_model
    
    def _build_evaluation_prompt(self, query: str, documents: List[tuple]) -> str:
        """Build evaluation prompt with retrieved documents"""
        doc_summaries = []
        for i, (doc, similarity) in enumerate(documents, 1):
            doc_summaries.append(
                f"Doc {i} (relevance: {similarity:.2f}):\n"
                f"  Title: {doc.title}\n"
                f"  Type: {doc.document_type}\n"
                f"  Source: {doc.source}\n"
                f"  Content: {doc.content[:800]}"
            )
        
        docs_text = "\n\n".join(doc_summaries) if doc_summaries else "No documents retrieved."
        
        return f"""You are a retrieval relevance evaluator for a sales assistant system.

User Query: "{query}"

Retrieved Documents:
{docs_text}

Evaluate: Do these documents contain the specific information needed to answer the user's query?

Criteria:
- Does the content directly address what the user is asking? (specific product, feature, price, stock, etc.)
- Is the information from the correct dataset/category?
- Are critical details missing? (size, color, model number, specifications, availability)
- Would the retrieved info enable a complete, accurate answer?

Output JSON ONLY with this exact schema:
{{
  "score": 0.0-1.0,
  "status": "correct|ambiguous|incorrect",
  "missing_info": ["specific missing detail 1", "specific missing detail 2"],
  "suggested_rewrite": "improved query string or null"
}}

Rules:
- score >= 0.75 -> "correct" (docs fully answer the query)
- 0.40 <= score < 0.75 -> "ambiguous" (partial answer, some gaps)
- score < 0.40 -> "incorrect" (docs don't address query)
- missing_info: specific gaps (e.g., ["size M availability", "price for red variant"])
- suggested_rewrite: improved query incorporating missing_info, or null if already optimal
"""
    
    async def evaluate_relevance(
        self,
        query: str,
        documents: List[tuple],
    ) -> EvaluationResult:
        """
        Evaluate if retrieved documents are relevant to the query.
        Returns safe fallback on any failure - never crashes the chat turn.
        """
        try:
            prompt = self._build_evaluation_prompt(query, documents)
            
            # Use Groq with JSON mode for reliable structured output
            messages = [
                {"role": "system", "content": "You are a precise JSON-only evaluator. Output valid JSON only."},
                {"role": "user", "content": prompt}
            ]
            
            # Call Groq directly with JSON mode
            from openai import AsyncOpenAI
            from app.config import get_settings
            
            settings = get_settings()
            client = AsyncOpenAI(
                api_key=settings.groq_api_key,
                base_url=settings.groq_base_url,
            )
            
            response = await client.chat.completions.create(
                model=self.eval_model,
                messages=messages,
                temperature=0.1,
                max_tokens=500,
                response_format={"type": "json_object"}
            )
            
            raw_response = response.choices[0].message.content
            
            # Parse and validate JSON
            data = json.loads(raw_response)
            
            # Validate score range
            score = float(data.get("score", 0.5))
            score = max(0.0, min(1.0, score))
            
            # Determine status from score if not provided or invalid
            status = data.get("status", "ambiguous")
            if status not in ("correct", "ambiguous", "incorrect"):
                if score >= CORRECT_THRESHOLD:
                    status = "correct"
                elif score >= AMBIGUOUS_THRESHOLD:
                    status = "ambiguous"
                else:
                    status = "incorrect"
            
            # Ensure missing_info is a list
            missing_info = data.get("missing_info", [])
            if not isinstance(missing_info, list):
                missing_info = []
            
            # suggested_rewrite can be null/None
            suggested_rewrite = data.get("suggested_rewrite")
            if suggested_rewrite == "":
                suggested_rewrite = None
            
            result = EvaluationResult(
                score=score,
                status=status,
                missing_info=missing_info,
                suggested_rewrite=suggested_rewrite
            )
            
            logger.info(f"CRAG Evaluation: score={score:.2f}, status={status}, missing={len(missing_info)}")
            return result
            
        except json.JSONDecodeError as e:
            logger.warning(f"CRAG evaluator JSON parse failed: {e}. Raw response: {raw_response[:500] if 'raw_response' in locals() else 'N/A'}")
            return EvaluationResult(score=0.5, status="ambiguous", missing_info=[], suggested_rewrite=None)
            
        except Exception as e:
            logger.warning(f"CRAG evaluator error: {e}. Returning safe fallback.")
            return EvaluationResult(score=0.5, status="ambiguous", missing_info=[], suggested_rewrite=None)


# Global CRAG evaluator instance
_crag_evaluator = None


def get_crag_evaluator() -> CRAGEvaluator:
    """Get or create CRAG evaluator instance"""
    global _crag_evaluator
    if _crag_evaluator is None:
        _crag_evaluator = CRAGEvaluator()
    return _crag_evaluator