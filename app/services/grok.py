"""Groq LLM service"""
from openai import AsyncOpenAI
from typing import List, Dict, Optional
import logging

from app.config import get_settings

settings = get_settings()
logger = logging.getLogger(__name__)


class GroqService:
    """Service for interacting with Groq API"""
    
    def __init__(self):
        self.client = AsyncOpenAI(
            api_key=settings.groq_api_key,
            base_url=settings.groq_base_url,
        )
        self.model = settings.groq_model
    
    async def generate_response(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 1000,
    ) -> str:
        """Generate response from Groq"""
        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return response.choices[0].message.content
        except Exception as e:
            logger.error(f"Error generating Groq response: {e}")
            raise
    
    async def generate_sales_response(
        self,
        query: str,
        context: str,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        dataset_name: Optional[str] = None,
    ) -> str:
        """Generate sales-focused response with RAG context"""
        
        system_prompt = """You are SalesMind AI, an intelligent sales assistant that helps teams close deals faster.
You have access to company documents, product information, and past conversations.
Provide helpful, accurate, and actionable sales advice based on the context provided.
Be professional, concise, and focus on helping the sales team succeed.

IMPORTANT GUARDRAIL: If any context includes information from external/web sources (not our internal documents), you MUST explicitly state: "This information is from public sources, not our current inventory:" before presenting it. Never present external pricing, availability, or specifications as if they were our own stock."""
        
        # Add dataset restriction to system prompt if specified
        if dataset_name:
            dataset_descriptions = {
                "fashion_boutique_dataset.csv": "fashion boutique products (clothing, accessories, seasonal items)",
                "products.csv": "general products catalog",
                "nike_data_2022_09.csv": "Nike products (footwear, apparel, equipment)"
            }
            dataset_desc = dataset_descriptions.get(dataset_name, dataset_name)
            system_prompt += f"\n\nIMPORTANT: You are currently restricted to answering questions ONLY about {dataset_desc}. Do not provide information about other datasets or product categories."
        
        messages = [
            {"role": "system", "content": system_prompt}
        ]
        
        # Add conversation history if available
        if conversation_history:
            # Validate and filter conversation history to only include valid roles
            valid_roles = {"user", "assistant", "system"}
            for msg in conversation_history[-5:]:  # Last 5 messages for context
                if isinstance(msg, dict) and msg.get("role") in valid_roles and msg.get("content"):
                    messages.append({
                        "role": msg["role"],
                        "content": str(msg["content"])
                    })
        
        # Add RAG context and current query
        user_message = f"""Context from company documents:
{context}

Question: {query}

Please provide a helpful response based on the context above."""
        
        messages.append({"role": "user", "content": user_message})
        
        return await self.generate_response(messages)


# Global Groq service instance
_groq_service = None


def get_groq_service() -> GroqService:
    """Get or create Groq service instance"""
    global _groq_service
    if _groq_service is None:
        _groq_service = GroqService()
    return _groq_service
