"""Query Rewriter - rewrites queries based on evaluation feedback"""
from typing import List, Optional, Dict
import logging

from app.services.grok import get_groq_service

logger = logging.getLogger(__name__)


# Data-driven dataset hints - easy to extend
DATASET_HINTS: Dict[str, Dict] = {
    "fashion_boutique_dataset.csv": {
        "name": "fashion boutique",
        "hints": [
            "brand (Gap, H&M, Uniqlo, Zara, Forever21, Banana Republic, Mango)",
            "size (XS, S, M, L, XL, XXL)",
            "color",
            "material/fabric",
            "season (Spring, Summer, Fall, Winter)",
            "category (Dresses, Tops, Bottoms, Outerwear, Accessories, Shoes)"
        ],
        "example": "red Gap dress size M summer"
    },
    "products.csv": {
        "name": "products catalog",
        "hints": [
            "exact category (Monitor, Laptop, Phone, Tablet, Keyboard, Mouse, Headphones)",
            "model number / specific model name",
            "key specs: refresh rate (144Hz, 165Hz, 75Hz, 60Hz)",
            "key specs: resolution (4K, QHD, Full HD, 1080p)",
            "key specs: panel type (IPS, VA, TN, OLED)",
            "key specs: size (24in, 27in, 32in, etc.)",
            "brand (Novatek, Aurix, Pulsar, Kairo, Nexora)"
        ],
        "example": "27 inch 165Hz 4K monitor"
    },
    "nike_data_2022_09.csv": {
        "name": "Nike products",
        "hints": [
            "model line (Air Force, Jordan, Pegasus, Dunk, Blazer, Air Max, Zoom)",
            "colorway / color combination",
            "sizing (Men's, Women's, Big Kids', Little Kids', Toddler)",
            "specific model variant (LV8, Utility, SE, Low, High, Mid)",
            "use case (Basketball, Running, Lifestyle, Training)"
        ],
        "example": "Air Force 1 LV8 Utility white black"
    }
}


class QueryRewriter:
    """Rewrites queries using evaluation feedback and dataset-specific hints"""
    
    def __init__(self):
        self.groq_service = get_groq_service()
        from app.config import get_settings
        self.rewrite_model = get_settings().groq_model
    
    def _get_dataset_config(self, dataset: str) -> Dict:
        """Get dataset configuration, with fallback for unknown datasets"""
        return DATASET_HINTS.get(dataset, {
            "name": "products",
            "hints": ["product name", "category", "key specifications", "brand"],
            "example": "product name with key specs"
        })
    
    def _build_rewrite_prompt(
        self,
        original_query: str,
        missing_info: List[str],
        dataset: str
    ) -> str:
        """Build rewrite prompt with dataset-specific guidance"""
        config = self._get_dataset_config(dataset)
        
        hints_text = "\n".join(f"  - {h}" for h in config["hints"])
        missing_text = "\n".join(f"  - {m}" for m in missing_info) if missing_info else "  (no specific gaps identified)"
        
        return f"""You are a query rewriter for a sales assistant. Improve the user's query to retrieve better results.

Original Query: "{original_query}"
Dataset: {config["name"]} ({dataset})

Missing Information Identified:
{missing_text}

Dataset-Specific Search Hints:
{hints_text}

Good Example: "{config["example"]}"

Task: Rewrite the query to include the missing information and use dataset-appropriate terminology.
- Be specific and use terms that match the dataset's vocabulary
- Don't add information not implied by the original query
- Keep the user's original intent
- Output ONLY the rewritten query string, nothing else

Rewritten Query:"""
    
    async def rewrite(
        self,
        original_query: str,
        missing_info: List[str],
        dataset: str,
    ) -> str:
        """
        Rewrite the query based on missing information and dataset hints.
        Returns original query if rewrite fails - never crashes the chat turn.
        """
        try:
            prompt = self._build_rewrite_prompt(original_query, missing_info, dataset)
            
            from openai import AsyncOpenAI
            from app.config import get_settings
            
            settings = get_settings()
            client = AsyncOpenAI(
                api_key=settings.groq_api_key,
                base_url=settings.groq_base_url,
            )
            
            response = await client.chat.completions.create(
                model=self.rewrite_model,
                messages=[
                    {"role": "system", "content": "You are a precise query rewriter. Output only the rewritten query string."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.2,
                max_tokens=200,
            )
            
            rewritten = response.choices[0].message.content.strip()
            
            # Clean up any quotes or extra formatting
            rewritten = rewritten.strip('"\'')
            
            if not rewritten or len(rewritten) < 3:
                logger.warning("Query rewriter returned empty/too-short result, using original")
                return original_query
            
            logger.info(f"Query rewritten: '{original_query}' -> '{rewritten}'")
            return rewritten
            
        except Exception as e:
            logger.warning(f"Query rewriter error: {e}. Using original query.")
            return original_query


# Global QueryRewriter instance
_query_rewriter = None


def get_query_rewriter() -> QueryRewriter:
    """Get or create QueryRewriter instance"""
    global _query_rewriter
    if _query_rewriter is None:
        _query_rewriter = QueryRewriter()
    return _query_rewriter