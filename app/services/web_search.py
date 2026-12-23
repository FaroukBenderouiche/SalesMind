"""Web Search Fallback - STUB for future implementation"""
from typing import List
from pydantic import BaseModel
import logging

logger = logging.getLogger(__name__)


class WebDocument(BaseModel):
    """Normalized document schema for web search results"""
    url: str
    title: str
    content: str


class WebSearchFallback:
    """
    Web search fallback - STUB implementation.
    Returns empty list and logs that it's not yet enabled.
    Future implementation will replace only this class's search() method.
    """
    
    async def search(self, query: str, dataset: str) -> List[WebDocument]:
        """
        Search the web for additional information.
        Currently returns empty list - web search not yet enabled.
        """
        logger.info(f"WebSearchFallback.search() called for dataset={dataset}, query='{query}' - not yet enabled, returning []")
        return []


# Global WebSearchFallback instance
_web_search_fallback = None


def get_web_search_fallback() -> WebSearchFallback:
    """Get or create WebSearchFallback instance"""
    global _web_search_fallback
    if _web_search_fallback is None:
        _web_search_fallback = WebSearchFallback()
    return _web_search_fallback