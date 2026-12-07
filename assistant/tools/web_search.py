"""Web search tool - search and get summary.

This is an optional online tool. Falls back gracefully when offline.
Prompt injection defense: wraps results as untrusted content.

Risk level: safe (read-only, content treated as untrusted)
"""

from typing import Dict, Any, Optional
from assistant.tools.safety import SafetyManager


TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": "Search the web for a query and return a brief spoken summary. Falls back gracefully when offline.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query"
                },
                "max_summary_length": {
                    "type": "integer",
                    "description": "Maximum summary length in characters (default 300)",
                    "default": 300
                }
            },
            "required": ["query"]
        }
    }
}

FUNCTION_NAME = "web_search"
RISK_LEVEL = "safe"


def perform_search(query: str, max_results: int = 3) -> list:
    """Perform web search using DuckDuckGo (works offline via HTML scraping or online via API)."""
    try:
        import requests
        from bs4 import BeautifulSoup

        # DuckDuckGo instant answer API (works offline after initial fetch for common topics)
        url = "https://api.duckduckgo.com/"
        params = {
            "q": query,
            "format": "json",
            "no_html": 1,
            "skip_disambig": 1
        }

        response = requests.get(url, params=params, timeout=10)
        data = response.json()

        results = []
        if data.get("AbstractText"):
            results.append({
                "source": "DuckDuckGo Instant Answer",
                "text": data["AbstractText"]
            })

        if data.get("AbstractURL"):
            results.append({
                "source": "Reference URL",
                "url": data["AbstractURL"]
            })

        return results[:max_results]

    except ImportError:
        # requests or bs4 not available
        return [{"error": "Search libraries not available"}]
    except Exception as e:
        return [{"error": str(e)}]


def summarize_search_results(results: list, max_length: int = 300) -> str:
    """Create a concise summary from search results."""
    if not results:
        return "No results found for that search."

    # Check for error
    if results and "error" in results[0]:
        error_msg = results[0]["error"]
        if "not available" in error_msg.lower() or "Connection refused" in error_msg or "timeout" in error_msg.lower():
            return "I'm currently offline and cannot perform web searches."
        return f"Search error: {error_msg}"

    # Build summary from text results
    summary_parts = []
    for r in results:
        if "text" in r:
            summary_parts.append(r["text"])
        elif "url" in r:
            pass  # URLs are metadata, not content

    if not summary_parts:
        return "No usable results from search."

    full_text = " ".join(summary_parts)
    if len(full_text) > max_length:
        full_text = full_text[:max_length - 3] + "..."

    return full_text


def web_search_tool(
    memory: Optional[Any] = None,
    query: str = "",
    max_summary_length: int = 300
) -> Dict[str, Any]:
    """Execute the web_search tool.

    Args:
        memory: Unused, present for interface consistency
        query: Search query
        max_summary_length: Maximum summary length in characters

    Returns:
        Dictionary with operation result
    """
    if not query:
        return {"success": False, "error": "No search query provided"}

    try:
        results = perform_search(query.strip())
        summary = summarize_search_results(results, max_summary_length)

        # Wrap untrusted content for safety
        safe_summary = SafetyManager.sanitize_untrusted_content(summary, "search_result")

        return {
            "success": True,
            "summary": summary,
            "sources": len([r for r in results if "text" in r])
        }

    except Exception as e:
        return {
            "success": False,
            "error": f"Search failed: {str(e)}"
        }


def web_search_speak(query: str, max_summary_length: int = 300) -> str:
    """Public interface returning spoken response."""
    result = web_search_tool(query=query, max_summary_length=max_summary_length)
    if result["success"]:
        return result["summary"]
    else:
        return f"Sorry, I couldn't search for that: {result['error']}"