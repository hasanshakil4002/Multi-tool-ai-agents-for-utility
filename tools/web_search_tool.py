import os

from langchain_community.tools.tavily_search import TavilySearchResults


def make_web_search_tool():
    """Build the WebSearchTool.

    Requires the TAVILY_API_KEY environment variable to be set
    (see .env.example).
    """
    if not os.environ.get("TAVILY_API_KEY"):
        raise RuntimeError(
            "TAVILY_API_KEY is not set. Get a free key at https://tavily.com "
            "and add it to your .env file."
        )

    tool = TavilySearchResults(
        max_results=4,
        name="WebSearchTool",
        description=(
            "Use this tool for general knowledge questions about Bangladesh that "
            "are NOT simple lookups in the institutions, hospitals, or restaurants "
            "databases. Good for questions about policies, history, culture, "
            "definitions, government bodies, laws, and current events. "
            "Example: 'What is the role of DGHS in Bangladesh?'"
        ),
    )
    return tool
