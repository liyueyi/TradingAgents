from typing import Annotated
from datetime import datetime
from dateutil.relativedelta import relativedelta
from .googlenews_utils import getNewsData
from .config import get_config
import os


def get_news_gemini(
    ticker: Annotated[str, "Ticker symbol"],
    start_date: Annotated[str, "Start date in yyyy-mm-dd format"],
    end_date: Annotated[str, "End date in yyyy-mm-dd format"],
) -> str:
    """
    Retrieve news data for a given ticker symbol using Google Gemini with Google Search (grounding).

    Args:
        ticker (str): Ticker symbol
        start_date (str): Start date in yyyy-mm-dd format
        end_date (str): End date in yyyy-mm-dd format

    Returns:
        str: A formatted string containing news data with AI analysis
    """
    import google.genai as genai
    from google.genai.types import (
        GenerateContentConfig,
        GoogleSearch,
        Tool,
    )

    # Get API key from environment
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY environment variable must be set when using Google provider")

    # Initialize the client
    client = genai.Client(api_key=api_key)

    # Create prompt with date constraints
    prompt = f"""Search for and analyze the most important news for {ticker} from {start_date} to {end_date} that would be relevant for trading decisions.

Requirements:
- Only include news articles posted between {start_date} and {end_date}
- Focus on company-specific news, earnings, product launches, management changes, analyst ratings, and major business developments
- You must include the date and source of each article
- Provide a brief analysis of why each news item is significant for traders

Format your response as follows:
## Article Title
**Date:** YYYY-MM-DD
**Source:** Source Name
**Summary:** Brief summary of the article
**Trading Impact:** Why this matters for traders (brief analysis)

"""

    try:
        # Generate content with Google Search using new SDK
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=GenerateContentConfig(
                tools=[Tool(google_search=GoogleSearch())],
                temperature=0.7,
                max_output_tokens=4096,
            )
        )

        result = response.text

        # Add metadata if available
        if hasattr(response, 'candidates') and response.candidates:
            for candidate in response.candidates:
                if hasattr(candidate, 'grounding_metadata'):
                    metadata = candidate.grounding_metadata
                    if metadata and hasattr(metadata, 'search_entry_point'):
                        result += f"\n\n---\n*Search performed via Google Search grounding*"

        return f"## {ticker} News (Google Gemini), from {start_date} to {end_date}:\n\n{result}"

    except Exception as e:
        return f"Error retrieving news from Google: {str(e)}"


def get_google_news(
    query: Annotated[str, "Query to search with"],
    curr_date: Annotated[str, "Curr date in yyyy-mm-dd format"],
    look_back_days: Annotated[int, "how many days to look back"],
) -> str:
    query = query.replace(" ", "+")

    start_date = datetime.strptime(curr_date, "%Y-%m-%d")
    before = start_date - relativedelta(days=look_back_days)
    before = before.strftime("%Y-%m-%d")

    news_results = getNewsData(query, before, curr_date)

    news_str = ""

    for news in news_results:
        news_str += (
            f"### {news['title']} (source: {news['source']}) \n\n{news['snippet']}\n\n"
        )

    if len(news_results) == 0:
        return ""

    return f"## {query} Google News, from {before} to {curr_date}:\n\n{news_str}"


def get_global_news_google(
    curr_date: Annotated[str, "Current date in yyyy-mm-dd format"],
    look_back_days: Annotated[int, "Number of days to look back"] = 7,
    limit: Annotated[int, "Maximum number of articles to return"] = 5,
) -> str:
    """
    Retrieve global news using Google Gemini with Google Search (grounding).

    Args:
        curr_date: Current date in yyyy-mm-dd format
        look_back_days: Number of days to look back (default 7)
        limit: Maximum number of articles to return (default 5)

    Returns:
        A formatted string containing global news articles with sources
    """
    import google.genai as genai
    from google.genai.types import (
        GenerateContentConfig,
        GoogleSearch,
        Tool,
    )

    # Get API key from environment
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY environment variable must be set when using Google provider")

    # Initialize the client
    client = genai.Client(api_key=api_key)

    # Calculate date range
    end_date = datetime.strptime(curr_date, "%Y-%m-%d")
    start_date = end_date - relativedelta(days=look_back_days)
    start_date_str = start_date.strftime("%Y-%m-%d")

    # Create prompt with date constraints
    prompt = f"""List the top {limit} global or macroeconomics news from {start_date_str} to {curr_date} that would be informative for trading purposes.

Requirements:
- Only include news articles posted between {start_date_str} and {curr_date}
- You must include the date and source of each article
- Focus on macroeconomic trends, central bank policies, geopolitical events, and market-moving news

Format your response as follows:
## Article Title
**Date:** YYYY-MM-DD
**Source:** Source Name
**Summary:** Brief summary of the article

"""

    try:
        # Generate content with Google Search using new SDK
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=GenerateContentConfig(
                tools=[Tool(google_search=GoogleSearch())],
                temperature=0.7,
                max_output_tokens=4096,
            )
        )

        result = response.text

        # Add metadata if available
        if hasattr(response, 'candidates') and response.candidates:
            for candidate in response.candidates:
                if hasattr(candidate, 'grounding_metadata'):
                    metadata = candidate.grounding_metadata
                    if metadata and hasattr(metadata, 'search_entry_point'):
                        result += f"\n\n---\n*Search performed via Google Search grounding*"

        return f"## Global News (Google Gemini), from {start_date_str} to {curr_date}:\n\n{result}"

    except Exception as e:
        return f"Error retrieving global news from Google: {str(e)}"