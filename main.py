"""
Model Context Protocol (MCP) RAG Server
======================================

This module implements a Model Context Protocol (MCP) server that exposes a
Retrieval-Augmented Generation (RAG) interface. It enables client applications
to perform similarity-based searches against document embeddings stored in a
Qdrant vector database.

Architecture and Lifecycle
--------------------------
1. Ingestion: Document preprocessing, parsing, Markdown conversion, deduplication,
   and indexing into Qdrant are handled by the companion FastAPI ingestion service
   (located in the `the_rag_api` directory).
2. Retrieval: This MCP server exposes a single query interface (`rag_tool`) that
   retrieves the most relevant document fragments and metadata from Qdrant.
3. Lazy Initialization: The retriever connection is initialized lazily during the
   first tool invocation instead of at application startup. This guarantees fast,
   non-blocking startup times and enhances resilience against transient database
   connectivity issues during boot.
"""

import logging
import os

from dotenv import load_dotenv
from fastmcp import FastMCP
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore

# ===========================================================================
# Configuration & Logging Initialization
# ===========================================================================

# Load local environment configurations from a .env file
load_dotenv()

# Configure global application logger
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Target Qdrant collection name. Must align with the ingestion collection name.
COLLECTION_NAME: str = os.getenv("QDRANT_COLLECTION_NAME", "RAG")

# Initialize the FastMCP application instance
mcp = FastMCP("THE RAG MCP")

# ===========================================================================
# Lazy-Initialized Retriever Cache
# ===========================================================================

# Thread/module-level cached retriever instance, populated on first use
_retriever = None


def _get_retriever():
    """
    Initializes and retrieves the shared LangChain retriever instance backed by Qdrant.

    To optimize boot time and server startup resilience, initialization is deferred
    until the first tool call is received. This offers two advantages:
    1. Zero startup delay: The MCP server registers endpoints and goes online instantly.
    2. Connection resilience: If Qdrant is temporarily offline or undergoing maintenance
       during server boot, startup does not fail. Connection attempts are re-tried
       dynamically on subsequent incoming requests.

    Returns
    -------
    langchain_core.retrievers.BaseRetriever
        A similarity-based retriever linked to the pre-populated Qdrant collection.

    Raises
    ------
    RuntimeError
        If required environment configuration variables are missing.
    Exception
        Propagates initialization and network errors from Qdrant or embedding APIs.
    """
    global _retriever

    if _retriever is not None:
        return _retriever

    # Validate presence of necessary configuration variables prior to establishing connections
    embedding_model = os.getenv("EMBEDDING_MODEL_NAME")
    embedding_base_url = os.getenv("BASE_URL_FOR_EMBEDDING_MODEL")
    qdrant_url = os.getenv("QDRANT_URL")
    qdrant_api_key = os.getenv("QDRANT_API_KEY")

    missing = [
        name
        for name, val in [
            ("EMBEDDING_MODEL_NAME", embedding_model),
            ("BASE_URL_FOR_EMBEDDING_MODEL", embedding_base_url),
            ("QDRANT_URL", qdrant_url),
            ("QDRANT_API_KEY", qdrant_api_key),
        ]
        if not val
    ]
    if missing:
        raise RuntimeError(
            f"Missing required environment variable(s): {', '.join(missing)}"
        )

    # Instantiate the embedding model configuration
    embeddings = OpenAIEmbeddings(
        model=embedding_model,
        base_url=embedding_base_url,
    )

    # Establish connection with the pre-existing collection (ingestion must occur first)
    vector_store = QdrantVectorStore.from_existing_collection(
        embedding=embeddings,
        url=qdrant_url,
        api_key=qdrant_api_key,
        collection_name=COLLECTION_NAME,
    )

    # Configure the search parameters (retrieve top 4 most similar documents)
    _retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4},
    )
    logger.info(
        "Retriever successfully initialized for collection '%s'.", COLLECTION_NAME
    )
    return _retriever


# ===========================================================================
# Model Context Protocol (MCP) Tool Registration
# ===========================================================================

@mcp.tool
async def rag_tool(query: str):
    """
    Retrieves document fragments relevant to a natural language query from the database.

    This tool searches the Qdrant vector database to identify text chunks that match the
    semantic context of the query. Use this tool when you need factual information, domain
    knowledge, or context from uploaded documents to answer questions.

    For optimal retrieval accuracy, provide detailed natural language queries rather than
    simple keywords or short phrases.

    Query Examples
    --------------
    - High-quality query: "What are the core differences between fine-tuning and
                           retrieval-augmented generation?"
    - Low-quality query: "fine-tuning"

    Parameters
    ----------
    query : str
        A natural language question or descriptive search term.

    Returns
    -------
    dict
        A dictionary containing:
        - "query" (str): The search query processed by the retriever.
        - "context" (list[str]): The plain-text contents of retrieved document chunks.
        - "metadata" (list[dict]): Source metadata corresponding to each context chunk.
        - "error" (str, optional): Error description if retrieval or setup encountered issues.
    """
    try:
        retriever = _get_retriever()
    except RuntimeError as exc:
        # Gracefully handle missing server configurations and notify the client
        logger.error("Configuration error in retriever initialization: %s", exc)
        return {"query": query, "error": str(exc), "context": [], "metadata": []}
    except Exception as exc:
        # Gracefully handle transient connection errors to Qdrant or embedding endpoints
        logger.exception("Failed to connect to the retriever provider.")
        return {
            "query": query,
            "error": f"Retriever service currently unavailable: {exc}",
            "context": [],
            "metadata": [],
        }

    try:
        # Query the vector database asynchronously
        result = await retriever.ainvoke(query)
    except Exception as exc:
        # Capture and log errors occurring during query execution
        logger.exception("Database query failed for input query: %s", query)
        return {
            "query": query,
            "error": f"Failed to execute semantic search: {exc}",
            "context": [],
            "metadata": [],
        }

    # Extract contents and metadata arrays from the retrieved LangChain Document objects
    context = [doc.page_content for doc in result]
    metadata = [doc.metadata for doc in result]

    logger.info(
        "Successfully retrieved %d chunk(s) for query: '%.80s…'",
        len(context),
        query,
    )

    return {
        "query": query,
        "context": context,
        "metadata": metadata,
    }


if __name__ == "__main__":
    # Start the FastMCP application on HTTP transport
    mcp.run(transport="http", host="0.0.0.0", port=8000)
