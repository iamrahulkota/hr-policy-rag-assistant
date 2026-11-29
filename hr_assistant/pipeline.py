"""
Wries all the components together into one ready-to-use agent
This is the single entry point that nain.py (CLT) and app.py (streamlit) both call. Each step is handled by its own small module.
"""


from hr_assistant import config
from hr_assistant.llm import get_llm
from hr_assistant.tools import create_search_tool
from hr_assistant.agent import create_hr_agent
from hr_assistant.document_loader import load_document
from hr_assistant.splitter import split_into_chunks
from hr_assistant.vector_store import (
    build_vector_store,
    get_retriever,
    load_vector_store,
    save_vector_store,
    vector_store_exists,
)
from hr_assistant.logger import get_logger
from hr_assistant.tracing import check_langsmith_tracing

logger = get_logger(__name__)


def build_vector_store_for_document(filepath: str = config.DATA_PATH):
    """Load + split + embed the documents, resuing a saved index if we have one"""

    if vector_store_exists():
        print("Found a saved vector store on disk, loading it (fasr, no re-embedding).")
        return load_vector_store()

    print("No saved vector store found, building one from scratch...")
    documents = load_document(filepath)
    chunks = split_into_chunks(documents)
    print(f"Loaded '{filepath}' and split it into {len(chunks)} chunks.")


    vector_store = build_vector_store(chunks)
    save_vector_store(vector_store)
    print("Vector store built and saved to disk for next time")
    return vector_store

def build_hr_assistant(filepath: str = config.DATA_PATH):
    """Build the full RAG agent, ready to answer questions."""
    config.check_api_keys()
    check_langsmith_tracing()

    vector_store = build_vector_store_for_document(filepath)
    retriever = get_retriever(vector_store)
    search_tool = create_search_tool(retriever)

    llm = get_llm()
    agent = create_hr_agent(llm, [search_tool])

    return agent

def ask(agent, question: str, history: list[dict] | None = None) -> str:
    """
    Ask the agent a question and return its final answer as plain text.
    `history` is an optional list of earlier {"role", "content"} messages,
    so follow-up questions have context (used by the streamlit UI).
    """
    messages = list(history or []) + [{"role": "user", "content": question}]
    response = agent.invoke({"messages": messages})
    return response["messages"][-1].content

