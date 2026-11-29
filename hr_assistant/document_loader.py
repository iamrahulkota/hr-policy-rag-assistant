"""Step 1: Load documents from a directory and split them into chunks."""


from langchain_community.document_loaders import TextLoader
from hr_assistant import config
from hr_assistant.logger import get_logger

logger = get_logger(__name__)


def load_document(file_path: str = config.DATA_PATH):
    """
    Load a document from the specified file path and return it as a list of documents.

    Args:
        file_path (str): The path to the document file.
    """

    logger.info("LOADING DOCUMENTS from document loader: %s", file_path)
    # Load the document using TextLoader
    loader = TextLoader(file_path, encoding="utf-8")
    documents = loader.load()
    logger.info("LOADED %d documents", len(documents))

    return documents