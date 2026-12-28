import os
from typing import List
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader, PyPDFLoader, DirectoryLoader

from . import config


def load_documents_from_dir(docs_dir: str = config.DOCS_DIR) -> List[Document]:
    """
    Load all documents from a directory.
    Supports .txt, .pdf, and .md files.
    """
    documents = []

    if not os.path.exists(docs_dir):
        os.makedirs(docs_dir, exist_ok=True)
        print(f"Created docs directory: {docs_dir}")
        return documents

    # load txt and md files
    for fname in os.listdir(docs_dir):
        fpath = os.path.join(docs_dir, fname)

        if fname.endswith(".txt") or fname.endswith(".md"):
            loader = TextLoader(fpath, encoding="utf-8")
            docs = loader.load()
            documents.extend(docs)
            print(f"Loaded {len(docs)} doc(s) from {fname}")

        elif fname.endswith(".pdf"):
            loader = PyPDFLoader(fpath)
            docs = loader.load()
            documents.extend(docs)
            print(f"Loaded {len(docs)} page(s) from {fname}")

    print(f"\nTotal documents loaded: {len(documents)}")
    return documents


def chunk_documents(documents: List[Document]) -> List[Document]:
    """
    Split documents into smaller chunks for retrieval.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks")
    return chunks


def load_and_chunk(docs_dir: str = config.DOCS_DIR) -> List[Document]:
    """
    Convenience function: load documents and chunk them.
    """
    docs = load_documents_from_dir(docs_dir)
    if not docs:
        print("No documents found. Add files to the docs directory and re-run.")
        return []
    chunks = chunk_documents(docs)
    return chunks
