# rag_processor.py
# --------------------------------------------------------------------------------
# Phase 1: Setup and Data Processing (RAG Core)
# This script handles loading the PDF, chunking the text, creating embeddings,
# and storing them in the ChromaDB vector store.
# --------------------------------------------------------------------------------
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
import logging

# Set up basic logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

load_dotenv()
# The API key is loaded from the .env file.
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

def initialize_rag(file_path: str, db_directory: str = "./vector_db") -> Chroma:
    """
    Initializes the RAG components: loads the document, chunks it, creates 
    embeddings, and stores them in ChromaDB.
    
    Args:
        file_path (str): The path to the document (e.g., 'my_resume.pdf').
        db_directory (str): The local path where the ChromaDB will be stored.
        
    Returns:
        Chroma: The initialized vector store object.
    """
    if not os.path.exists(file_path):
        logging.error(f"Error: File not found at path: {file_path}")
        raise FileNotFoundError(f"Ensure '{file_path}' is in the current directory.")
        
    logging.info(f"Starting RAG initialization for file: {file_path}")

    # 1. Load Document
    try:
        loader = PyPDFLoader(file_path)
        documents = loader.load()
        logging.info(f"Successfully loaded {len(documents)} pages from the document.")
    except Exception as e:
        logging.error(f"Error loading document: {e}")
        raise

    # 2. Split into Chunks (Chunking is key for efficient RAG)
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = text_splitter.split_documents(documents)
    logging.info(f"Document split into {len(chunks)} searchable chunks.")

    # 3. Create Embeddings
    # Using the recommended 'models/embedding-001' for text embeddings
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/embedding-001",
        google_api_key=GEMINI_API_KEY
    )
    logging.info("Gemini Embeddings model initialized.")

    # 4. Store in ChromaDB (Vector Database)
    vector_db = Chroma.from_documents(
        chunks, 
        embeddings, 
        persist_directory=db_directory
    )
    # Persist the database to disk so it's loaded quickly next time
    vector_db.persist()
    logging.info(f"Vector store created and persisted to {db_directory}.")
    
    return vector_db

if __name__ == "__main__":
    # Example usage when running this file directly
    try:
        # NOTE: Make sure to replace "my_resume.pdf" with your actual file name
        vector_store = initialize_rag("my_resume.pdf")
        print("\nRAG initialization complete. Vector store created.")
    except FileNotFoundError as e:
        print(f"\nFATAL ERROR: {e}")
    except Exception as e:
        print(f"\nAn unexpected error occurred during RAG setup: {e}")
