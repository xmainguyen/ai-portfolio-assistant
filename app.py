# app.py
# --------------------------------------------------------------------------------
# Phase 2: Create the Streamlit UI
# This script sets up the web interface, manages chat history, and calls the 
# RAG chain to generate grounded answers using the Gemini LLM.
# --------------------------------------------------------------------------------
import streamlit as st
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import RetrievalQA
from rag_processor import initialize_rag # Import the RAG initialization function

# --- Setup and Initialization ---
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

st.set_page_config(
    page_title="Ask Me Anything: AI Portfolio",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# Define the resume path. This MUST match the file you placed in the folder.
RESUME_FILE_PATH = "my_resume.pdf"

# Initialize Chat Model and RAG Chain (using Streamlit's caching for speed)
# @st.cache_resource is used to prevent re-running this expensive function 
# every time the script reruns.
@st.cache_resource
def initialize_qa_chain(file_path):
    """Initializes the vector store and the RetrievalQA chain."""
    try:
        # 1. Initialize the Vector DB using the function from rag_processor.py
        vector_db = initialize_rag(file_path)
        
        # 2. Initialize the LLM (Using gemini-pro for high-quality reasoning)
        llm = ChatGoogleGenerativeAI(
            model="gemini-pro", 
            temperature=0.3, # A lower temperature makes the AI's response more focused
            google_api_key=GEMINI_API_KEY
        )
        
        # 3. Define the RAG Chain to combine LLM with the vector store
        # search_kwargs={"k": 3} means it will retrieve the top 3 relevant chunks
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm, 
            retriever=vector_db.as_retriever(search_kwargs={"k": 3}), 
            chain_type="stuff" # 'stuff' chains put all relevant context into the prompt
        )
        return qa_chain
    except FileNotFoundError:
        st.error(f"FATAL: The file '{RESUME_FILE_PATH}' was not found. Please place it in the project folder and rerun the app.")
        return None
    except Exception as e:
        st.error(f"An error occurred during initialization: {e}")
        return None

# Attempt to initialize the QA chain
qa_chain = initialize_qa_chain(RESUME_FILE_PATH)

# --- Streamlit UI ---
st.title("🤖 [Your Name]'s AI Portfolio Assistant")
st.markdown("---")
st.subheader(f"Ask me about my skills, projects, and Google AI Essentials Specialization!")

if qa_chain:
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {"role": "assistant", "content": f"Hello! I'm here to answer any questions about my background based on **{RESUME_FILE_PATH}**. Try asking about 'Prompt Engineering' or 'my last project'."}
        ]

    # Display existing messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Handle user input
    if prompt := st.chat_input("Ask a question about my resume..."):
        # Add user message to history
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking... Querying RAG system..."):
                try:
                    # Call the RAG chain
                    response = qa_chain.invoke({"query": prompt})
                    
                    # Extract and display the answer
                    ai_response = response["result"]
                    st.markdown(ai_response)
                    
                    # Append AI response to history
                    st.session_state.messages.append({"role": "assistant", "content": ai_response})
                except Exception as e:
                    error_message = f"I'm sorry, an error occurred while processing your request: {e}"
                    st.error(error_message)
                    st.session_state.messages.append({"role": "assistant", "content": error_message})
else:
    # Display message if initialization failed
    st.info("RAG system failed to initialize. Please check the console for errors and ensure your API key and file path are correct.")
