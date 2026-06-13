AI Projects

A collection of small projects built while learning LLM application development with Python, LangChain, and LangGraph. Each project builds on the previous one, starting from a basic API call and ending with a full PDF-based RAG pipeline.

Tech Stack


Python
Groq API (Llama 3.3 70B)
LangChain / LangChain-Groq
FAISS (vector database)
HuggingFace Embeddings
LangGraph


Projects

1. learn.py

Basic introduction to making LLM API calls with Python. Covers functions, requests, and working with JSON responses.

2. rag.py

A simple Retrieval Augmented Generation (RAG) setup. Retrieves relevant context from a small text collection and passes it to the LLM to generate grounded answers.

3. vector_rag.py

RAG with a FAISS vector database. Text is converted into embeddings using HuggingFace models, stored in FAISS, and retrieved using similarity search before being passed to the LLM.

4. agent.py

An agentic AI setup where the LLM can call external tools, including a calculator and a word counter, to complete tasks that require more than text generation.

5. langgraph_agent.py

A multi-step agent workflow built with LangGraph, demonstrating how to structure agentic logic as a graph of connected steps.

6. pdf_rag.py

An end-to-end PDF RAG pipeline. Creates a PDF, extracts and chunks its text, generates embeddings, stores them in a vector database, and answers questions based on the PDF content.

Setup


Clone the repository
Install dependencies:


   pip install langchain langchain-groq langchain-community faiss-cpu sentence-transformers


Set your Groq API key as an environment variable:


   export GROQ_API_KEY="your_key_here"


Run any project file:


   python rag.py

Notes

These projects were built as part of a hands-on learning process for transitioning into AI/LLM application development, with a focus on understanding RAG pipelines and agentic workflows from the ground up.
