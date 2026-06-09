import os
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage

# আমাদের document
document = """
Artificial Intelligence (AI) is transforming industries worldwide.
RAG stands for Retrieval Augmented Generation.
RAG systems retrieve relevant documents and use them to generate accurate answers.
LangChain is a framework for building LLM applications.
Vector databases store text as numbers called embeddings.
Embeddings allow similarity search across large documents.
Agents are AI systems that can take actions and make decisions.
LangGraph is used to build multi-step agentic workflows.
"""

# User এর question
question = "What is RAG and how does it work?"

llm = ChatGroq(
    api_key=os.environ.get("GROQ_API_KEY"),
    model="llama-3.3-70b-versatile"
)

messages = [
    SystemMessage(content=f"You are an expert. Answer only based on this document:\n{document}"),
    HumanMessage(content=question)
]

response = llm.invoke(messages)
print("Question:", question)
print("\nAnswer:", response.content)
