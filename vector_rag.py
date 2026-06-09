import os
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

documents = [
    "RAG stands for Retrieval Augmented Generation. It retrieves relevant documents to generate accurate answers.",
    "LangChain is a framework for building LLM-powered applications and agents.",
    "Vector databases store text as numerical embeddings for similarity search.",
    "LangGraph is used to build multi-step agentic workflows with LLMs.",
    "Embeddings convert text into numbers so computers can find similar content.",
    "Agents are AI systems that can take actions, use tools, and make decisions.",
]

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = FAISS.from_texts(documents, embeddings)

question = "What is LangGraph?"
results = vectorstore.similarity_search(question, k=2)
context = "\n".join([r.page_content for r in results])

print("Retrieved context:")
print(context)
print("\n---")

llm = ChatGroq(
    api_key=os.environ.get("GROQ_API_KEY"),
    model="llama-3.3-70b-versatile"
)

messages = [
    SystemMessage(content=f"Answer based only on this context:\n{context}"),
    HumanMessage(content=question)
]

response = llm.invoke(messages)
print("Answer:", response.content)
