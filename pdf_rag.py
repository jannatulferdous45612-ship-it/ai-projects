import os
# -*- coding: utf-8 -*-
from fpdf import FPDF
from pypdf import PdfReader
from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.messages import HumanMessage, SystemMessage

# Step 1: PDF বানাও
pdf = FPDF()
pdf.add_page()
pdf.set_font("Helvetica", size=12)
lines = [
    "Artificial Intelligence is transforming the world.",
    "RAG stands for Retrieval Augmented Generation.",
    "LangChain is a framework for building LLM applications.",
    "LangGraph helps build multi-step agentic workflows.",
    "Vector databases store embeddings for similarity search.",
    "Agents can use tools to complete complex tasks.",
    "Python is the most popular language for AI development.",
    "Groq provides fast LLM inference for developers.",
]
for line in lines:
    pdf.cell(0, 10, line, ln=True)
pdf.output("test.pdf")
print("PDF created.")

# Step 2: PDF পড়ো
reader = PdfReader("test.pdf")
text = ""
for page in reader.pages:
    text += page.extract_text()

chunks = [s.strip() for s in text.split(".") if len(s.strip()) > 20]
print(f"Chunks: {len(chunks)}")

# Step 3: Vector store বানাও
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = FAISS.from_texts(chunks, embeddings)

# Step 4: Question answer করো
question = "What is LangGraph?"
results = vectorstore.similarity_search(question, k=2)
context = "\n".join([r.page_content for r in results])

llm = ChatGroq(
    api_key=os.environ.get("GROQ_API_KEY"),
    model="llama-3.3-70b-versatile"
)

messages = [
    SystemMessage(content=f"Answer based only on this context:\n{context}"),
    HumanMessage(content=question)
]

response = llm.invoke(messages)
print("\nQuestion:", question)
print("Answer:", response.content)
