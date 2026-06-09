import os
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage

llm = ChatGroq(
    api_key=os.environ.get("GROQ_API_KEY"),
    model="llama-3.3-70b-versatile"
)

messages = [
    SystemMessage(content="You are a helpful assistant."),
    HumanMessage(content="What is RAG in AI?")
]

response = llm.invoke(messages)
print(response.content)
