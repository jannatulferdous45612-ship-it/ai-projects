import os
# -*- coding: utf-8 -*-
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langgraph.graph import StateGraph, END
from typing import TypedDict

class AgentState(TypedDict):
    messages: list
    result: str

@tool
def calculate(expression: str) -> str:
    """Calculate a mathematical expression."""
    try:
        return str(eval(expression))
    except:
        return "Invalid"

@tool
def summarize(text: str) -> str:
    """Summarize a text in one sentence."""
    words = text.split()
    return f"Text has {len(words)} words: {' '.join(words[:5])}..."

llm = ChatGroq(
    api_key=os.environ.get("GROQ_API_KEY"),
    model="llama-3.3-70b-versatile"
)

llm_with_tools = llm.bind_tools([calculate, summarize])

def agent_node(state: AgentState):
    question = state["messages"][-1]
    response = llm_with_tools.invoke(question)
    if response.tool_calls:
        tool_call = response.tool_calls[0]
        name = tool_call["name"]
        args = tool_call["args"]
        if name == "calculate":
            result = calculate.invoke(args)
        elif name == "summarize":
            result = summarize.invoke(args)
        else:
            result = "Unknown tool"
        return {"result": f"Tool: {name}, Result: {result}"}
    else:
        return {"result": response.content}

graph = StateGraph(AgentState)
graph.add_node("agent", agent_node)
graph.set_entry_point("agent")
graph.add_edge("agent", END)
app = graph.compile()

result = app.invoke({
    "messages": ["Calculate 1100 * 365"],
    "result": ""
})

print("LangGraph Result:", result["result"])
