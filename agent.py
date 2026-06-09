import os
from langchain_groq import ChatGroq
from langchain_core.tools import tool

# Tools বানাও
@tool
def get_word_count(text: str) -> str:
    """Count the number of words in a text."""
    return str(len(text.split()))

@tool
def calculate(expression: str) -> str:
    """Calculate a mathematical expression like 5 + 3 or 10 * 4."""
    try:
        result = eval(expression)
        return str(result)
    except:
        return "Invalid expression"

# LLM setup
llm = ChatGroq(
    api_key=os.environ.get("GROQ_API_KEY"),
    model="llama-3.3-70b-versatile"
)

llm_with_tools = llm.bind_tools([get_word_count, calculate])

# AI কে question করো
question = "How many words are in 'I want to earn 1100 dollars per day'? Then calculate 1100 * 30."

response = llm_with_tools.invoke(question)

# Tool calls দেখাও
print("Tool calls AI made:")
for tool_call in response.tool_calls:
    print(f"  Tool: {tool_call['name']}")
    print(f"  Input: {tool_call['args']}")
    
    # Tool execute করো
    if tool_call['name'] == 'get_word_count':
        result = get_word_count.invoke(tool_call['args'])
    elif tool_call['name'] == 'calculate':
        result = calculate.invoke(tool_call['args'])
    
    print(f"  Result: {result}\n")





