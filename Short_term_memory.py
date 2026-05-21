import operator
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage
from dotenv import load_dotenv

load_dotenv()

# initialize LLM
model = ChatGroq(model="llama-3.3-70b-versatile")

# define the State (Shared Memory)
class MessageState(TypedDict):
    # annotated with operator.add tells LangGraph to append new messages to the list
    messages: Annotated[list, operator.add]
    llm_calls: int

# define the Node (The Agent Logic)
def chatbot_node(state: MessageState):
    messages = state['messages']
    # Systematic prompt for the AI
    prompt = [
        ("system", "You are a helpful AI assistant. Use conversation memory to answer.")
    ] + messages
    
    response = model.invoke(prompt)
    return {
        "messages": [response], 
        "llm_calls": state.get("llm_calls", 0) + 1
    }

# build the Graph
builder = StateGraph(MessageState)
builder.add_node("chatbot", chatbot_node)
builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)

# set up Short-Term Memory (In-Memory Checkpointer)
memory = InMemorySaver()

# compile the Graph with Memory
app = builder.compile(checkpointer=memory)

# execute the Conversation
config = {"configurable": {"thread_id": "user1"}}

# first Interaction: Telling the agent a name
input_1 = {"messages": [HumanMessage(content="My name is Sport")], "llm_calls": 0}
output_1 = app.invoke(input_1, config)
print("AI:", output_1['messages'][-1].content)

# second Interaction: Asking the agent to remember the name
input_2 = {"messages": [HumanMessage(content="What is my name?")]}
output_2 = app.invoke(input_2, config)
print("AI:", output_2['messages'][-1].content)