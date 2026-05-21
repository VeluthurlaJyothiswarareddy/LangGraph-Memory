import operator
import os
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.mongodb import MongoDBSaver
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv

load_dotenv()

model = ChatGroq(model="llama-3.3-70b-versatile")

# define State (Shared Memory)
class MessageState(TypedDict):
    messages: Annotated[list, operator.add]
    llm_calls: int

# define the Node
def chatbot_node(state: MessageState):
    messages = state['messages']
    prompt = [("system", "You have long-term memory via MongoDB.")] + messages
    response = model.invoke(prompt)
    return {"messages": [response], "llm_calls": state.get("llm_calls", 0) + 1}

# build the Graph
builder = StateGraph(MessageState)
builder.add_node("chatbot", chatbot_node)
builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)

# setup Long-Term Memory (MongoDB)
MONGODB_URI = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
MONGODB_DB_NAME = os.getenv("MONGODB_DB_NAME", "langgraph_memory")

# compile with MongoDB Checkpointer
# mongoDBSaver.from_conn_string returns a context manager that closes cleanly.
with MongoDBSaver.from_conn_string(MONGODB_URI, db_name=MONGODB_DB_NAME) as checkpointer:
    app = builder.compile(checkpointer=checkpointer)

    # 7. Execute with a Persistent Thread ID
    config = {"configurable": {"thread_id": "user_101"}}

    # Interaction 1: Storing information
    # input_1 = {"messages": [HumanMessage(content="My favorite language is Python")], "llm_calls": 0}
    # output = app.invoke(input_1, config)
    # print("AI:", output['messages'][-1].content)


    # Interaction 2: Retrieving information (Even if Interaction 1 is commented out later)
    input_2 = {"messages": [HumanMessage(content="What is my favorite sport?")]}
    output = app.invoke(input_2, config)
    print("AI:", output['messages'][-1].content)
