# LangGraph Memory Examples

Small Python examples that demonstrate how to add memory to a LangGraph chatbot using Groq-hosted chat models.

The project contains two examples:

- `Short_term_memory.py`: uses LangGraph's in-memory checkpointer to remember conversation state during the current Python process.
- `long_term_memory.py`: uses MongoDB as a persistent checkpointer so memory can survive process restarts.

## Project Structure

```text
.
├── Short_term_memory.py
├── long_term_memory.py
├── .env
└── .gitignore
```

## Requirements

- Python 3.10+
- Groq API key
- MongoDB running locally or a MongoDB connection string, only required for `long_term_memory.py`

Python packages used by the examples:

```bash
pip install langgraph langchain-groq langchain-core python-dotenv pymongo
```

## Environment Variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
MONGODB_URI=mongodb://localhost:27017
MONGODB_DB_NAME=langgraph_memory
```

`MONGODB_URI` and `MONGODB_DB_NAME` are optional for the short-term memory example. The long-term memory script defaults to:

```env
MONGODB_URI=mongodb://localhost:27017
MONGODB_DB_NAME=langgraph_memory
```

## Short-Term Memory

Run:

```bash
python Short_term_memory.py
```

This script:

1. Builds a simple LangGraph chatbot.
2. Compiles it with `InMemorySaver`.
3. Sends two messages using the same `thread_id`.
4. Shows that the assistant can use memory from the earlier message in the same thread.

Because the checkpointer is in memory, the saved conversation state is lost when the Python process exits.

## Long-Term Memory

Start MongoDB first, then run:

```bash
python long_term_memory.py
```

This script:

1. Builds the same basic LangGraph chatbot flow.
2. Compiles it with `MongoDBSaver`.
3. Uses a persistent `thread_id`.
4. Stores and retrieves conversation checkpoints from MongoDB.

To store new information, uncomment the first interaction block in `long_term_memory.py`, run the script once, then comment it again and run the retrieval prompt.

## How It Works

Both examples define a shared `MessageState`:

```python
class MessageState(TypedDict):
    messages: Annotated[list, operator.add]
    llm_calls: int
```

The `messages` field uses `operator.add` so LangGraph appends new messages to the existing message list. The graph contains a single `chatbot` node that sends the conversation history to `ChatGroq` and returns the model response.

Memory is enabled when the graph is compiled with a checkpointer:

```python
app = builder.compile(checkpointer=memory)
```

The `thread_id` in the config tells LangGraph which conversation history to load and update.

## Notes

- Keep `.env` out of source control because it contains secrets.
- Use different `thread_id` values for different users or conversations.
- Use the in-memory saver for demos and local experimentation.
- Use MongoDB or another persistent checkpointer when conversation state must survive restarts.
