import asyncio
import logging
from collections.abc import AsyncIterator

from langchain.messages import HumanMessage
from langgraph.graph import END, START, StateGraph

from app.agent.nodes import call_model, should_continue, tool_node
from app.agent.state import MessagesState

builder = StateGraph(MessagesState)
builder.add_node("call_model", call_model)
builder.add_node("tool_node", tool_node)
builder.add_edge(START, "call_model")
builder.add_conditional_edges("call_model", should_continue, ["tool_node", END])
builder.add_edge("tool_node", "call_model")

agent = builder.compile()


async def ask_agent(message: str) -> AsyncIterator[str]:
    """Send one user message to the agent and stream its reply as text."""
    async for chunk, metadata in agent.astream(
        {"messages": [HumanMessage(message)]},
        stream_mode="messages",
    ):
        # Skip tool results, only stream what the model writes
        if metadata["langgraph_node"] == "call_model" and chunk.text:
            yield chunk.text


async def main() -> None:
    # Terminal check: shows tool results and puts "|" after each streamed piece
    async for chunk, metadata in agent.astream(
        {"messages": [HumanMessage("The user will give the input for name of the country to ask the capital of that country")]},
        stream_mode="messages",
    ):
        for call in getattr(chunk, "tool_call_chunks", []):
            if call["name"]:
                print(f"[llm] wants to call {call['name']}", flush=True)
        if metadata["langgraph_node"] == "tool_node":
            print(f"[tool] {chunk.name} -> {chunk.text}", flush=True)
        elif chunk.text:
            print(chunk.text, end="|", flush=True)
    print()


if __name__ == "__main__":
    logging.basicConfig(format="\n%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("app").setLevel(logging.INFO)
    asyncio.run(main())
