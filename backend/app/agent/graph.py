import asyncio
import logging
from collections.abc import AsyncIterator

from langchain.messages import HumanMessage
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph

from app.agent.errors import AgentError
from app.agent.nodes import call_model, should_continue, tool_node
from app.agent.state import MessagesState

# Steps allowed per question (each model call or tool run is one step)
MAX_STEPS = 25

builder = StateGraph(MessagesState)
builder.add_node("call_model", call_model)
builder.add_node("tool_node", tool_node)
builder.add_edge(START, "call_model")
builder.add_conditional_edges("call_model", should_continue, ["tool_node", END])
builder.add_edge("tool_node", "call_model")

agent = builder.compile()


async def stream_agent(message: str) -> AsyncIterator[tuple]:
    """Run the agent and stream its raw messages. Raises AgentError on failure."""
    try:
        async for chunk, metadata in agent.astream(
            {"messages": [HumanMessage(message)]},
            config={"recursion_limit": MAX_STEPS},
            stream_mode="messages",
        ):
            yield chunk, metadata
    except GraphRecursionError as error:
        raise AgentError("The agent took too many steps without an answer.") from error


async def ask_agent(message: str) -> AsyncIterator[str]:
    """Send one user message to the agent and stream its reply as text.

    Raises AgentError on failure.
    """
    async for chunk, metadata in stream_agent(message):
        # Skip tool results, only stream what the model writes
        if metadata["langgraph_node"] == "call_model" and chunk.text:
            yield chunk.text


async def main() -> None:
    # Terminal check: shows tool results and puts "|" after each streamed piece
    async for chunk, metadata in stream_agent(
        "The user will give the input for name of the country to ask the capital of that country"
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
    try:
        asyncio.run(main())
    except AgentError as error:
        raise SystemExit(f"\nError: {error}")
