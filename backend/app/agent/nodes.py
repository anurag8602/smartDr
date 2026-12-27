import logging
from typing import Literal

from langchain_core.messages import AnyMessage, SystemMessage
from langgraph.graph import END

from app.agent.prompts import SYSTEM_PROMPT
from app.agent.state import MessagesState
from app.agent.tools import model_with_tools, tools_by_name

logger = logging.getLogger(__name__)


def format_message(message: AnyMessage) -> str:
    """Format a message as one log line, including any tool calls."""
    line = f"  {message.type}: {message.text!r}"
    for call in getattr(message, "tool_calls", []):
        line += f" -> {call['name']}({call['args']})"
    return line


async def call_model(state: MessagesState) -> dict:
    """Send the conversation to the model and add its reply to the state."""
    messages = [SystemMessage(SYSTEM_PROMPT), *state["messages"]]
    llm_calls = state.get("llm_calls", 0) + 1

    logger.info(
        "LLM call %d input:\n%s", llm_calls, "\n".join(map(format_message, messages))
    )
    response = await model_with_tools.ainvoke(messages)
    logger.info("LLM call %d output:\n%s", llm_calls, format_message(response))

    return {"messages": [response], "llm_calls": llm_calls}


async def tool_node(state: MessagesState) -> dict:
    """Run the tools the model asked for and add their results to the state."""
    results = []
    for tool_call in state["messages"][-1].tool_calls:
        tool = tools_by_name[tool_call["name"]]
        results.append(await tool.ainvoke(tool_call))
    return {"messages": results}


def should_continue(state: MessagesState) -> Literal["tool_node", "__end__"]:
    """Go to the tool node if the model asked for a tool, otherwise finish."""
    if state["messages"][-1].tool_calls:
        return "tool_node"
    return END
