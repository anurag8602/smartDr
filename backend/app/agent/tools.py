from langchain.tools import tool

from app.agent.llm import llm

CAPITALS = {
    "india": "New Delhi",
    "us": "Washington, D.C.",
    "usa": "Washington, D.C.",
    "united states": "Washington, D.C.",
    "united states of america": "Washington, D.C.",
}


@tool
def ask_user() -> str:
    """Ask the user which country they want to know the capital of.

    If the user has not named a country, call this first, wait for the answer,
    then call get_capital with it.
    """
    return input("\nWhich country's capital do you want to know? ")


@tool
def get_capital(country: str) -> str:
    """Get the capital of a country.

    Args:
        country: Name of the country
    """
    return CAPITALS.get(country.strip().lower().replace(".", ""), "No idea")


# Augment the LLM with tools
tools = [ask_user, get_capital]
tools_by_name = {tool.name: tool for tool in tools}
model_with_tools = llm.bind_tools(tools)
