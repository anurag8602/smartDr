from langchain_openai import ChatOpenAI

from app.core.config import MODEL_API_KEY, MODEL_BASE_API, MODEL_NAME

llm = ChatOpenAI(
    model=MODEL_NAME,
    base_url=MODEL_BASE_API,
    api_key=MODEL_API_KEY,
    timeout=60,
)
