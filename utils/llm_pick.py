from typing import Any

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

LEVEL_CONFIGS: dict[str, dict[str, Any]] = {
    "low": {"model": "gemini-3.5-flash-lite", "reasoning_effort": "minimal", "max_output_tokens": 1024},
    "medium": {"model": "gemini-3.5-flash-lite", "reasoning_effort": "low", "max_output_tokens": 3072},
    "high": {"model": "gemini-3.5-flash-lite", "reasoning_effort": "medium"},
}


def pick_llm(level: str) -> ChatGoogleGenerativeAI:
    """
    Picks the appropriate Gemini LLM based on the provided level.

    Args:
        level (str): The level of the LLM to pick. Can be "low", "medium", or "high".

    Returns:
        ChatGoogleGenerativeAI: The configured LLM instance.
    """
    normalized = level.lower()
    if normalized == "claude":
        normalized = "high"

    if normalized not in LEVEL_CONFIGS:
        raise ValueError("Invalid level provided. Please choose from 'low', 'medium', or 'high'.")

    return ChatGoogleGenerativeAI(
        temperature=0,
        **LEVEL_CONFIGS[normalized],
    )


def extract_text(content: str | list[Any]) -> str:
    """Normalize LangChain/Gemini message content (str or content-block list) to a plain string."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and "text" in block:
                parts.append(str(block["text"]))
        return "".join(parts)
    return str(content)


if __name__ == "__main__":
    llm_obj = pick_llm("high")
    print(extract_text(llm_obj.invoke("Capital of France?").content))
