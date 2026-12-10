from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

LEVEL_CONFIGS: dict[str, dict[str, int]] = {
    "low": {"max_output_tokens": 1024},
    "medium": {"max_output_tokens": 3072},
    "high": {},
}


def pick_llm(level: str) -> ChatGoogleGenerativeAI:
    """
    Picks the appropriate LLM based on the provided level.

    Args:
        level (str): The level of the LLM to pick. Can be "low", "medium", or "high".

    Returns:
        ChatGoogleGenerativeAI: The configured LLM instance.
    """
    normalized = level.lower()
    if normalized not in LEVEL_CONFIGS:
        raise ValueError("Invalid level provided. Please choose from 'low', 'medium', or 'high'.")

    if normalized == "low":
        return ChatGoogleGenerativeAI(
            model="gemini-3.5-flash-lite",
            temperature=0,
            **LEVEL_CONFIGS[normalized],
        )
    elif normalized == "medium":
        return ChatGoogleGenerativeAI(
            model="gemini-3.5-flash-lite",
            temperature=0,
            **LEVEL_CONFIGS[normalized],
        )
    elif normalized == "high":
        return ChatGoogleGenerativeAI(
            model="gemini-3.5-flash-lite",
            temperature=0,
            **LEVEL_CONFIGS[normalized],
        )   
    else:
        raise ValueError("Invalid level provided. Please choose from 'low', 'medium', or 'high'.")


if __name__ == "__main__":
    llm_obj = pick_llm("high")  # Example usage, you can change the level as needed
    print(llm_obj.invoke("Capital of France?"))  # Example invocation, replace with your prompt
