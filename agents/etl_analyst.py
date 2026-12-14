import re

from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph

from models.schema import ETLAgentSchema
from utils.etl_tools import ETLTools
from utils.llm_pick import extract_text, pick_llm


def _strip_python_fences(code_text: str) -> str:
    """Remove optional markdown Python code fences from LLM output."""
    cleaned = code_text.strip()
    match = re.match(r"^```(?:python)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else cleaned


@tool
def extract_load_tool(url: str, output_folder: str, format: str) -> str:
    """
    This tool extracts the data from the API (url) and loads it into the
    desired location (output_folder).

    Args:
        url (str): The API endpoint from which to extract data.
        output_folder (str): The folder where the extracted data will be saved.
        format (str): The format in which to save the extracted data (csv, json, parquet).

    Returns:
        str: A message indicating the success or failure of the operation.
    """
    return ETLTools().extract_load(url, output_folder, format)


@tool
def transform_load_tool(
    input_file_path: str,
    output_folder: str,
    output_format: str,
    user_question: str,
) -> str:
    """
    This tool transforms the data from the specified file and loads it into the
    desired location (output_folder).

    Args:
        input_file_path (str): The path to the file containing the data to be transformed.
        output_folder (str): The folder where the transformed data will be saved.
        output_format (str): The format in which to save the transformed data (csv, json, parquet).
        user_question (str): The transformation instructions from the user.

    Returns:
        str: A message indicating the success or failure of the operation.
    """
    etl_tools = ETLTools()
    top_3_rows = etl_tools.transform_load_context(input_file_path)

    llm = pick_llm("high")
    prompt = f"""
    You are a Python Data Analyst who uses Pandas to analyze data.
    You need to provide only the Pandas Code that will help to perform the right ETL operations on the data stored in the file: {input_file_path}
    as per the user's question. Do not provide any explanation or comments, only
    the code should be provided. The code should be in a format that can be executed
    in a Python environment with Pandas installed.
    Don't write anything else than Pandas Code.

    Create the Pandas Dataframe from the data stored in the file: {input_file_path} and then
    write the code to transform and save the data at {output_folder} in {output_format} format.
    Here's the user's question: {user_question}
    Here's the context of the data you will be analyzing:
    {top_3_rows}
    """

    response_text = extract_text(llm.invoke(prompt).content)
    pandas_code = _strip_python_fences(response_text)
    results = etl_tools.execute_code(pandas_code)

    return (
        f"The data is transformed and saved at {output_folder} in {output_format} format.\n\n"
        f"Pandas Code Executed:\n{pandas_code}\n\n"
        f"Execution Result:\n{results}"
    )


tools = [extract_load_tool, transform_load_tool]
llm_bind = pick_llm("high").bind_tools(tools)

ETL_SYSTEM_PROMPT = (
    "You are a Python Data Analyst who has access to tools that can extract and load, "
    "and transform and load data. Perform the right ETL operations as per the user's question. "
    "Once the operation is performed, inform the user clearly."
)


def llm_node(state: ETLAgentSchema) -> dict:
    """Invoke the tool-bound Gemini model on the current conversation."""
    messages = [SystemMessage(content=ETL_SYSTEM_PROMPT), *state.messages]
    final_answer = llm_bind.invoke(messages)
    return {"messages": [final_answer]}


def tool_node(state: ETLAgentSchema) -> dict:
    """Execute any tool calls requested by the LLM."""
    tools_by_name = {t.name: t for t in tools}
    tool_calls = state.messages[-1].tool_calls

    tools_results = []
    for tool_call in tool_calls:
        selected_tool = tools_by_name[tool_call["name"]]
        observation = selected_tool.invoke(tool_call["args"])
        tools_results.append(ToolMessage(content=str(observation), tool_call_id=tool_call["id"]))

    return {"messages": tools_results}


def is_tool_call(state: ETLAgentSchema) -> str:
    return "tool_node" if state.messages[-1].tool_calls else "end"


etl_analyst_graph = StateGraph(ETLAgentSchema)
etl_analyst_graph.add_node("llm_node", llm_node)
etl_analyst_graph.add_node("tool_node", tool_node)

etl_analyst_graph.add_edge(START, "llm_node")
etl_analyst_graph.add_conditional_edges(
    "llm_node",
    is_tool_call,
    {
        "tool_node": "tool_node",
        "end": END,
    },
)
etl_analyst_graph.add_edge("tool_node", "llm_node")

etl_analyst = etl_analyst_graph.compile()


if __name__ == "__main__":
    response = etl_analyst.invoke(
        {
            "messages": [
                HumanMessage(
                    content=(
                        "I want to extract the data from the API endpoint "
                        "'https://pokeapi.co/api/v2/pokemon' and save it to data/extract folder in csv format"
                    )
                )
            ]
        }
    )
    print(extract_text(response["messages"][-1].content))
