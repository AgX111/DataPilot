from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from agents.etl_analyst import etl_analyst
from agents.sql_analyst import sql_analyst
from models.schema import DataAgentSchema, RouterSchema
from utils.llm_pick import extract_text, pick_llm

llm_router = pick_llm("high").with_structured_output(RouterSchema)

ROUTER_SYSTEM_PROMPT = (
    "Classify the user's request as either 'sql' (querying/analyzing the PostgreSQL database) "
    "or 'etl' (extracting data from an API or transforming CSV/JSON/Parquet files)."
)


def router_node(state: DataAgentSchema) -> dict:
    """Classify the user's query as either 'sql' or 'etl'."""
    message = extract_text(state.messages[-1].content)
    route_response_dict = llm_router.invoke(
        [SystemMessage(content=ROUTER_SYSTEM_PROMPT), HumanMessage(content=message)]
    ).model_dump()
    return {"route_response": route_response_dict["answer"]}


def etl_node(state: DataAgentSchema) -> dict:
    """Delegate ETL requests to the ETL analyst agent."""
    message = extract_text(state.messages[-1].content)
    response = etl_analyst.invoke({"messages": [HumanMessage(content=message)]})
    return {"messages": [response["messages"][-1]]}


def sql_node(state: DataAgentSchema) -> dict:
    """Delegate database query requests to the SQL analyst agent."""
    message = extract_text(state.messages[-1].content)
    input_schema = {
        "messages": [],
        "user_question": message,
        "curated_ques": "",
        "prompt_query_context": "",
        "generated_sql_query": "",
        "is_safe": "No",
        "comments": "",
        "sql_query_execution_result": "",
        "final_answer": "",
    }
    response = sql_analyst.invoke(input_schema)
    return {"messages": [response["messages"][-1]]}


def route_edge(state: DataAgentSchema) -> str:
    if state.route_response == "sql":
        return "sql_node"
    if state.route_response == "etl":
        return "etl_node"
    raise ValueError(f"Invalid route response: {state.route_response}")


data_agent_graph = StateGraph(DataAgentSchema)
data_agent_graph.add_node("router_node", router_node)
data_agent_graph.add_node("etl_node", etl_node)
data_agent_graph.add_node("sql_node", sql_node)

data_agent_graph.add_edge(START, "router_node")
data_agent_graph.add_conditional_edges(
    "router_node",
    route_edge,
    {
        "sql_node": "sql_node",
        "etl_node": "etl_node",
    },
)
data_agent_graph.add_edge("etl_node", END)
data_agent_graph.add_edge("sql_node", END)

data_agent = data_agent_graph.compile()


if __name__ == "__main__":
    response = data_agent.invoke(
        {
            "messages": [
                HumanMessage(
                    content=(
                        "I want to extract the data from the API endpoint "
                        "'https://pokeapi.co/api/v2/pokemon' and save it to data/extract folder in csv format"
                    )
                )
            ],
            "route_response": "",
        }
    )
    print(response)
