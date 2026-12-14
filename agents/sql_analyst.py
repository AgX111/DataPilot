import re

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph

from models.schema import AgentSchema, JudgeSchema
from utils.database import DatabaseUtil, get_db_config
from utils.llm_pick import extract_text, pick_llm


def _strip_sql_fences(sql_text: str) -> str:
    """Remove optional markdown SQL code fences from LLM output."""
    cleaned = sql_text.strip()
    match = re.match(r"^```(?:sql)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else cleaned


def curate_ques(state: AgentSchema) -> dict:
    """Refine the user's question for SQL generation."""
    llm = pick_llm("low")
    response = extract_text(llm.invoke(f"Curate the following question: {state.user_question}").content)
    return {"curated_ques": response, "messages": [HumanMessage(content=response)]}


def prompt_query_context(state: AgentSchema) -> dict:
    """Gather database schema details and build the SQL generation prompt."""
    schema_info = DatabaseUtil(get_db_config()).schema_details("public")

    prompt = f"""
    You are an SQL analyst agent. Your task is to convert the user's natural language
    query into Postgres SQL query that can be executed on the database. You are provided
    with the user's original query and the schema details of the database, including
    table names, column names, data types, and sample data for each table so that
    you can understand the structure of the database and generate an accurate SQL query.
    Unless user explicitly asks for specific number of rows, always limit the output to 10 rows.
    Note - Just generate the SQL query without any explanation or additional text because
    this query will be executed directly on the database. So, the output should be SQL
    ready to be executed without any modifications.

    User's Original Query: {state.curated_ques}

    Database Schema Details:
    {schema_info}
    """
    return {"prompt_query_context": prompt}


def generate_sql(state: AgentSchema) -> dict:
    """Generate a PostgreSQL query from the curated question and schema context."""
    llm = pick_llm("medium")
    raw_sql = extract_text(llm.invoke(state.prompt_query_context).content)
    return {"generated_sql_query": _strip_sql_fences(raw_sql)}


def is_safe_sql(state: AgentSchema) -> dict:
    """Validate that the generated SQL query is read-only and safe to execute."""
    llm_judge = pick_llm("medium").with_structured_output(JudgeSchema)

    prompt = f"""
    You are an SQL Judge for data security. Your task is to determine whether the SQL query is
    safe or not. The SQL query should only be used for data retrieval and should not modify the
    database in any way. Neither the SQL query nor the prompt should contain any SQL commands that can modify the
    database, such as INSERT, UPDATE, DELETE, DROP, ALTER, TRUNCATE, CREATE, or any other commands that can change
    the structure or content of the database. If the SQL query is safe, respond with 'Yes' otherwise respond with
    'No'. Additionally, provide comments explaining your decision.
    Here's the SQL query to evaluate:
    {state.generated_sql_query}
    """

    response = llm_judge.invoke(prompt).model_dump()
    return {"is_safe": response["answer"], "comments": response["comments"]}


def canceled_sql(state: AgentSchema) -> dict:
    """Return a refusal message when the SQL query is deemed unsafe."""
    final_answer = (
        "The generated SQL query was deemed unsafe to execute. "
        f"The reason provided by the judge is: {state.comments}. "
        "Therefore, the SQL query will not be executed."
    )
    return {"final_answer": final_answer, "messages": [AIMessage(content=final_answer)]}


def execute_sql(state: AgentSchema) -> dict:
    """Execute the validated SQL query against PostgreSQL."""
    result = DatabaseUtil(get_db_config()).execute_sql(state.generated_sql_query) or ""
    return {"sql_query_execution_result": result}


def represent_final_answer(state: AgentSchema) -> dict:
    """Format the SQL execution result into a user-friendly final answer."""
    llm = pick_llm("low")

    prompt = f"""
    You are an SQL analyst agent. Your task is to provide a final answer to the user based on the
    execution result of the SQL query and the user's original question. The final answer should be
    concise, clear, and directly address the user's query. Avoid including any SQL code or technical
    details in the final answer. The final answer should be in a user-friendly format that is easy to
    understand. If the execution result is empty or does not provide a clear answer to the user's question, explain this in the final answer.
    Here is the execution result: {state.sql_query_execution_result}
    Here is the user's original question: {state.curated_ques}
    """

    llm_response = extract_text(llm.invoke(prompt).content)
    return {"final_answer": llm_response, "messages": [AIMessage(content=llm_response)]}


sql_agent_graph = StateGraph(AgentSchema)

sql_agent_graph.add_node("curate_ques", curate_ques)
sql_agent_graph.add_node("prompt_query_context", prompt_query_context)
sql_agent_graph.add_node("generate_sql", generate_sql)
sql_agent_graph.add_node("is_safe_sql", is_safe_sql)
sql_agent_graph.add_node("canceled_sql", canceled_sql)
sql_agent_graph.add_node("execute_sql", execute_sql)
sql_agent_graph.add_node("represent_final_answer", represent_final_answer)

sql_agent_graph.add_edge(START, "curate_ques")
sql_agent_graph.add_edge("curate_ques", "prompt_query_context")
sql_agent_graph.add_edge("prompt_query_context", "generate_sql")
sql_agent_graph.add_edge("generate_sql", "is_safe_sql")


def is_safe_sql_edge(state: AgentSchema) -> str:
    return "execute_sql" if state.is_safe.lower() == "yes" else "canceled_sql"


sql_agent_graph.add_conditional_edges(
    "is_safe_sql",
    is_safe_sql_edge,
    {
        "execute_sql": "execute_sql",
        "canceled_sql": "canceled_sql",
    },
)

sql_agent_graph.add_edge("canceled_sql", END)
sql_agent_graph.add_edge("execute_sql", "represent_final_answer")
sql_agent_graph.add_edge("represent_final_answer", END)

sql_analyst = sql_agent_graph.compile()


if __name__ == "__main__":
    input_schema = {
        "messages": [],
        "user_question": "What are the different types of Payment Methods we have in our database",
        "curated_ques": "",
        "prompt_query_context": "",
        "generated_sql_query": "",
        "is_safe": "No",
        "comments": "",
        "sql_query_execution_result": "",
        "final_answer": "",
    }

    sql_analyst_response = sql_analyst.invoke(input_schema)
    print(sql_analyst_response["final_answer"])
