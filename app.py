import streamlit as st
from langchain_core.messages import HumanMessage

from agents.data_agent import data_agent
from utils.llm_pick import extract_text

st.set_page_config(page_title="Data Pilot", page_icon="🤖", layout="centered")
st.title("Data Pilot")
st.caption("Ask a database question (SQL) or request an API/file pipeline (ETL).")

with st.form("query_form"):
    query = st.text_area(
        "Your request",
        placeholder="e.g. What are the top 5 cities by number of users?",
        height=100,
    )
    submitted = st.form_submit_button("Run", type="primary")

if submitted:
    if not query.strip():
        st.warning("Please enter a query.")
    else:
        with st.spinner("Running agent..."):
            try:
                response = data_agent.invoke(
                    {
                        "messages": [HumanMessage(content=query.strip())],
                        "route_response": "",
                    }
                )
                route = response.get("route_response", "").upper()
                answer = extract_text(response["messages"][-1].content)

                if route:
                    st.info(f"Routed to: **{route} Agent**")
                st.markdown(answer)
            except Exception as e:
                st.error(f"Error: {e}")
