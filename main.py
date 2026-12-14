import sys

from langchain_core.messages import HumanMessage

from agents.data_agent import data_agent


def main() -> None:
    query = (
        " ".join(sys.argv[1:])
        if len(sys.argv) > 1
        else "I want to extract the data from the API endpoint 'https://pokeapi.co/api/v2/pokemon' and save it to data/extract folder in csv format"
    )
    response = data_agent.invoke(
        {
            "messages": [HumanMessage(content=query)],
            "route_response": "",
        }
    )
    print(response)


if __name__ == "__main__":
    main()
