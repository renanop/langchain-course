from langchain_classic import hub
from dotenv import load_dotenv
load_dotenv()
from langchain_classic.agents import AgentExecutor
from langchain_classic.agents.react.agent import create_react_agent
from langchain_tavily import TavilySearch
from langchain_openai import ChatOpenAI
from datetime import date, timedelta

# Stuff
tools = [TavilySearch()]
llm = ChatOpenAI(model="gpt-4.1", temperature=0)
react_prompt = hub.pull("hwchase17/react")
agent = create_react_agent(
    llm=llm,
    tools=tools,
    prompt=react_prompt
)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
chain=agent_executor
today_str = date.today().strftime("%Y-%m-%d")
future_date_str = (date.today() + timedelta(days=7)).strftime("%Y-%m-%d")


def main():
    print("Hello from langchain-course!")
    result = chain.invoke(
        input={
            "input": f"Search for the cheapest bus tickets from Rio de Janeiro - Brasil, to the city of Muriaé, in the state Minas Gerais, Brazil between dates {today_str} and {future_date_str} on the clickbus website. In your answer, specify which specific day has the lowest price at the time of your search, how much that cheapest ticket cost and at which time and date the bus will departure. Also, provide the specific link for the buying webpage for the cheapest ticket you identified."
        }
    )

    print(result)

if __name__ == "__main__":
    main()