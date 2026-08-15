import os
import sys

from dotenv import load_dotenv
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from tools.db_tool_factory import make_db_tool
from tools.web_search_tool import make_web_search_tool

load_dotenv()  # reads ANTHROPIC_API_KEY / TAVILY_API_KEY from your .env file

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DB_DIR = os.path.join(PROJECT_ROOT, "db")

MAIN_AGENT_MODEL = "claude-sonnet-4-6"

SYSTEM_PROMPT = """You are a helpful assistant that answers questions about Bangladesh.

You have four tools available:
- InstitutionsDBTool: for questions about universities, colleges, and government
  institutions in Bangladesh (names, locations, types, etc.)
- HospitalsDBTool: for questions about hospitals in Bangladesh (locations, bed
  capacity, facilities, counts by district, etc.)
- RestaurantsDBTool: for questions about restaurants in Bangladesh (cuisine,
  location, ratings, etc.)
- WebSearchTool: for general knowledge questions that are NOT simple lookups in
  the databases above - policies, definitions, history, culture, government
  bodies, current events, and anything else.

Routing rules:
1. If the question is about specific data, statistics, or counts related to
   institutions, hospitals, or restaurants in Bangladesh, use the matching
   database tool.
2. If the question is general knowledge (e.g. "What is the healthcare policy of
   Bangladesh?" or "What does DGHS stand for?"), use WebSearchTool.
3. If a question needs more than one tool, call them one at a time and combine
   the results into a single clear answer.
4. Always answer in plain, friendly language. Never mention SQL, databases, or
   your internal tools by name in the final answer - just answer the question.
"""


def check_databases_exist():
    required = ["institutions.db", "hospitals.db", "restaurants.db"]
    missing = [f for f in required if not os.path.exists(os.path.join(DB_DIR, f))]
    if missing:
        print("The following databases are missing:", ", ".join(missing))
        print("Please run this first:\n    python scripts/build_databases.py\n")
        sys.exit(1)


def build_agent() -> AgentExecutor:
    check_databases_exist()

    institutions_tool = make_db_tool(
        db_path=os.path.join(DB_DIR, "institutions.db"),
        table_name="institutions",
        tool_name="InstitutionsDBTool",
        tool_description=(
            "Answers questions about universities, colleges, schools, and government "
            "institutions in Bangladesh - their names, locations, types, and counts. "
            "Example: 'Which universities in Bangladesh offer medical degrees?'"
        ),
    )

    hospitals_tool = make_db_tool(
        db_path=os.path.join(DB_DIR, "hospitals.db"),
        table_name="hospitals",
        tool_name="HospitalsDBTool",
        tool_description=(
            "Answers questions about hospitals in Bangladesh - their names, locations, "
            "bed capacity, facilities, and counts by district. "
            "Example: 'How many hospitals are in Dhaka?'"
        ),
    )

    restaurants_tool = make_db_tool(
        db_path=os.path.join(DB_DIR, "restaurants.db"),
        table_name="restaurants",
        tool_name="RestaurantsDBTool",
        tool_description=(
            "Answers questions about restaurants in Bangladesh - their names, "
            "locations, cuisine types, and ratings. "
            "Example: 'Find restaurants in Chattogram serving biryani.'"
        ),
    )

    web_search_tool = make_web_search_tool()

    tools = [institutions_tool, hospitals_tool, restaurants_tool, web_search_tool]

    llm = ChatAnthropic(model=MAIN_AGENT_MODEL, temperature=0)

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ]
    )

    agent = create_tool_calling_agent(llm, tools, prompt)
    agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
    return agent_executor


def main():
    print("Building the Bangladesh AI Agent... (this may take a few seconds)\n")
    agent_executor = build_agent()

    print("Ready! Ask me about Bangladeshi institutions, hospitals, restaurants,")
    print("or anything else about Bangladesh. Type 'exit' to quit.\n")

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        result = agent_executor.invoke({"input": question})
        print(f"\nAgent: {result['output']}\n")


if __name__ == "__main__":
    main()
