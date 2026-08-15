from langchain_community.utilities import SQLDatabase
from langchain_anthropic import ChatAnthropic
from langchain_core.tools import Tool

# Model used for the "thinking" steps inside each tool (SQL writing + summarizing).
# You can swap this for a smaller/cheaper model if you like.
TOOL_MODEL_NAME = "claude-sonnet-4-6"


SQL_WRITER_PROMPT = """You are a careful SQLite expert.

Here is the schema of the ONLY table you may query:
{schema}

Write a single SQLite SELECT query that answers the user's question below.

Rules:
- Only use the table/columns shown in the schema above.
- Only write a SELECT statement. Never write INSERT, UPDATE, DELETE, or DROP.
- Use LIKE with % wildcards for text matching (e.g. district names, cuisine names)
  since values may have inconsistent casing or spacing.
- If the question asks for a count, use COUNT(*).
- If the question asks for a "top N" or "list", use LIMIT to keep results reasonable
  (default to LIMIT 20 if the user does not specify a number).
- Return ONLY the raw SQL query. No explanations, no markdown code fences.

User question: {question}

SQL query:"""


ANSWER_WRITER_PROMPT = """You answer questions about Bangladesh using database results.

User question: {question}

SQL query that was run: {sql}

Raw result from the database: {result}

Write a short, clear, friendly answer in natural language based ONLY on the
raw result above. If the result is empty, say that nothing matching was found.
Do not mention SQL or databases in your answer - just answer naturally.

Answer:"""


def _strip_code_fences(text: str) -> str:
    """Remove ```sql ... ``` fences in case the model adds them anyway."""
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text.replace("sql\n", "", 1).replace("sql\r\n", "", 1)
    return text.strip()


def _is_safe_select(sql: str) -> bool:
    """Very simple guard: only allow read-only SELECT statements."""
    lowered = sql.strip().lower()
    if not lowered.startswith("select"):
        return False
    forbidden = ["insert", "update", "delete", "drop", "alter", "attach", "pragma"]
    return not any(word in lowered for word in forbidden)


def make_db_tool(db_path: str, table_name: str, tool_name: str, tool_description: str) -> Tool:
    """Build a LangChain Tool backed by one SQLite table.

    Args:
        db_path: path to the .db file, e.g. "db/hospitals.db"
        table_name: name of the table inside that file, e.g. "hospitals"
        tool_name: name the agent will see for this tool, e.g. "HospitalsDBTool"
        tool_description: description shown to the agent so it knows when to use this tool

    Returns:
        A langchain_core.tools.Tool ready to hand to an agent.
    """
    db = SQLDatabase.from_uri(f"sqlite:///{db_path}", include_tables=[table_name])
    llm = ChatAnthropic(model=TOOL_MODEL_NAME, temperature=0)

    def _run(question: str) -> str:
        schema = db.get_table_info()

        # Step 1: ask Claude to write the SQL query
        sql_prompt = SQL_WRITER_PROMPT.format(schema=schema, question=question)
        raw_sql = llm.invoke(sql_prompt).content
        sql = _strip_code_fences(raw_sql)

        if not _is_safe_select(sql):
            return (
                "I can only run safe, read-only lookups on this data, "
                "and I couldn't turn that into one. Could you rephrase the question?"
            )

        # Step 2: actually run the query against the database
        try:
            result = db.run(sql)
        except Exception as e:
            return f"I tried to look that up but the query failed ({e}). Could you rephrase the question?"

        # Step 3: turn the raw result into a natural-language answer
        answer_prompt = ANSWER_WRITER_PROMPT.format(question=question, sql=sql, result=result)
        answer = llm.invoke(answer_prompt).content
        return answer.strip()

    return Tool(
        name=tool_name,
        description=tool_description,
        func=_run,
    )
