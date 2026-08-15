# 🇧🇩 Multi-Tool AI Agent for Bangladesh

A friendly AI agent that can answer questions about Bangladesh by picking the
right tool for the job:

| Question type | Tool used |
|---|---|
| Universities, colleges, government institutions | `InstitutionsDBTool` |
| Hospitals, beds, doctors, facilities | `HospitalsDBTool` |
| Restaurants, cuisine, ratings, locations | `RestaurantsDBTool` |
| Everything else (policy, history, definitions, news) | `WebSearchTool` |

Built with **LangChain** + **Claude** + **SQLite**. No prior AI-agent
experience needed — just follow the steps below.

---

## 🗂️ Project Structure

```
bd_ai_agent/
├── agent.py                    # Main entry point — run this to chat with the agent
├── requirements.txt            # Python dependencies
├── .env.example                # Copy to .env and add your API keys
├── db/                         # Generated SQLite databases (created by the build script)
├── scripts/
│   └── build_databases.py      # Downloads the 3 datasets and builds the SQLite DBs
└── tools/
    ├── db_tool_factory.py      # Reusable "ask a database a question in English" tool
    └── web_search_tool.py      # General knowledge web search tool
```

---

## 🚀 Setup (step by step)

### 1. Clone this repo and enter the folder
```bash
git clone <your-repo-url>
cd bd_ai_agent
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate      # on Windows: venv\Scripts\activate
```

### 3. Install the dependencies
```bash
pip install -r requirements.txt
```

### 4. Add your API keys
```bash
cp .env.example .env
```
Then open `.env` and fill in:
- `ANTHROPIC_API_KEY` — from https://console.anthropic.com/
- `TAVILY_API_KEY` — free key from https://tavily.com (used for general web search)

### 5. Build the databases (one-time step)
This downloads the 3 datasets from HuggingFace and turns them into clean
SQLite databases inside `db/`:
```bash
python scripts/build_databases.py
```
You should see something like:
```
[institutions] Processing 'Mahadih534/Institutional-Information-of-Bangladesh'
  -> saved 1200 rows, 6 columns to db/institutions.db (table: institutions)
...
Done. You can now run: python agent.py
```

### 6. Run the agent
```bash
python agent.py
```
Then just type your questions:
```
You: How many hospitals are in Dhaka?
You: Which universities in Bangladesh offer medical degrees?
You: Find restaurants in Chattogram serving biryani.
You: What is the healthcare policy of Bangladesh?
```
Type `exit` to quit.

---

## 🔍 How it works

1. **`scripts/build_databases.py`** downloads each dataset from HuggingFace,
   cleans up messy column names (e.g. `"Hospital Name "` → `hospital_name`),
   figures out sensible SQLite column types (`TEXT` / `INTEGER` / `REAL`), and
   saves everything into its own `.db` file.

2. **`tools/db_tool_factory.py`** contains one reusable function,
   `make_db_tool(...)`, that turns any SQLite table into a LangChain tool.
   Under the hood, each tool:
   - Looks at your question and the real table schema
   - Asks Claude to write a safe, read-only `SELECT` query
   - Runs that query against the database
   - Asks Claude to turn the raw result into a friendly natural-language answer

   This one function is reused for all three databases — that's why the code
   stays short and clean.

3. **`tools/web_search_tool.py`** wraps Tavily's search API for anything that
   isn't in the local databases (policies, definitions, government bodies,
   news, culture, etc).

4. **`agent.py`** is the main entry point. It builds all four tools, gives
   them to a LangChain **tool-calling agent** powered by Claude, and starts an
   interactive chat loop. The agent decides on its own which tool(s) to call
   based on your question — you never have to pick a tool yourself.

---

## 🧪 Example Queries

| Query | Tool used |
|---|---|
| "List top 10 hospitals in Dhaka with bed capacity." | `HospitalsDBTool` |
| "Which universities in Bangladesh offer medical degrees?" | `InstitutionsDBTool` |
| "Find restaurants in Chattogram serving biryani." | `RestaurantsDBTool` |
| "What is the healthcare policy of Bangladesh?" | `WebSearchTool` |
| "How many government institutions are in Rajshahi?" | `InstitutionsDBTool` |