# CSV Analysis Agent

Upload any CSV. Ask questions in plain English. The agent figures out the rest.

Live Demo: https://analysis-csv.streamlit.app/

---

## What it does

Instead of writing pandas code manually, just ask:

| Your Question | What happens |
|---|---|
| "What columns exist?" | RAG pipeline searches schema |
| "Show me the correlation" | Pandas corr() + heatmap |
| "Describe the statistics" | df.describe() summary |
| "What are the data types?" | RAG retrieves column dtypes |

The agent automatically decides which tool to use — no dropdowns, no buttons, just plain English.

---

## Architecture
```
User Query
    │
    ▼
Router (Gemini 2.5 Flash)
    │
    ├── RAG ──────► ChromaDB retrieval ──► Gemini answer
    │
    └── ANALYSIS ──► Pandas (corr / describe / columns)
```

Built with LangGraph — each step is a node in a stateful graph:
```
START → router → [rag | analysis] → END
```

---

## Tech Stack

| Tool | Role |
|---|---|
| LangGraph | Agent graph + conditional routing |
| Gemini 2.5 Flash | LLM router + RAG answer generation |
| ChromaDB | Vector store for dataset schema |
| HuggingFace | Embeddings (all-MiniLM-L6-v2) |
| Streamlit | Chat UI |
| Pandas | Statistical analysis |
| Seaborn / Matplotlib | Correlation heatmap |

---

## Project Structure
```
csv-analysis-agent/
│
├── app.py          ← Streamlit UI + chat interface
├── graph.py        ← LangGraph nodes + graph wiring
├── router.py       ← LLM router chain (Gemini)
├── ragtool.py      ← ChromaDB vectorstore builder
├── pythontool.py   ← Pandas analysis functions
├── requirements.txt
├── .env            ← API keys (never committed)
└── .gitignore
```

---

## Run Locally

1. Clone the repo
```bash
git clone https://github.com/kreeshal17/CSV-Analysis-Agent
cd CSV-Analysis-Agent
```

2. Install dependencies
```bash
pip install -r requirements.txt
```

3. Add your API key

Create a `.env` file:
```
GOOGLE_API_KEY=your_google_api_key_here
```

Get your key from https://aistudio.google.com/app/apikey — it is free.

4. Run
```bash
streamlit run app.py
```

---

## Deploy on Streamlit Cloud

1. Push code to GitHub
2. Go to https://share.streamlit.io
3. Select repo and app.py
4. Add secret in Advanced Settings:
```toml
GOOGLE_API_KEY = "your_key_here"
```

5. Click Deploy

---

## How the routing works

Your query goes to a Gemini LLM with this prompt:
```
RAG      → dataset structure questions (columns, dtypes, schema)
ANALYSIS → statistical analysis (correlation, describe, summary)
```

The LLM returns RAG or ANALYSIS — LangGraph routes to the matching node. No regex, no keyword matching for routing — pure LLM decision.

---

## Extending it

Want to add more analysis? Just add keywords to pythontool.py:
```python
if "missing" in query or "null" in query:
    return df.isnull().sum().to_string()

if "shape" in query or "size" in query:
    return f"{df.shape[0]} rows x {df.shape[1]} columns"

if "unique" in query:
    return df.nunique().to_string()
```

---

## License

MIT — use it, fork it, build on it.

---

Built by Kreeshal — https://github.com/kreeshal17