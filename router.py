# router.py

import os
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()  # works locally

# ── Safe secrets loading ───────────────────────────────────
try:
    import streamlit as st
    os.environ["GOOGLE_API_KEY"] = st.secrets["GOOGLE_API_KEY"]
except Exception:
    pass  # locally, .env handles it via load_dotenv() above

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

templates=""" You are an AI router.

Choose which tool should handle the query.

Tools:
RAG → dataset structure questions, column names, data types, schema
ANALYSIS → statistical analysis, correlation, describe, summary, statistics

Examples:
"What columns exist?" → RAG
"Describe statistics" → ANALYSIS
"Show correlation" → ANALYSIS
"What are the data types?" → RAG

Query: {query}

Answer only:
RAG
ANALYSIS"""

prompt_template = PromptTemplate(
    template=templates,
    input_variables=["query"]
)

chain = prompt_template | llm | StrOutputParser()

def router_agent(query):
    return chain.invoke({"query": query})
