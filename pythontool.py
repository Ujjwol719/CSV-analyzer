import pandas as pd

def python_analysis_agent(df, query):
    query = query.lower()

    if "correlation" in query or "corr" in query:
        return df.corr(numeric_only=True).to_string()

    if "columns" in query or "column" in query:
        return str(df.columns.to_list())

    if "describe" in query or "statistics" in query or "summary" in query or "statitis" in query:
        return df.describe().to_string()
    if "missing" in query or "null" in query:
        return df.isnull().sum().to_string()

    if "shape" in query or "size" in query:
        return f"Dataset has {df.shape[0]} rows and {df.shape[1]} columns"

    if "unique" in query:
        return df.nunique().to_string()

    return "No analysis available"