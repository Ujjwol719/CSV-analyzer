import pandas as pd
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document


model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
def rag_tools(df):

    docs=[]

    for col in df.columns:
        docs.extend([
            Document(
                page_content= f"This dataset has {df.shape[0]} rows and {df.shape[1]} columns. "
            f"Column names are: {', '.join(df.columns.tolist())}.",
                  metadata={"type": "schema", "column": col}
            ),
            Document(page_content= f"column {col} is of {df.shape}",
                      metadata={"type": "schema", "column": col}
                
            )
        ]
        )

    vectorstore=Chroma.from_documents(
            documents=docs,
            embedding=model
        )

    return vectorstore

    
