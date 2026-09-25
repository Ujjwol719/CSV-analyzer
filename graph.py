from typing import TypedDict,Annotated
from langgraph.graph import START,END,StateGraph

from pythontool import python_analysis_agent
from ragtool import rag_tools
from router import router_agent
from router import llm



class AgentState(TypedDict):
    query:str
    route:str
    df:object
    result:str
    vectorstore:object

def router_node(state: AgentState):
    route=router_agent(state["query"]).strip().upper()
    print(f"[Router] → {route}")
    return {"route":route}   

def rpythontools_node(state:AgentState):
    result=python_analysis_agent(state["df"],state["query"])
    return {"result":result}


def rag_tools(state:AgentState):
    retriever = state["vectorstore"].as_retriever(search_kwargs={"k": 3})
    docs=retriever.invoke(state["query"])
    context="\n ".join([doc.page_content for doc in docs])
    answer    = llm.invoke(
        f"Answer this: {state['query']}\n\nContext:\n{context}"
    )
    return {"result":answer.content}


def decision_make(state:AgentState):
    if state["route"]=="RAG":
        return "rag"
    return "analysis"


def build_graph():
    graph=StateGraph(AgentState)

    graph.add_node("router",router_node)
    graph.add_node("analysis",rpythontools_node)
    graph.add_node("rag",rag_tools)
    graph.add_edge(START,"router")
    graph.add_conditional_edges("router",decision_make)

    graph.add_edge("analysis",END)
    graph.add_edge("rag",END)
    return graph.compile()
    
