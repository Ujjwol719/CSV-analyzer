# app.py
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from ragtool import rag_tools
from graph import build_graph

st.set_page_config(page_title="CSV Agent", page_icon="🤖", layout="wide")

# ── CSS ────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;600&display=swap');

* { font-family: 'DM Sans', sans-serif; }
.main { background: #0a0a0f; }

section[data-testid="stSidebar"] {
    background: #0f0f1a;
    border-right: 1px solid #1e1e3f;
}

.route-rag {
    display: inline-block;
    background: #1a1a4e;
    color: #7b7bff;
    border: 1px solid #3333aa;
    border-radius: 4px;
    padding: 2px 10px;
    font-family: 'Space Mono', monospace;
    font-size: 11px;
    letter-spacing: 1px;
    margin-bottom: 6px;
}
.route-analysis {
    display: inline-block;
    background: #1a3a1a;
    color: #4dff91;
    border: 1px solid #1a7a1a;
    border-radius: 4px;
    padding: 2px 10px;
    font-family: 'Space Mono', monospace;
    font-size: 11px;
    letter-spacing: 1px;
    margin-bottom: 6px;
}

.answer-box {
    background: #111120;
    border: 1px solid #1e1e3f;
    border-left: 3px solid #5555ff;
    border-radius: 8px;
    padding: 14px 18px;
    color: #c8c8e8;
    font-size: 14px;
    line-height: 1.7;
    margin-top: 6px;
    white-space: pre-wrap;
}

.stChatMessage { background: transparent !important; }

div[data-testid="stChatInput"] textarea {
    background: #111120 !important;
    border: 1px solid #2a2a5a !important;
    color: #e0e0ff !important;
    border-radius: 10px !important;
}

.stButton > button {
    background: #2a2aff;
    color: white;
    border: none;
    border-radius: 8px;
    font-family: 'Space Mono', monospace;
    font-size: 12px;
    letter-spacing: 1px;
    width: 100%;
    padding: 10px;
    transition: background 0.2s;
}
.stButton > button:hover { background: #4444ff; }

.stat-box {
    background: #111120;
    border: 1px solid #1e1e3f;
    border-radius: 8px;
    padding: 12px;
    text-align: center;
}
.stat-num {
    font-family: 'Space Mono', monospace;
    font-size: 22px;
    color: #7b7bff;
    font-weight: 700;
}
.stat-label {
    font-size: 11px;
    color: #5a5a8a;
    letter-spacing: 1px;
    text-transform: uppercase;
}

h1 { color: #e0e0ff !important; font-family: 'Space Mono', monospace !important; }
h2, h3 { color: #a0a0cc !important; }
p, label, div { color: #8888aa; }
</style>
""", unsafe_allow_html=True)

# ── Session state ──────────────────────────────────────────
for key, val in {
    "graph": None, "vectorstore": None,
    "df": None,    "history": []
}.items():
    if key not in st.session_state:
        st.session_state[key] = val

# ── Sidebar ────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## Dataset")
    uploaded = st.file_uploader("Upload CSV", type=["csv"], label_visibility="collapsed")

    if uploaded:
        df = pd.read_csv(uploaded)
        st.session_state.df = df

        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"""
            <div class="stat-box">
                <div class="stat-num">{df.shape[0]}</div>
                <div class="stat-label">Rows</div>
            </div>""", unsafe_allow_html=True)
        with c2:
            st.markdown(f"""
            <div class="stat-box">
                <div class="stat-num">{df.shape[1]}</div>
                <div class="stat-label">Cols</div>
            </div>""", unsafe_allow_html=True)

        st.dataframe(df.head(5), use_container_width=True, height=180)

        if st.button("BUILD AGENT"):
            with st.spinner("Building vectorstore + graph..."):
                st.session_state.vectorstore = rag_tools(df)
                st.session_state.graph       = build_graph()
            st.success("Agent ready — start chatting!")

    st.divider()
    st.markdown("**Try asking:**")
    for q in [
        "What columns exist?",
        "Show correlation",
        "Describe statistics",
        "What are the data types?",
        "Show heatmap",
    ]:
        st.markdown(f"<span style='color:#5555aa;font-size:13px'>→ {q}</span>", unsafe_allow_html=True)

# ── Helper: draw heatmap ───────────────────────────────────
def draw_heatmap(df):
    numeric_df = df.select_dtypes(include="number")
    if numeric_df.empty:
        st.warning("No numeric columns found for heatmap.")
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor("#111120")
    ax.set_facecolor("#111120")
    sns.heatmap(
        numeric_df.corr(),
        annot=True, fmt=".2f", cmap="coolwarm", ax=ax,
        annot_kws={"size": 9, "color": "white"},
        linewidths=0.5, linecolor="#1e1e3f"
    )
    ax.tick_params(colors="white")
    plt.xticks(color="#a0a0cc", fontsize=9)
    plt.yticks(color="#a0a0cc", fontsize=9)
    plt.title("Correlation Heatmap", color="#e0e0ff", pad=12)
    st.pyplot(fig)
    plt.close()

# ── Main ───────────────────────────────────────────────────
st.markdown("# CSV Analysis Agent")
st.markdown("<p style='color:#4a4a7a;margin-top:-10px'>Powered by LangGraph · Gemini · ChromaDB</p>", unsafe_allow_html=True)
st.divider()

if st.session_state.graph is None:
    st.markdown("""
    <div style='text-align:center;padding:60px 0;color:#2a2a5a'>
        <div style='font-size:48px'>←</div>
        <div style='font-family:Space Mono,monospace;font-size:14px;letter-spacing:2px;margin-top:12px'>
            UPLOAD A CSV AND BUILD THE AGENT
        </div>
    </div>
    """, unsafe_allow_html=True)

else:
    # Chat history
    for msg in st.session_state.history:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant":
                if msg["route"] == "ERROR":
                    st.error(msg["content"])
                else:
                    tag_class = "route-rag" if msg["route"] == "RAG" else "route-analysis"
                    st.markdown(
                        f'<span class="{tag_class}">{msg["route"]}</span>'
                        f'<div class="answer-box">{msg["content"]}</div>',
                        unsafe_allow_html=True
                    )
                    if msg.get("show_heatmap"):
                        draw_heatmap(st.session_state.df)
            else:
                st.markdown(msg["content"])

    # Input
    query = st.chat_input("Ask something about your dataset...")

    if query:
        q_lower = query.lower()

        with st.chat_message("user"):
            st.markdown(query)
        st.session_state.history.append({"role": "user", "content": query})

        with st.chat_message("assistant"):
            try:
                with st.spinner("Routing query..."):
                    output = st.session_state.graph.invoke({
                        "query":       query,
                        "route":       "",
                        "result":      "",
                        "df":          st.session_state.df,
                        "vectorstore": st.session_state.vectorstore,
                    })

                route  = output["route"]
                result = output["result"]

                show_heatmap = (
                    "heatmap" in q_lower or
                    "heat map" in q_lower or
                    (route == "ANALYSIS" and "corr" in q_lower)
                )

                tag_class = "route-rag" if route == "RAG" else "route-analysis"
                st.markdown(
                    f'<span class="{tag_class}">{route}</span>'
                    f'<div class="answer-box">{result}</div>',
                    unsafe_allow_html=True
                )

                if show_heatmap:
                    draw_heatmap(st.session_state.df)

            except Exception as e:
                error = str(e).lower()
                if "quota" in error or "429" in error or "rate" in error or "limit" in error:
                    st.error("Gemini API quota exceeded. Please try again tomorrow.")
                else:
                    st.error(f"Something went wrong: {e}")
                route        = "ERROR"
                result       = "Gemini API quota exceeded. Please try again tomorrow."
                show_heatmap = False

        st.session_state.history.append({
            "role":         "assistant",
            "route":        route,
            "content":      result,
            "show_heatmap": show_heatmap,
        })