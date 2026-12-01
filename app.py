"""Streamlit UI for the AI Analytics Copilot.  Run:  streamlit run app.py"""
import os
import tempfile

import pandas as pd
import plotly.express as px
import streamlit as st

from copilot import Copilot
from copilot.db import build_database
from copilot.llm import PROVIDERS, OpenAICompatibleLLM

st.set_page_config(page_title="AI Analytics Copilot", page_icon="📊", layout="wide")
st.title("📊 AI Analytics Copilot")
st.caption("Ask questions about your data in plain English. The Copilot writes the SQL, runs it safely, "
           "charts the result and explains it.")

SAMPLE = os.path.join(os.path.dirname(__file__), "sample_data", "sample_sales.csv")

# ---------- Sidebar: model + data ----------
with st.sidebar:
    st.header("Settings")
    provider = st.selectbox("LLM provider", list(PROVIDERS), help="Gemini has a free API tier.")
    api_key = st.text_input("API key", type="password",
                            help=f"Or set the {PROVIDERS[provider]['key_env']} environment variable.")
    model = st.text_input("Model", value=PROVIDERS[provider]["model"])
    st.header("Data")
    upload = st.file_uploader("Upload a CSV", type="csv")
    st.caption("No file? The built-in sample retail dataset is used.")


def load_data(upload):
    df = pd.read_csv(upload, encoding_errors="replace") if upload else pd.read_csv(SAMPLE)
    name = (upload.name.rsplit(".", 1)[0] if upload else "sales")
    db_path = os.path.join(tempfile.mkdtemp(), "data.db")
    table = build_database(df, db_path, name)
    return db_path, table


data_key = upload.name if upload else "sample"
if st.session_state.get("data_key") != data_key:
    st.session_state.update(data_key=data_key, copilot=None, chat=[])
    st.session_state.db_path, st.session_state.table = load_data(upload)

if st.session_state.get("copilot") is None or st.session_state.get("llm_key") != (provider, api_key, model):
    try:
        llm = OpenAICompatibleLLM(provider, api_key or None, model or None)
        st.session_state.copilot = Copilot(llm, st.session_state.db_path, st.session_state.table)
        st.session_state.llm_key = (provider, api_key, model)
    except Exception as e:  # missing key, etc.
        st.session_state.copilot = None
        st.warning(f"Add an API key in the sidebar to start. ({e})")

copilot = st.session_state.get("copilot")
if copilot:
    with st.expander("Dataset schema the Copilot sees"):
        st.code(copilot.schema)


def render(res):
    if not res.ok:
        st.error(res.error)
        return
    if res.insight:
        st.markdown(f"**Insight:** {res.insight}")
    if res.chart:
        kind, x, y = res.chart
        fig = (px.line if kind == "line" else px.bar)(res.df, x=x, y=y)
        st.plotly_chart(fig, use_container_width=True)
    st.dataframe(res.df, use_container_width=True)
    c1, c2 = st.columns([3, 1])
    with c1:
        with st.expander(f"SQL used (attempts: {res.attempts})"):
            st.code(res.sql, language="sql")
    with c2:
        st.download_button("Download CSV", res.df.to_csv(index=False), "result.csv", "text/csv",
                           key=f"dl_{abs(hash(res.question + res.sql))}")


for item in st.session_state.get("chat", []):
    with st.chat_message("user"):
        st.write(item.question)
    with st.chat_message("assistant"):
        render(item)

if not st.session_state.get("chat") and copilot:
    st.info("Try: *Which region has the highest total sales?*  •  *Show monthly sales for 2024*  •  "
            "*Do heavy discounts reduce profit margin?*")

if question := st.chat_input("Ask a question about your data...", disabled=copilot is None):
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        with st.spinner("Writing and running SQL..."):
            result = copilot.ask(question)
        render(result)
    st.session_state.chat.append(result)
