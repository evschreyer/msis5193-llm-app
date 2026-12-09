import os
import streamlit as st
from llm_core import (SUPPORTED_TYPES, load_text, ask,
                      abbreviation_index, format_index)

st.set_page_config(page_title="Input to AI (Gemini)")

st.sidebar.title("Settings")
model = st.sidebar.text_input("Gemini model", "gemini-3.5-flash-lite")
mode = st.sidebar.radio("Mode", ["Ask a question", "Abbreviation index"])


def find_key():
    key = os.environ.get("GOOGLE_API_KEY", "")
    if not key:
        try:
            key = st.secrets.get("GOOGLE_API_KEY", "")
        except Exception:
            key = ""
    return key or st.sidebar.text_input("Google API key", type="password")


api_key = find_key()


@st.cache_resource
def load_llm(name, key):
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(model=name, google_api_key=key, temperature=0)


st.header("Input to AI")
question = st.text_input("Enter your question:")
uploaded = st.file_uploader("Upload attachment:", type=SUPPORTED_TYPES)

context = ""
if uploaded is not None:
    try:
        context = load_text(uploaded)
        st.caption(f"Loaded {uploaded.name}: {len(context):,} characters")
    except Exception as e:
        st.error(f"Could not read the file: {e}")

if not api_key:
    st.warning("Enter a Google API key in the sidebar (or set GOOGLE_API_KEY).")
elif mode == "Ask a question":
    if question:
        with st.spinner("Thinking..."):
            answer = ask(load_llm(model, api_key), question, context)
        st.header("AI Response:")
        st.write(answer)
else:
    if not context:
        st.info("Upload an article to build its abbreviation index.")
    elif st.button("Generate abbreviation index"):
        bar = st.progress(0.0, text="Reading the article...")
        index = abbreviation_index(
            context, load_llm(model, api_key),
            progress=lambda i, n: bar.progress((i - 1) / n, text=f"Chunk {i} of {n}"))
        bar.empty()
        st.header("Abbreviation Index:")
        st.text(format_index(index))
