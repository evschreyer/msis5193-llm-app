import streamlit as st
from llm_core import (SUPPORTED_TYPES, load_text, ask, get_ollama,
                      abbreviation_index, format_index)

st.set_page_config(page_title="Input to AI")

st.sidebar.title("Settings")
model = st.sidebar.text_input("Ollama model", "llama3.1")
mode = st.sidebar.radio("Mode", ["Ask a question", "Abbreviation index"])


@st.cache_resource
def load_llm(name):
    return get_ollama(name)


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

if mode == "Ask a question":
    if question:
        with st.spinner("Thinking..."):
            answer = ask(load_llm(model), question, context)
        st.header("AI Response:")
        st.write(answer)
else:
    if not context:
        st.info("Upload an article to build its abbreviation index.")
    elif st.button("Generate abbreviation index"):
        bar = st.progress(0.0, text="Reading the article...")
        index = abbreviation_index(
            context, load_llm(model),
            progress=lambda i, n: bar.progress((i - 1) / n, text=f"Chunk {i} of {n}"))
        bar.empty()
        st.header("Abbreviation Index:")
        st.text(format_index(index))
