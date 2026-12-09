# MSIS 5193 Project 2: Web-based LLM app

**Live app:** https://msis5193-llm-app.streamlit.app

Streamlit app that answers a question, optionally using an uploaded document
(txt, PDF, Word or HTML) as context. It can also build an abbreviation index
for an article (sidebar *Mode*).

- `app_closed.py`: Google Gemini (`gemini-3.5-flash-lite`). This is the deployed app.
- `app.py`: same app with an open-source model (Llama 3.1) served locally by Ollama.
- `llm_core.py`: shared loading, prompting and abbreviation logic.

## Run locally

    pip install -r requirements.txt
    ollama pull llama3.1 && streamlit run app.py              # open-source model
    streamlit run app_closed.py                               # Gemini

For the Gemini app, put `GOOGLE_API_KEY = "..."` in `.streamlit/secrets.toml`
or set the `GOOGLE_API_KEY` environment variable. The key is never stored in this repo.
