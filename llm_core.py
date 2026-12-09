"""Shared logic for the Project 2 LLM apps (no Streamlit imports here)."""
import io
import os
import re
import unicodedata

SUPPORTED_TYPES = ["txt", "pdf", "docx", "html", "htm"]


# ---------------------------------------------------------------- loading
def clean_text(text):
    """Normalise ligatures, soft hyphens, line-break hyphens and whitespace."""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub("\u00ad\\s*", "", text)          # soft hyphen + line break
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)  # cen-\ntrality -> centrality
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def load_text(source, name=None):
    """Return clean text from a path or an uploaded file (txt, pdf, docx, html)."""
    if isinstance(source, (str, os.PathLike)):
        name = name or str(source)
        with open(source, "rb") as f:
            data = f.read()
    else:
        name = name or getattr(source, "name", "")
        data = source.getvalue() if hasattr(source, "getvalue") else source.read()
    ext = os.path.splitext(name)[1].lower().lstrip(".")
    if ext == "pdf":
        from pdfminer.high_level import extract_text      # Ch9
        text = extract_text(io.BytesIO(data))
    elif ext == "docx":
        import docx2txt                                   # Ch9
        text = docx2txt.process(io.BytesIO(data))
    elif ext in ("html", "htm"):
        from bs4 import BeautifulSoup                     # Ch9
        soup = BeautifulSoup(data.decode("utf-8", errors="ignore"), "html.parser")
        for tag in soup(["script", "style"]):
            tag.decompose()
        text = soup.get_text(" ")
    elif ext == "txt":
        text = data.decode("utf-8", errors="ignore")
    else:
        raise ValueError("Unsupported file type: ." + ext)
    return clean_text(text)


# ---------------------------------------------------------------- prompting
def split_chunks(text, size=1500, overlap=0):
    step = max(size - overlap, 1)
    return [text[i:i + size] for i in range(0, len(text), step)]


def _words(s):
    return set(re.findall(r"[a-z0-9]{3,}", s.lower()))


def select_context(text, question, max_chars=40000):
    """Keep the whole text if it fits; otherwise keep the chunks most similar to the question."""
    if len(text) <= max_chars:
        return text
    chunks = split_chunks(text, 1500)
    q = _words(question)
    ranked = sorted(range(len(chunks)), key=lambda i: -len(q & _words(chunks[i])))
    picked, total = [], 0
    for i in ranked:
        if total + len(chunks[i]) > max_chars:
            break
        picked.append(i)
        total += len(chunks[i])
    return "\n...\n".join(chunks[i] for i in sorted(picked))


def build_prompt(question, context=""):
    if context.strip():
        return ("Answer the question using the context below. "
                "If the context does not contain the answer, say so.\n\n"
                "Context:\n" + context + "\n\nQuestion: " + question)
    return ("Context: (empty)\n\nQuestion: " + question +
            "\n\nNo context was provided, so answer the question directly.")


def get_ollama(model="llama3.1", num_ctx=16384, temperature=0, num_predict=1024):
    """Open-source model served locally by Ollama (Ch11).
    num_predict caps the reply length so a looping model cannot run forever."""
    from langchain_ollama import ChatOllama
    return ChatOllama(model=model, num_ctx=num_ctx, temperature=temperature,
                      num_predict=num_predict)


def reply_text(msg):
    """Text of a chat reply. Ollama returns a string; Gemini 3 returns a list of parts."""
    c = msg.content
    if isinstance(c, str):
        return c
    return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in c)


def ask(llm, question, context=""):
    prompt = build_prompt(question, select_context(context, question))
    return reply_text(llm.invoke(prompt))


# ---------------------------------------------------------------- abbreviations
def _match_long_form(short, long_text):
    """Schwartz-Hearst style backward match of an abbreviation inside a candidate phrase."""
    s, l = len(short) - 1, len(long_text) - 1
    while s >= 0:
        c = short[s].lower()
        if not c.isalnum():
            s -= 1
            continue
        while l >= 0 and (long_text[l].lower() != c or
                          (s == 0 and l > 0 and long_text[l - 1].isalnum())):
            l -= 1
        if l < 0:
            return None
        l -= 1
        s -= 1
    start = long_text.rfind(" ", 0, l + 1) + 1
    term = long_text[start:]
    # drop trailing words that are not part of the abbreviation, e.g.
    # "generalised least squares estimator (GLS)" -> "generalised least squares"
    letters = set(short.lower())
    words = term.split()
    while len(words) > 1 and words[-1][0].lower() not in letters:
        shorter = " ".join(words[:-1])
        if _match_long_form_raw(short, shorter) is None:
            break
        words = words[:-1]
        term = shorter
    return term


def _match_long_form_raw(short, long_text):
    """Letter match only (no trimming); returns True-ish if every letter is found."""
    s, l = len(short) - 1, len(long_text) - 1
    while s >= 0:
        c = short[s].lower()
        if not c.isalnum():
            s -= 1
            continue
        while l >= 0 and (long_text[l].lower() != c or
                          (s == 0 and l > 0 and long_text[l - 1].isalnum())):
            l -= 1
        if l < 0:
            return None
        l -= 1
        s -= 1
    return True


def _acronym_ok(s):
    return sum(ch.isupper() for ch in s) >= 2


def find_abbreviations(text):
    """Regex pass. Finds 'full term (ABBR)', 'ABBR (full term)', 'full term, i.e., ABBR'
    and 'ABBR denotes the full term'. Returns {abbr: term}."""
    text = clean_text(text)
    found = {}
    poss = r"(?:[’']s)?"                                   # (SEC's) -> SEC

    def add_before(abbr, end):
        """Look for the full term in the words just before position `end`."""
        short = abbr[:-1] if abbr.endswith("s") and _acronym_ok(abbr[:-1]) else abbr
        if not _acronym_ok(short) or short in found:
            return
        n = len(short)
        max_words = min(n + 5, n * 2)
        window = " ".join(text[:end].split()[-max_words:])
        window = re.split(r"[.;:,()\[\]]", window)[-1].strip()
        window = re.sub(r"[’']s$", "", window)              # Commission's -> Commission
        term = _match_long_form(short, window)
        if term and len(term) > n and len(term.split()) <= max_words:
            found[short] = term

    for m in re.finditer(r"\(([A-Z][A-Za-z0-9&/\-]{1,11})" + poss + r"\)", text):
        add_before(m.group(1), m.start())
    for m in re.finditer(r",?\s*i\.e\.,?\s+([A-Z][A-Za-z0-9&\-]{1,11})\b", text):
        add_before(m.group(1), m.start())
    for m in re.finditer(r"\b([A-Z][A-Za-z0-9&\-]{1,9}s?)\s*\(([^()]{4,80})\)", text):
        abbr, inner = m.group(1), m.group(2).strip()
        short = abbr[:-1] if abbr.endswith("s") else abbr
        if (not _acronym_ok(short) or short in found
                or not re.fullmatch(r"[A-Za-z][A-Za-z\- ,&’']+", inner)):   # no URLs, numbers
            continue
        term = _match_long_form(short, inner)
        if term and term.lower() == inner.lower():
            found[short] = inner
    for m in re.finditer(r"\b([A-Z][A-Za-z0-9&\-]{1,9})\s+(?:denotes|stands for)\s+"
                         r"(?=(?:the\s+|an?\s+)?([^.;:()]{3,80}))", text):
        short, after = m.group(1), m.group(2)
        if not _acronym_ok(short) or short in found:
            continue
        words = after.split()
        for k in range(len(short), min(len(words), len(short) * 2 + 2) + 1):
            window = " ".join(words[:k])
            term = _match_long_form(short, window)
            if term and term == window and words[0][0].lower() == short[0].lower():
                found[short] = term
                break
    return found


ABBR_PROMPT = ("You are given part of a scientific article. List every abbreviation or acronym "
               "that the text defines, usually written as full term (ABBR), for example "
               "'weighted degree centrality (WDC)' gives the line WDC: weighted degree centrality. "
               "An abbreviation is a short code of capital letters such as WDC, SH or GLS; do not "
               "list ordinary words, headings or keywords. Output ONLY lines in exactly this "
               "format, one per line:\nABBR: full term\n"
               "No bullets, numbering or commentary. Copy the full term exactly as written in the "
               "text. Write each abbreviation once. If there are none, output NONE.\n\nText:\n{chunk}")

_LINE = re.compile(r"^([A-Za-z][A-Za-z0-9&/\-]{1,11})\s*:\s*(.+?)\s*$")


def parse_index_lines(reply):
    out = {}
    for line in reply.replace("*", "").splitlines():
        line = re.sub(r"^\s*(?:[-\u2022]|\d+[.)])\s*", "", line).strip()
        m = _LINE.match(line)
        if m:
            out[m.group(1)] = m.group(2)
    return out


def _norm(s):
    return re.sub(r"\s+", " ", s).strip().lower()


def abbreviation_index(text, llm=None, chunk_chars=6000, overlap=300, progress=None):
    """Regex pass first; then (optionally) an LLM pass over chunks.
    LLM answers are kept only if the abbreviation AND the full term occur in the text."""
    text = clean_text(text)
    index = dict(find_abbreviations(text))
    if llm is not None:
        text_norm = _norm(text)
        chunks = split_chunks(text, chunk_chars, overlap)
        for n, chunk in enumerate(chunks, 1):
            if progress:
                progress(n, len(chunks))
            reply = reply_text(llm.invoke(ABBR_PROMPT.format(chunk=chunk)))
            for abbr, term in parse_index_lines(reply).items():
                short = abbr[:-1] if abbr.endswith("s") and _acronym_ok(abbr[:-1]) else abbr
                ok = (_acronym_ok(short)                                   # looks like an acronym
                      and _norm(term) != _norm(short)
                      and _match_long_form_raw(short, term) is not None   # letters match the term
                      and re.search(r"\b" + re.escape(abbr) + r"\b", text) is not None
                      and _norm(term) in text_norm)                       # both really in the text
                if short not in index and ok:
                    index[short] = term
    return index


def format_index(index):
    return "\n".join(a + ": " + t for a, t in index.items())
