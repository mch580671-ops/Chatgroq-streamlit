# Chatgroq-streamlit
Streamlit ChatGroq app built by Madhu 
# streamlit_chat_no_chain.py
import os
from dotenv import load_dotenv
import streamlit as st
from langchain_groq import ChatGroq
from typing import Any

load_dotenv()

# -------------------------
# Config
# -------------------------
st.set_page_config(page_title="ChatGroq Developed by Madhu", layout="wide", page_icon="🤖")
st.title("🤖 ChatGroq (developed by Madhu)")

# Get API key from environment or Streamlit secrets
def get_api_key():
    return os.getenv("GROQ_API_KEY") or st.secrets.get("GROQ_API_KEY")

# Helper: redact token/usage-like fields from any nested structure before showing raw output
def redact_tokens(obj: Any):
    """
    Recursively copy obj and replace keys that look like token/usage/logprob/raw/hidden
    with "<REDACTED>" so the UI does not display internal token counts or raw model logits.
    """
    if isinstance(obj, dict):
        redacted = {}
        for k, v in obj.items():
            kl = k.lower()
            if any(substr in kl for substr in ("token", "usage", "logprob", "logprobs", "raw", "hidden")):
                redacted[k] = "<REDACTED>"
            else:
                redacted[k] = redact_tokens(v)
        return redacted
    elif isinstance(obj, list):
        return [redact_tokens(x) for x in obj]
    else:
        return obj

def extract_assistant_text(result: Any) -> str:
    """
    Try many common shapes returned by LLM wrappers and return a plain string to show in the UI.
    This function intentionally never returns token/usage/logprob fields — only textual content.
    """
    # simple string or None
    if result is None:
        return ""
    if isinstance(result, str):
        return result

    # dict-like handling
    if isinstance(result, dict):
        # common keys
        for key in ("response", "output", "text", "content"):
            if key in result and isinstance(result[key], (str, int, float)):
                return str(result[key])
            if key in result and isinstance(result[key], dict):
                # nested dict: try its text/content
                nested = result[key]
                for nk in ("text", "content", "message"):
                    if nk in nested and isinstance(nested[nk], (str, int, float)):
                        return str(nested[nk])

        # handle 'generations' or 'generation'
        gens = result.get("generations") or result.get("generation")
        if gens:
            try:
                cand = None
                # list of lists or list of dicts
                if isinstance(gens, list):
                    first = gens[0]
                    if isinstance(first, list):
                        cand = first[0]
                    else:
                        cand = first
                else:
                    cand = gens
                # candidate may be dict or object
                if isinstance(cand, dict):
                    for f in ("text", "content"):
                        if f in cand and isinstance(cand[f], (str, int, float)):
                            return str(cand[f])
                else:
                    # attempt attribute access
                    for attr in ("text", "content", "message"):
                        val = getattr(cand, attr, None)
                        if isinstance(val, (str, int, float)):
                            return str(val)
            except Exception:
                pass

        # fallback: if there's a top-level 'message' that's textual
        if "message" in result and isinstance(result["message"], (str, int, float)):
            return str(result["message"])

    # object with attributes .response / .output
    for attr in ("response", "output", "text"):
        val = getattr(result, attr, None)
        if isinstance(val, (str, int, float)):
            return str(val)
        if isinstance(val, dict):
            # nested dict content
            for k in ("text", "content", "message"):
                if k in val and isinstance(val[k], (str, int, float)):
                    return str(val[k])

    # last resort: try to stringify the result but avoid dumping large dicts that may contain tokens
    try:
        s = str(result)
        # if the repr is clearly a dict-like with 'usage' or 'token' mention, return a friendly fallback
        low = s.lower()
        if any(t in low for t in ("usage", "token", "logprob", "logprobs", "hidden")):
            return "[Model returned a complex object — textual output extracted separately.]"
        return s
    except Exception:
        return ""

# Initialize LLM (store in session_state so we reuse it)
if "llm" not in st.session_state:
    groq_api_key = get_api_key()
    if not groq_api_key:
        st.error("GROQ_API_KEY not found. Add it to a .env file or Streamlit secrets.")
        st.stop()
    try:
        st.session_state["llm"] = ChatGroq(
            api_key=groq_api_key,
            model="llama-3.3-70b-versatile",  # change to the model you have access to
            temperature=0.7,
            max_tokens=None
        )
    except Exception as e:
        st.exception(f"Failed to initialize ChatGroq: {e}")
        st.stop()

# Initialize chat history
if "history" not in st.session_state:
    # history is a list of {"role": "user"|"assistant", "content": str}
    st.session_state["history"] = []
    # optional system prompt to steer behavior
    st.session_state["system_prompt"] = (
        "You are a helpful, concise assistant. Answer clearly and politely."
    )

# Sidebar controls
with st.sidebar:
    st.header("Settings")
    temp = st.slider("Temperature", 0.0, 1.0, 0.7)
    model = st.text_input("Model name", value="llama-3.3-70b-versatile")
    # default unchecked so raw responses (which may contain tokens) are not shown
    st.checkbox("Show raw LLM response", key="show_raw_response", value=False)
    st.markdown("---")
    st.write("Tip: put `GROQ_API_KEY=...` in a `.env` file or Streamlit secrets.")

# apply settings to LLM where possible (best-effort)
try:
    st.session_state["llm"].temperature = temp
    st.session_state["llm"].model = model
except Exception:
    pass

# Chat UI
chat_col, ctrl_col = st.columns([4, 1])

with chat_col:
    st.subheader("Chat")
    # render messages
    for msg in st.session_state["history"]:
        role = msg.get("role", "assistant")
        content = msg.get("content", "")
        with st.chat_message(role):
            st.write(content)

    user_input = st.chat_input("Type your message...")

with ctrl_col:
    if st.button("Clear chat"):
        st.session_state["history"] = []
        st.rerun()

# When user sends message
if user_input:
    # append user message immediately (optimistic UI)
    st.session_state["history"].append({"role": "user", "content": user_input})
    # reconstruct the chat UI then generate a response
    st.rerun()

# If latest message is from user, generate a reply
if st.session_state["history"] and st.session_state["history"][-1].get("role") == "user":
    llm = st.session_state["llm"]
    system_prompt = st.session_state.get("system_prompt", "")
    # Build messages list: first the system prompt, then alternating user/assistant turns
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    for turn in st.session_state["history"]:
        # ChatGroq expects roles like 'user' / 'assistant' in the message list
        messages.append({"role": turn.get("role", "user"), "content": turn.get("content", "")})

    placeholder = st.empty()
    with placeholder.container():
        st.chat_message("assistant").write("...")  # temporary typing indicator

    # Call the model using invoke(messages)
    try:
        # invoke may return different shapes depending on the library version.
        # We'll try to handle common cases robustly.
        result = llm.invoke(messages)
    except Exception as e:
        # show error and keep the user message in history
        st.session_state["history"].append({"role": "assistant", "content": f"Error: {e}"})
        placeholder.empty()
        st.rerun()

    # Extract only the assistant text for the UI (never raw dict with tokens)
    assistant_text = extract_assistant_text(result)
    if not assistant_text:
        assistant_text = "Sorry — I couldn't parse the model response."

    # append assistant reply to history and re-render
    st.session_state["history"].append({"role": "assistant", "content": assistant_text})

    # show raw response if requested, but redact tokens/usages
    placeholder.empty()
    if st.session_state.get("show_raw_response", False):
        st.write("Raw model response (sensitive fields redacted):")
        st.json(redact_tokens(result))

    st.rerun()