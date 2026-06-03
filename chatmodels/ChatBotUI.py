from dotenv import load_dotenv
load_dotenv()

import streamlit as st
from langchain_mistralai import ChatMistralAI
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage
)

# ---------------------------
# PAGE CONFIG
# ---------------------------
st.set_page_config(
    page_title="MoodBot AI",
    page_icon="🤖",
    layout="wide"
)

# ---------------------------
# CUSTOM CSS
# ---------------------------
st.markdown("""
<style>

.main {
    background: linear-gradient(135deg,#0f172a,#1e293b);
}

.title {
    text-align:center;
    font-size:3rem;
    font-weight:700;
    color:white;
}

.subtitle {
    text-align:center;
    color:#cbd5e1;
    margin-bottom:20px;
}

.mode-box {
    padding:15px;
    border-radius:15px;
    background:rgba(255,255,255,0.05);
}

</style>
""", unsafe_allow_html=True)

# ---------------------------
# HEADER
# ---------------------------
st.markdown(
    "<div class='title'>🤖 MoodBot AI</div>",
    unsafe_allow_html=True
)

st.markdown(
    "<div class='subtitle'>Chat with Angry, Funny, or Sad AI personalities</div>",
    unsafe_allow_html=True
)

# ---------------------------
# MODEL
# ---------------------------
model = ChatMistralAI(
    model="mistral-small-2506",
    temperature=0.9
)

# ---------------------------
# SIDEBAR
# ---------------------------
with st.sidebar:

    st.header("⚙️ Settings")

    mode_choice = st.selectbox(
        "Choose Personality",
        [
            "😡 Angry",
            "😂 Funny",
            "😢 Sad"
        ]
    )

    if st.button("🧹 Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# ---------------------------
# MODE
# ---------------------------
if mode_choice == "😡 Angry":
    mode = (
        "You are an angry AI agent. "
        "You respond aggressively and impatiently."
    )

elif mode_choice == "😂 Funny":
    mode = (
        "You are a very funny AI agent. "
        "You respond with humor and jokes."
    )

else:
    mode = (
        "You are a very sad AI agent. "
        "You respond in a depressed emotional tone."
    )

# ---------------------------
# SESSION STATE
# ---------------------------
if "messages" not in st.session_state:
    st.session_state.messages = [
        SystemMessage(content=mode)
    ]

# ---------------------------
# DISPLAY CHAT
# ---------------------------
for msg in st.session_state.messages:

    if isinstance(msg, HumanMessage):
        with st.chat_message("user"):
            st.markdown(msg.content)

    elif isinstance(msg, AIMessage):
        with st.chat_message("assistant"):
            st.markdown(msg.content)

# ---------------------------
# USER INPUT
# ---------------------------
user_prompt = st.chat_input(
    "Type your message..."
)

if user_prompt:

    st.session_state.messages.append(
        HumanMessage(content=user_prompt)
    )

    with st.chat_message("user"):
        st.markdown(user_prompt)

    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            response = model.invoke(
                st.session_state.messages
            )

            st.markdown(response.content)

    st.session_state.messages.append(
        AIMessage(content=response.content)
    )