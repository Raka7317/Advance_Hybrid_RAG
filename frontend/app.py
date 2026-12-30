
import streamlit as st
import requests
import uuid

# --------------------------------
# Configuration
# --------------------------------

API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Intelligent RAG Assistant",
    page_icon="🤖",
    layout="wide"
)

# --------------------------------
# Session State
# --------------------------------

if "user_id" not in st.session_state:
    st.session_state.user_id = "user_001"

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

if "messages" not in st.session_state:
    st.session_state.messages = []


# --------------------------------
# Sidebar
# --------------------------------

st.sidebar.title("🤖 Intelligent RAG")

st.sidebar.write("RAG Assistant with Memory")

if st.sidebar.button("New Conversation"):
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.messages = []
    st.rerun()

st.sidebar.markdown("---")

st.sidebar.write("User ID:")
st.sidebar.code(st.session_state.user_id)

st.sidebar.write("Conversation ID:")
st.sidebar.code(st.session_state.thread_id[:8])


# --------------------------------
# Backend Connection
# --------------------------------

st.sidebar.markdown("---")
st.sidebar.subheader("Backend Status")

try:
    response = requests.get(
        f"{API_URL}/health",
        timeout=5
    )

    if response.status_code == 200:
        st.sidebar.success("Backend Connected")
    else:
        st.sidebar.error("Backend Error")

except requests.exceptions.RequestException:
    st.sidebar.error("Backend Disconnected")


# --------------------------------
# Main Chat Interface
# --------------------------------

st.title("🤖 Intelligent RAG Assistant")

st.caption(
    "Ask questions about your knowledge base. "
    "Your conversations are maintained using memory."
)

st.markdown("---")


# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message["role"] == "assistant" and message.get("sources"):
            with st.expander("View Sources"):
                for source in message["sources"]:
                    st.write(f"📄 {source}")


# --------------------------------
# User Input
# --------------------------------

question = st.chat_input("Ask your question...")

if question:

    # Display user message
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    # Call FastAPI backend
    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            try:

                payload = {
                    "user_id": st.session_state.user_id,
                    "thread_id": st.session_state.thread_id,
                    "question": question
                }

                response = requests.post(
                    f"{API_URL}/chat/",
                    json=payload,
                    timeout=120
                )

                response.raise_for_status()

                result = response.json()

                answer = result["answer"]
                sources = result.get("sources", [])

                st.markdown(answer)

                if sources:
                    with st.expander("View Sources"):
                        for source in sources:
                            st.write(f"📄 {source}")

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except requests.exceptions.RequestException as e:

                st.error(f"Backend connection error: {e}")

            except Exception as e:

                st.error(f"Something went wrong: {e}")
