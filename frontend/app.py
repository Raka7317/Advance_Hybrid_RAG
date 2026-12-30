
import streamlit as st
import requests
import uuid
import json

# ==========================================
# 1. CONFIGURATION
# ==========================================

API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Intelligent RAG Assistant",
    page_icon="🤖",
    layout="wide"
)


# ==========================================
# 2. SESSION STATE
# ==========================================

if "user_id" not in st.session_state:
    st.session_state.user_id = "user_001"

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

if "messages" not in st.session_state:
    st.session_state.messages = []

if "long_term_memories" not in st.session_state:
    st.session_state.long_term_memories = []

if "current_sources" not in st.session_state:
    st.session_state.current_sources = []


# ==========================================
# 3. STREAMING RESPONSE
# ==========================================

def stream_response(payload):

    url = f"{API_URL}/chat/stream"
    sources = []

    with requests.post(
        url,
        json=payload,
        stream=True,
        timeout=(10, 180)
    ) as response:

        response.raise_for_status()

        for line in response.iter_lines(decode_unicode=True):

            if not line:
                continue

            if line.startswith("data: "):

                data = line[6:]

                if data == "[DONE]":
                    break

                result = json.loads(data)

                if result.get("type") == "content":
                    yield result["content"]

                elif result.get("type") == "sources":
                    sources = result.get("sources", [])

                elif result.get("type") == "error":
                    raise RuntimeError(result["error"])

    st.session_state.current_sources = sources


# ==========================================
# 4. LOAD CONVERSATION HISTORY
# ==========================================

def load_conversation_history(thread_id):

    url = f"{API_URL}/history/{thread_id}"

    try:
        response = requests.get(url, timeout=15)
        response.raise_for_status()

        result = response.json()
        return result.get("messages", [])

    except requests.exceptions.RequestException as e:
        st.error(f"Unable to load conversation history: {e}")
        return None


# ==========================================
# 5. LOAD ALL CONVERSATIONS
# ==========================================

def load_all_conversations(user_id):

    url = f"{API_URL}/conversations/{user_id}"

    try:
        response = requests.get(url, timeout=15)
        response.raise_for_status()

        result = response.json()
        return result.get("conversations", [])

    except requests.exceptions.RequestException as e:
        st.error(f"Unable to load conversations: {e}")
        return []


# ==========================================
# 6. LOAD LONG-TERM MEMORIES
# ==========================================

def load_long_term_memories(user_id):

    url = f"{API_URL}/memories/{user_id}"

    try:
        response = requests.get(url, timeout=15)
        response.raise_for_status()

        result = response.json()
        return result.get("memories", [])

    except requests.exceptions.RequestException as e:
        st.error(f"Unable to load memories: {e}")
        return []


# ==========================================
# 7. SIDEBAR
# ==========================================

with st.sidebar:

    st.title("🤖 RAG Assistant")
    st.caption("Intelligent RAG with Memory")

    st.divider()

    # User Settings
    st.subheader("👤 User Settings")

    st.text_input(
        "User ID",
        key="user_id"
    )

    st.divider()

    # New Conversation
    if st.button(
        "➕ New Conversation",
        use_container_width=True
    ):

        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.session_state.current_sources = []

        st.rerun()

    st.divider()

    # Recent Conversations
    st.subheader("💬 Recent Conversations")

    conversations = load_all_conversations(
        st.session_state.user_id
    )

    if conversations:

        for conversation in conversations:

            thread_id = conversation["thread_id"]
            title = conversation["title"]

            is_active = (
                thread_id == st.session_state.thread_id
            )

            button_label = (
                f"📍 {title}" if is_active
                else f"💬 {title}"
            )

            if st.button(
                button_label,
                key=f"conversation_{thread_id}",
                use_container_width=True
            ):

                history = load_conversation_history(thread_id)

                if history is not None:

                    st.session_state.thread_id = thread_id
                    st.session_state.messages = history
                    st.session_state.current_sources = []

                    st.rerun()

    else:

        st.caption("No conversations yet. Start a new chat!")

    st.divider()

    # Load Previous Conversation Manually
    st.subheader("📂 Load Previous Conversation")

    previous_thread_id = st.text_input(
        "Enter Conversation ID",
        key="previous_thread_id"
    )

    if st.button(
        "Load Conversation",
        use_container_width=True
    ):

        if previous_thread_id.strip():

            history = load_conversation_history(
                previous_thread_id.strip()
            )

            if history is not None:

                st.session_state.thread_id = previous_thread_id.strip()
                st.session_state.messages = history
                st.session_state.current_sources = []

                st.success("Conversation loaded successfully!")
                st.rerun()

        else:

            st.warning("Please enter a conversation ID.")

    st.divider()

    # Current Conversation ID
    st.subheader("🆔 Current Conversation ID")

    st.code(st.session_state.thread_id)

    st.divider()

    # Backend Health Check
    st.subheader("Backend Status")

    try:

        response = requests.get(
            f"{API_URL}/health",
            timeout=5
        )

        if response.status_code == 200:
            st.success("Backend Connected")
        else:
            st.error("Backend Error")

    except requests.exceptions.RequestException:
        st.error("Backend Disconnected")


# ==========================================
# 8. MAIN APPLICATION
# ==========================================

st.title("🤖 Intelligent RAG Assistant")

st.caption(
    "Intelligent Retrieval-Augmented Generation "
    "with Short-Term and Long-Term Memory"
)

st.divider()


# Create Tabs
chat_tab, memory_tab = st.tabs([
    "💬 Chat Assistant",
    "🧠 Long-Term Memory"
])


# ==========================================
# 9. CHAT ASSISTANT TAB
# ==========================================

with chat_tab:

    st.subheader("Chat with your Documents")

    st.caption(
        f"Conversation ID: {st.session_state.thread_id}"
    )

    st.divider()

    # Display Previous Messages
    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message.get("sources"):

                with st.expander("📚 Retrieved Sources"):

                    for source in message["sources"]:
                        st.write(f"📄 {source}")

    # Chat Input
    user_question = st.chat_input(
        "Ask something about your documents..."
    )

    if user_question:

        # Display User Message
        st.session_state.messages.append({
            "role": "user",
            "content": user_question
        })

        with st.chat_message("user"):
            st.markdown(user_question)

        # API Payload
        payload = {
            "user_id": st.session_state.user_id,
            "thread_id": st.session_state.thread_id,
            "question": user_question
        }

        # Generate Assistant Response
        with st.chat_message("assistant"):

            try:

                answer = st.write_stream(
                    stream_response(payload)
                )

                sources = st.session_state.current_sources

                # Display Retrieved Sources
                if sources:

                    with st.expander("📚 Retrieved Sources"):

                        for source in sources:
                            st.write(f"📄 {source}")

                # Save Assistant Message
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except Exception as e:
                st.error(f"Error generating response: {e}")


# ==========================================
# 10. LONG-TERM MEMORY TAB
# ==========================================

with memory_tab:

    st.subheader("🧠 Your Long-Term Memories")

    st.write(
        "Your AI assistant stores useful information "
        "from previous conversations here."
    )

    st.caption(
        f"Memories belonging to User ID: "
        f"{st.session_state.user_id}"
    )

    st.divider()

    # Refresh Memory Button
    if st.button(
        "🔄 Refresh Memories",
        use_container_width=False
    ):

        st.session_state.long_term_memories = (
            load_long_term_memories(
                st.session_state.user_id
            )
        )

    # Display Memories
    memories = st.session_state.long_term_memories

    if memories:

        st.success(f"Total Memories: {len(memories)}")

        for index, memory in enumerate(memories, start=1):

            with st.container(border=True):

                st.markdown(f"### 🧠 Memory {index}")
                st.write(memory)

    else:

        st.info(
            "No memories loaded. Click Refresh Memories "
            "to retrieve your saved memories."
        )
