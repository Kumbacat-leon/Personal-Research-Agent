import hashlib
from pathlib import Path

import streamlit as st
from sentence_transformers import SentenceTransformer

import agent
from memory import ConversationMemory
from vector_rag import MODEL_NAME
from vector_rag import VectorRAG


# ============================================================
# Page Configuration
# ============================================================

st.set_page_config(
    page_title="Personal Research Agent",
    page_icon="🤖",
    layout="wide",
)


# ============================================================
# Project Paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

UPLOAD_DIR = (
    PROJECT_ROOT
    / "data"
    / "uploads"
)

UPLOAD_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# Cached Embedding Model
# ============================================================

@st.cache_resource(
    show_spinner=False,
)
def load_embedding_model():
    """
    Load the multilingual embedding model once.

    Streamlit reuses this resource across reruns,
    avoiding repeated model initialization.
    """

    print(
        "[Streamlit Cache] "
        "Loading embedding model..."
    )

    model = SentenceTransformer(
        MODEL_NAME
    )

    print(
        "[Streamlit Cache] "
        "Embedding model ready."
    )

    return model


# ============================================================
# Session State Initialization
# ============================================================

if "messages" not in st.session_state:
    st.session_state.messages = []


if "memory" not in st.session_state:
    st.session_state.memory = (
        ConversationMemory(
            max_turns=6
        )
    )


if "rag_engine" not in st.session_state:
    st.session_state.rag_engine = None


if "indexed_file_hash" not in st.session_state:
    st.session_state.indexed_file_hash = None


if "rag_document" not in st.session_state:
    st.session_state.rag_document = (
        "No document uploaded"
    )


if "rag_chunks" not in st.session_state:
    st.session_state.rag_chunks = 0


# ============================================================
# Connect Session Resources to Agent
# ============================================================

agent.memory = (
    st.session_state.memory
)

if (
    st.session_state.rag_engine
    is not None
):
    agent.rag_engine = (
        st.session_state.rag_engine
    )

    agent.rag_ready = True

else:
    agent.rag_ready = False


# ============================================================
# Helper: Route Metadata
# ============================================================

def render_route_metadata(
    route=None,
    tool=None,
    latency=None,
):
    """
    Display route, tool and latency information.

    Keeping latency handling inside this function
    prevents undefined-variable errors.
    """

    if route:
        st.caption(
            f"Route: {route}"
        )

    if tool:
        st.caption(
            f"Tool: {tool}"
        )

    if latency is None:
        return

    try:
        latency_value = float(
            latency
        )

    except (
        TypeError,
        ValueError,
    ):
        return

    if route == "rag":
        label = (
            "Retrieval latency"
        )

    elif route == "llm":
        label = (
            "LLM latency"
        )

    elif route == "calculator":
        label = (
            "Tool latency"
        )

    else:
        label = "Latency"

    st.caption(
        f"{label}: "
        f"{latency_value:.3f} s"
    )


# ============================================================
# Sidebar
# ============================================================

with st.sidebar:
    st.header(
        "📚 Knowledge Base"
    )

    uploaded_file = st.file_uploader(
        "Upload a TXT or PDF document",
        type=[
            "txt",
            "pdf",
        ],
    )

    # --------------------------------------------------------
    # Document Upload and Vector Index
    # --------------------------------------------------------

    if uploaded_file is not None:
        file_bytes = (
            uploaded_file.getvalue()
        )

        file_hash = (
            hashlib.sha256(
                file_bytes
            ).hexdigest()
        )

        # Build a new index only if
        # the uploaded document changed.
        if (
            st.session_state.indexed_file_hash
            != file_hash
        ):
            save_path = (
                UPLOAD_DIR
                / uploaded_file.name
            )

            save_path.write_bytes(
                file_bytes
            )

            try:
                with st.spinner(
                    "Building semantic "
                    "vector index..."
                ):
                    # Load cached model.
                    embedding_model = (
                        load_embedding_model()
                    )

                    # Create new RAG engine.
                    new_rag_engine = (
                        VectorRAG()
                    )

                    # Inject cached model.
                    new_rag_engine.model = (
                        embedding_model
                    )

                    chunk_count = (
                        new_rag_engine
                        .build_index(
                            str(
                                save_path
                            )
                        )
                    )

                # Save engine in session.
                st.session_state.rag_engine = (
                    new_rag_engine
                )

                st.session_state.indexed_file_hash = (
                    file_hash
                )

                st.session_state.rag_document = (
                    uploaded_file.name
                )

                st.session_state.rag_chunks = (
                    chunk_count
                )

                # Inject into Agent.
                agent.rag_engine = (
                    new_rag_engine
                )

                agent.rag_ready = True

                if hasattr(
                    agent,
                    "RAG_DOCUMENT",
                ):
                    agent.RAG_DOCUMENT = (
                        save_path
                    )

                print(
                    "[Streamlit Cache] "
                    "Vector index ready: "
                    f"{chunk_count} chunks."
                )

                st.success(
                    f"Indexed "
                    f"{chunk_count} chunks."
                )

            except Exception as exc:
                agent.rag_ready = False

                st.error(
                    "Failed to build "
                    "the vector index."
                )

                st.exception(
                    exc
                )

        else:
            # Restore RAG engine after rerun.
            if (
                st.session_state.rag_engine
                is not None
            ):
                agent.rag_engine = (
                    st.session_state.rag_engine
                )

                agent.rag_ready = True

            st.caption(
                "✓ Vector index already loaded."
            )

    # --------------------------------------------------------
    # Knowledge Base Status
    # --------------------------------------------------------

    st.divider()

    st.subheader(
        "Current Knowledge Base"
    )

    st.write(
        st.session_state.rag_document
    )

    if (
        st.session_state.rag_chunks
        > 0
    ):
        st.caption(
            f"{st.session_state.rag_chunks} chunks"
        )

        st.caption(
            "Vector Store: FAISS"
        )

        st.caption(
            "Embedding: "
            "Multilingual MiniLM"
        )

    else:
        st.caption(
            "No vector index loaded."
        )

    # --------------------------------------------------------
    # Force RAG Mode
    # --------------------------------------------------------

    st.divider()

    document_mode = (
        st.checkbox(
            "Force document search",
            value=False,
            help=(
                "When enabled, every "
                "question is routed "
                "to Vector RAG."
            ),
        )
    )

    # --------------------------------------------------------
    # Clear Conversation
    # --------------------------------------------------------

    st.divider()

    if st.button(
        "🗑️ Clear Conversation",
        use_container_width=True,
    ):
        st.session_state.messages = []

        st.session_state.memory.clear()

        st.rerun()


# ============================================================
# Main Header
# ============================================================

st.title(
    "🤖 Personal Research Agent"
)

st.caption(
    "Agent Router · Vector RAG · "
    "Tool Calling · Conversation Memory · "
    "Local LLM"
)


# ============================================================
# Architecture
# ============================================================

with st.expander(
    "Agent Architecture",
    expanded=False,
):
    st.code(
        """
User Query
    │
    ▼
Agent Router
    │
    ├── Calculator Tool
    │
    ├── Conversation Memory
    │
    ├── General LLM
    │       │
    │       ▼
    │   Ollama + Qwen2.5
    │
    └── Vector RAG
            │
            ▼
        PDF / TXT
            │
            ▼
       Text Chunking
            │
            ▼
 Multilingual Embedding
            │
            ▼
     FAISS Vector Index
            │
            ▼
     Semantic Retrieval
            │
            ▼
       Top-K Context
            │
            ▼
    Ollama + Qwen2.5
            │
            ▼
     Grounded Answer
        """,
        language="text",
    )


# ============================================================
# Component Status
# ============================================================

status_col1, status_col2, status_col3 = (
    st.columns(3)
)


with status_col1:
    if agent.rag_ready:
        st.success(
            "Vector RAG: Ready"
        )

    else:
        st.info(
            "Vector RAG: No document"
        )


with status_col2:
    st.success(
        "Memory: Ready"
    )


with status_col3:
    st.success(
        "Calculator: Ready"
    )


# ============================================================
# Display Conversation History
# ============================================================

for message in (
    st.session_state.messages
):
    role = message.get(
        "role",
        "assistant",
    )

    content = message.get(
        "content",
        "",
    )

    with st.chat_message(
        role
    ):
        st.markdown(
            content
        )

        # Only assistant messages contain
        # route metadata.
        if role == "assistant":
            render_route_metadata(
                route=message.get(
                    "route"
                ),
                tool=message.get(
                    "tool"
                ),
                latency=message.get(
                    "latency"
                ),
            )


# ============================================================
# Chat Input
# ============================================================

user_input = st.chat_input(
    "Ask the agent something..."
)


# ============================================================
# Process New User Message
# ============================================================

if user_input:

    # --------------------------------------------------------
    # Save User Message
    # --------------------------------------------------------

    user_message = {
        "role": "user",
        "content": user_input,
    }

    st.session_state.messages.append(
        user_message
    )

    with st.chat_message(
        "user"
    ):
        st.markdown(
            user_input
        )

    # --------------------------------------------------------
    # Prepare Routing Input
    # --------------------------------------------------------

    routed_input = (
        user_input
    )

    if document_mode:
        routed_input = (
            f"doc: {user_input}"
        )

    # --------------------------------------------------------
    # Run Agent
    # --------------------------------------------------------

    try:
        with st.spinner(
            "Agent is thinking..."
        ):
            result = (
                agent.run_agent(
                    routed_input
                )
            )

    except Exception as exc:
        result = {
            "route": "error",
            "tool": None,
            "answer": (
                "Agent execution failed.\n\n"
                f"{type(exc).__name__}: "
                f"{exc}"
            ),
            "latency": None,
        }

    # --------------------------------------------------------
    # Extract Result Safely
    # --------------------------------------------------------

    answer = result.get(
        "answer",
        "No answer returned.",
    )

    route = result.get(
        "route"
    )

    tool = result.get(
        "tool"
    )

    latency = result.get(
        "latency"
    )

    # --------------------------------------------------------
    # Update Conversation Memory
    # --------------------------------------------------------

    agent.memory.add_user_message(
        user_input
    )

    agent.memory.add_assistant_message(
        answer
    )

    # --------------------------------------------------------
    # Save Assistant Message
    # --------------------------------------------------------

    assistant_message = {
        "role": "assistant",
        "content": answer,
        "route": route,
        "tool": tool,
        "latency": latency,
    }

    st.session_state.messages.append(
        assistant_message
    )

    # --------------------------------------------------------
    # Display Current Assistant Message
    # --------------------------------------------------------

    with st.chat_message(
        "assistant"
    ):
        st.markdown(
            answer
        )

        render_route_metadata(
            route=route,
            tool=tool,
            latency=latency,
        )