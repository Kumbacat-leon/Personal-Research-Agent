import re
import time
from pathlib import Path

from llm import ask_llm
from llm import generate_rag_answer
from memory import ConversationMemory
from tools import calculator_tool
from vector_rag import VectorRAG


# ============================================================
# Conversation Memory
# ============================================================

memory = ConversationMemory(
    max_turns=6
)


# ============================================================
# Calculator Router
# ============================================================

CALCULATION_PREFIXES = (
    "calculate ",
    "calc ",
    "计算 ",
    "帮我计算 ",
)


MATH_PATTERN = re.compile(
    r"^[0-9+\-*/%.()\s_a-zA-Z]+$"
)


def extract_math_expression(
    user_input: str,
) -> str:
    """
    Remove calculator command prefix
    and return the mathematical expression.
    """

    text = user_input.strip()
    lowered = text.lower()

    for prefix in CALCULATION_PREFIXES:
        if lowered.startswith(prefix):
            return text[
                len(prefix):
            ].strip()

    return text


def should_use_calculator(
    user_input: str,
) -> bool:
    """
    Decide whether a user request should
    be routed to the calculator tool.
    """

    text = user_input.strip()
    lowered = text.lower()

    if lowered.startswith(
        CALCULATION_PREFIXES
    ):
        return True

    if MATH_PATTERN.fullmatch(text):
        contains_number = any(
            char.isdigit()
            for char in text
        )

        contains_operator = any(
            char in "+-*/%"
            for char in text
        )

        return (
            contains_number
            and contains_operator
        )

    return False


# ============================================================
# Vector RAG
# ============================================================

PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parent
)


RAG_DOCUMENT = (
    PROJECT_ROOT
    / "data"
    / "agent_notes.txt"
)


# Important:
# Do NOT build an index here.
#
# Streamlit will create / restore the
# cached VectorRAG engine after a document
# is uploaded.
rag_engine = VectorRAG()

rag_ready = False


# ============================================================
# Optional RAG Configuration
# ============================================================

def configure_rag(
    file_path: str,
) -> dict:
    """
    Build a new semantic vector index.

    This function is kept for CLI compatibility.
    Streamlit may inject its own cached rag_engine.
    """

    global rag_engine
    global rag_ready
    global RAG_DOCUMENT

    try:
        new_engine = VectorRAG()

        chunk_count = (
            new_engine.build_index(
                file_path
            )
        )

        rag_engine = new_engine
        rag_ready = True

        RAG_DOCUMENT = Path(
            file_path
        )

        return {
            "success": True,
            "chunks": chunk_count,
            "document": str(
                RAG_DOCUMENT
            ),
        }

    except Exception as exc:
        rag_ready = False

        return {
            "success": False,
            "chunks": 0,
            "error": (
                f"{type(exc).__name__}: "
                f"{exc}"
            ),
        }


# ============================================================
# RAG Router
# ============================================================

RAG_PREFIXES = (
    "rag:",
    "doc:",
    "document:",
    "根据文档",
    "根据资料",
    "查询文档",
    "搜索文档",
)


RAG_KEYWORDS = (
    # Chinese document-related intent
    "这份简历",
    "简历中",
    "简历里",
    "根据简历",
    "候选人",
    "文档中",
    "文档里",
    "根据文档",
    "资料中",
    "资料里",
    "根据资料",

    # English document-related intent
    "this resume",
    "the resume",
    "candidate",
    "according to the document",
    "in the document",
    "according to the resume",
)


def should_use_rag(
    user_input: str,
) -> bool:
    """
    Decide whether the request should
    use document retrieval.
    """

    lowered = (
        user_input
        .lower()
        .strip()
    )

    if lowered.startswith(
        RAG_PREFIXES
    ):
        return True

    return any(
        keyword in lowered
        for keyword in RAG_KEYWORDS
    )


def extract_rag_query(
    user_input: str,
) -> str:
    """
    Remove explicit RAG routing prefixes.
    """

    text = user_input.strip()
    lowered = text.lower()

    for prefix in RAG_PREFIXES:
        if lowered.startswith(prefix):
            return text[
                len(prefix):
            ].strip()

    return text


def filter_rag_results(
    results: list,
    threshold: float = 0.15,
) -> list:
    """
    Remove low-confidence semantic matches.
    """

    return [
        item
        for item in results
        if item.get(
            "score",
            0.0,
        ) >= threshold
    ]


# ============================================================
# Memory Router
# ============================================================

def normalize_command(
    user_input: str,
) -> str:
    """
    Normalize memory commands.
    """

    return (
        user_input
        .strip()
        .lower()
        .replace(
            "？",
            "?",
        )
    )


MEMORY_SHOW_COMMANDS = {
    "memory",
    "show memory",
    "show history",
    "history",
    "显示记忆",
    "显示历史",
    "查看记忆",
    "查看历史",
}


MEMORY_RECALL_COMMANDS = {
    "what did i ask before?",
    "what did i just ask?",
    "what was my previous question?",
    "我刚才问了什么?",
    "我刚才问了什么",
    "我上一个问题是什么?",
    "我上一个问题是什么",
}


# ============================================================
# Main Agent Router
# ============================================================

def run_agent(
    user_input: str,
) -> dict:
    """
    Route user requests between:

    1. Conversation Memory
    2. Calculator Tool
    3. Vector RAG + Ollama Generation
    4. General Ollama LLM
    """

    user_input = user_input.strip()

    if not user_input:
        return {
            "route": "none",
            "tool": None,
            "answer": (
                "Please enter a question."
            ),
            "latency": None,
        }

    command = normalize_command(
        user_input
    )

    # ========================================================
    # Route 1: Show Conversation Memory
    # ========================================================

    if command in MEMORY_SHOW_COMMANDS:
        return {
            "route": "memory",
            "tool": (
                "conversation_memory"
            ),
            "answer": (
                memory.get_recent_context()
            ),
            "latency": None,
        }

    # ========================================================
    # Route 2: Recall Previous Question
    # ========================================================

    if command in MEMORY_RECALL_COMMANDS:
        last_message = (
            memory.get_last_user_message()
        )

        if last_message:
            answer = (
                "Your previous question was: "
                f"{last_message}"
            )

        else:
            answer = (
                "There is no previous "
                "user message."
            )

        return {
            "route": "memory",
            "tool": (
                "conversation_memory"
            ),
            "answer": answer,
            "latency": None,
        }

    # ========================================================
    # Route 3: Calculator
    # ========================================================

    if should_use_calculator(
        user_input
    ):
        expression = (
            extract_math_expression(
                user_input
            )
        )

        start_time = (
            time.perf_counter()
        )

        answer = calculator_tool(
            expression
        )

        tool_time = (
            time.perf_counter()
            - start_time
        )

        return {
            "route": "calculator",
            "tool": (
                "calculator_tool"
            ),
            "answer": answer,
            "latency": tool_time,
        }

    # ========================================================
    # Route 4: Vector RAG
    # ========================================================

    if should_use_rag(
        user_input
    ):
        if not rag_ready:
            return {
                "route": "rag",
                "tool": (
                    "vector_rag_retriever"
                ),
                "answer": (
                    "No document knowledge base "
                    "is currently loaded. "
                    "Please upload a TXT or PDF "
                    "document first."
                ),
                "latency": None,
            }

        query = extract_rag_query(
            user_input
        )

        # ----------------------------------------------------
        # Semantic Retrieval
        # ----------------------------------------------------

        retrieval_start = (
            time.perf_counter()
        )

        try:
            results = (
                rag_engine.retrieve(
                    query,
                    top_k=3,
                )
            )

        except Exception as exc:
            return {
                "route": "rag",
                "tool": (
                    "vector_rag_retriever"
                ),
                "answer": (
                    "Vector retrieval failed: "
                    f"{type(exc).__name__}: "
                    f"{exc}"
                ),
                "latency": None,
            }

        retrieval_time = (
            time.perf_counter()
            - retrieval_start
        )

        # ----------------------------------------------------
        # Confidence Filtering
        # ----------------------------------------------------

        useful_results = (
            filter_rag_results(
                results,
                threshold=0.15,
            )
        )

        if not useful_results:
            return {
                "route": "rag",
                "tool": (
                    "vector_rag_retriever"
                ),
                "answer": (
                    "No sufficiently relevant "
                    "information was found "
                    "in the uploaded document."
                ),
                "latency": retrieval_time,
            }

        # ----------------------------------------------------
        # RAG Generation
        #
        # Retrieved document context
        #        ↓
        # Local Qwen via Ollama
        #        ↓
        # Natural-language answer
        # ----------------------------------------------------

        answer = generate_rag_answer(
            question=query,
            retrieved_results=(
                useful_results
            ),
            conversation_context=(
                memory.get_recent_context()
            ),
        )

        return {
            "route": "rag",
            "tool": (
                "vector_rag_retriever"
            ),
            "answer": answer,
            "latency": retrieval_time,
        }

    # ========================================================
    # Route 5: General Local LLM
    # ========================================================

    llm_start = (
        time.perf_counter()
    )

    answer = ask_llm(
        user_input,
        memory.get_recent_context(),
    )

    llm_time = (
        time.perf_counter()
        - llm_start
    )

    return {
        "route": "llm",
        "tool": (
            "ollama_qwen2.5"
        ),
        "answer": answer,
        "latency": llm_time,
    }