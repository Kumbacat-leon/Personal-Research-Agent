import json
import os
import urllib.error
import urllib.request


OLLAMA_HOST = os.getenv(
    "OLLAMA_HOST",
    "http://localhost:11434",
)

OLLAMA_MODEL = os.getenv(
    "OLLAMA_MODEL",
    "qwen2.5:1.5b",
)


def _ollama_chat(
    messages: list,
    timeout: int = 180,
) -> str:
    """
    Send chat messages to the local Ollama API.
    """

    url = (
        f"{OLLAMA_HOST}/api/chat"
    )

    payload = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": False,

        # Keep the model in memory so that
        # consecutive questions respond faster.
        "keep_alive": "10m",

        "options": {
            "temperature": 0.2,
        },
    }

    request_data = json.dumps(
        payload
    ).encode("utf-8")

    request = urllib.request.Request(
        url,
        data=request_data,
        headers={
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(
            request,
            timeout=timeout,
        ) as response:

            response_data = json.loads(
                response.read().decode(
                    "utf-8"
                )
            )

    except urllib.error.URLError as exc:
        return (
            "Ollama connection error: "
            f"{exc}. "
            "Please make sure Ollama is running."
        )

    except TimeoutError:
        return (
            "Ollama request timed out."
        )

    except Exception as exc:
        return (
            "Ollama error: "
            f"{type(exc).__name__}: {exc}"
        )

    message = response_data.get(
        "message",
        {},
    )

    content = message.get(
        "content",
        "",
    )

    if not content:
        return (
            "Ollama returned an empty response."
        )

    return content.strip()


def ask_llm(
    user_input: str,
    conversation_context: str = "",
) -> str:
    """
    General LLM route using local Ollama.
    """

    system_prompt = (
        "You are the language model component "
        "of a Personal Research Agent. "
        "Answer clearly and concisely. "
        "Use conversation history when relevant. "
        "Respond in the same language as the user."
    )

    user_prompt = (
        "Conversation history:\n"
        f"{conversation_context}\n\n"
        "Current user question:\n"
        f"{user_input}"
    )

    messages = [
        {
            "role": "system",
            "content": system_prompt,
        },
        {
            "role": "user",
            "content": user_prompt,
        },
    ]

    return _ollama_chat(
        messages
    )


def generate_rag_answer(
    question: str,
    retrieved_results: list,
    conversation_context: str = "",
) -> str:
    """
    Generate a grounded answer using
    retrieved document context.
    """

    if not retrieved_results:
        return (
            "No relevant document context "
            "was found."
        )

    context_blocks = []

    for number, item in enumerate(
        retrieved_results,
        start=1,
    ):
        score = item.get(
            "score",
            0.0,
        )

        text = item.get(
            "text",
            "",
        )

        context_blocks.append(
            f"[Document Context {number}]\n"
            f"Similarity: {score:.3f}\n"
            f"{text}"
        )

    document_context = "\n\n".join(
        context_blocks
    )

    system_prompt = (
        "You are the RAG generation component "
        "of a Personal Research Agent. "
        "Answer the user's question using only "
        "the supplied document context. "
        "Do not invent facts that are not "
        "supported by the document. "
        "If the document does not contain enough "
        "information, clearly say so. "
        "Respond in the same language as the user. "
        "Prefer concise and structured answers."
    )

    user_prompt = (
        "Conversation history:\n"
        f"{conversation_context}\n\n"

        "Retrieved document context:\n"
        f"{document_context}\n\n"

        "User question:\n"
        f"{question}"
    )

    messages = [
        {
            "role": "system",
            "content": system_prompt,
        },
        {
            "role": "user",
            "content": user_prompt,
        },
    ]

    return _ollama_chat(
        messages
    )