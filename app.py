from agent import memory
from agent import run_agent


def main():
    print("=" * 50)
    print("Personal Research Agent")
    print(
        "Calculator + RAG + "
        "Memory + LLM Router"
    )
    print("=" * 50)

    print(
        "Type 'exit' to quit.\n"
    )

    while True:
        user_input = input(
            "You: "
        ).strip()

        if user_input.lower() in {
            "exit",
            "quit",
        }:
            print(
                "Agent: Goodbye!"
            )
            break

        if not user_input:
            continue

        # Important:
        # Run routing BEFORE storing
        # current user message.
        result = run_agent(
            user_input
        )

        print(
            f"[Route] "
            f"{result['route']}"
        )

        if result["tool"]:
            print(
                f"[Tool]  "
                f"{result['tool']}"
            )

        print(
            f"Agent: "
            f"{result['answer']}\n"
        )

        # Store conversation only
        # after routing is completed.
        memory.add_user_message(
            user_input
        )

        memory.add_assistant_message(
            result["answer"]
        )


if __name__ == "__main__":
    main()