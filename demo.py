"""Interactive local demonstration using saved CareRelay inference functions."""

import json

from src.agent import run_agent
from src.memory import Memory
from src.text import classify_ticket, lightly_clean_text
from src.tools import predict_refund_risk


MENU = """
1. Care chat (order questions, policies and memory)
2. Classify a support ticket
3. Check refund risk for an existing order
4. Show the last chat response and tool trace
5. Reset chat memory
0. Exit
"""


def show_json(value: dict) -> None:
    """Print inspectable outputs without changing inference values."""
    print(json.dumps(value, indent=2, ensure_ascii=False))


def chat(session: Memory) -> dict | None:
    """Keep one conversation active until /back returns to the menu."""
    print("Ask a care question. Enter /back for the menu.")
    print("Example: My order ORD000266 is late. Am I eligible for compensation?")
    last_response = None
    while True:
        message = input("You: ").strip()
        if message == "/back":
            return last_response
        if not message:
            print("Enter a nonblank message.")
            continue
        try:
            response = run_agent(message, session)
        except (OSError, ValueError, KeyError, RuntimeError):
            print(
                "Care inference is unavailable. Check saved artifacts "
                "and the local embedding cache."
            )
            continue
        last_response = response
        print(f"CareRelay: {response['answer']}")
        perception = response.get("perception", {})
        if perception.get("category") is not None:
            print(f"Ticket category: {perception['category']}")
        actions = [step["action"] for step in response.get("trace", [])]
        print("Tools: " + (" -> ".join(actions) if actions else "none"))


def main() -> None:
    """Run a read-only demo; exit cleanly on EOF or Ctrl+C."""
    session = Memory()
    last_response = None
    print("CareRelay - local synthetic care demonstration")
    print("Uses saved models and a deterministic mock responder; no training.")
    print("Risk flags require human review. No refunds or payments are issued.")
    print("Chat memory resets on exit. First inference may take longer to load models.")
    try:
        while True:
            print(MENU)
            choice = input("Choose: ").strip()
            try:
                if choice == "0":
                    break
                if choice == "1":
                    response = chat(session)
                    if response is not None:
                        last_response = response
                elif choice == "2":
                    text = input("Ticket text: ").strip()
                    if not lightly_clean_text(text):
                        print("Enter ticket text containing words.")
                        continue
                    category, confidence = classify_ticket(text)
                    show_json({"category": category, "confidence": confidence})
                    print("Confidence is a model score, not a calibrated guarantee.")
                elif choice == "3":
                    order_id = input("Order ID (example ORD000266): ").strip()
                    show_json(predict_refund_risk(order_id))
                    print(
                        "A true flag requests human review; "
                        "it does not decide a refund."
                    )
                elif choice == "4":
                    if last_response is None:
                        print("No chat response yet.")
                    else:
                        show_json(last_response)
                elif choice == "5":
                    session = Memory()
                    last_response = None
                    print("Chat memory and the saved response were cleared.")
                else:
                    print("Choose a menu number from 0 to 5.")
            except (OSError, ValueError, KeyError, RuntimeError):
                print(
                    "Inference is unavailable. Check saved artifacts "
                    "and the local embedding cache."
                )
    except (EOFError, KeyboardInterrupt):
        print()
    print("Demo closed.")


if __name__ == "__main__":
    main()
