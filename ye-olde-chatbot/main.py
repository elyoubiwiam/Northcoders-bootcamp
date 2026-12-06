from rich import print
from rich.markup import escape

from chatbot import Chatbot

EXIT_WORDS = {"quit", "exit", "bye"}


def main():
    bot = Chatbot()

    print("[bold cyan]Welcome to Ye Olde Chatbot![/bold cyan]")
    print("Type 'quit' to leave or 'reset' to start a new conversation.\n")
    print(f"[dim]System prompt: {escape(bot.system_prompt.strip())}[/dim]\n")

    while True:
        try:
            user_input = input("User: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n[bold cyan]Goodbye![/bold cyan]")
            break

        if not user_input:
            continue

        if user_input.lower() in EXIT_WORDS:
            print("[bold cyan]Goodbye![/bold cyan]")
            break

        if user_input.lower() == "reset":
            bot.reset_history()
            print("[dim]Conversation reset.[/dim]\n")
            continue

        reply = bot.generate_reply(user_input)
        print(f"[bold green]Bot:[/bold green] {escape(reply)}\n")


if __name__ == "__main__":
    main()