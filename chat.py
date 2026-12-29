"""Консольный чат помощника автошколы «Жол»."""
import argparse
import sys

from otvet import answer_question, search_only
from poisk import DEFAULT_FAQ, SearchIndex, load_faq

EXIT_WORDS = {"exit", "quit", "выход", "шығу", "шыгу"}


def format_reply(result):
    text = f"Ответ: {result['answer']}"
    if result["source"] is not None:
        quotes = result["quote"]
        if isinstance(quotes, list):
            quotes = "» … «".join(quotes)
        text += f"\nПункт [{result['source']}]: «{quotes}»"
    return text


def run_chat(index, offline=False, single_question=None, top5=False):
    def respond(question):
        if offline:
            return search_only(question, index)
        return answer_question(question, index, top5=top5)

    if single_question is not None:
        print(format_reply(respond(single_question)))
        return
    print("Автошкола «Жол». Пустая строка или «выход» — завершить.")
    while True:
        try:
            question = input("\nВопрос: ").strip()
        except EOFError:
            break
        if not question or question.lower() in EXIT_WORDS:
            break
        print(format_reply(respond(question)))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Чат-помощник автошколы «Жол».")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--top5", action="store_true", help="передать модели пять лучших пунктов")
    modes.add_argument("--offline", action="store_true", help="работать без модели, только поиском")
    parser.add_argument("--faq", default=str(DEFAULT_FAQ), help="путь к файлу справочника JSON")
    parser.add_argument("--question", help="ответить на один вопрос и завершиться")
    args = parser.parse_args(argv)
    try:
        index = SearchIndex(load_faq(args.faq))
    except (OSError, ValueError) as error:
        print(f"Ошибка запуска: {error}", file=sys.stderr)
        return 1
    run_chat(index, offline=args.offline, single_question=args.question, top5=args.top5)
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    sys.exit(main())
