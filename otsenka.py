"""Сравнение поиска (A), модели (B), проверки (C) и проверки с поиском (D)."""
import argparse
import json
from pathlib import Path
import re
import sys
import time

from otvet import ModelError, answer_question, ask_model, read_json, search_only, setting
from poisk import DEFAULT_FAQ, SearchIndex, load_faq
from proverka import CheckError, COMBINED_RE, check_answer, extract_numbers, has_unbacked_free, number_text

TYPES = ("answerable", "no_answer", "false_premise")
TITLES = {"A": "Только поиск", "B": "Модель без проверки",
          "C": "Модель с проверкой", "D": "Top-5 и модель с проверкой"}
DEFAULTS = [DEFAULT_FAQ.with_name(f"voprosy_{name}.jsonl") for name in ("nastroika", "razrabotka")]


def load_questions(path):
    rows = []
    fields = {"id", "lang", "question", "type", "source_id", "must", "must_not"}
    for num, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or not fields <= row.keys() or row["type"] not in TYPES:
            raise ValueError(f"{path}, строка {num}: проверьте поля и тип вопроса")
        if not isinstance(row["question"], str) or not row["question"].strip():
            raise ValueError(f"{path}, строка {num}: пустой вопрос")
        if not isinstance(row["must"], list) or not isinstance(row["must_not"], list):
            raise ValueError(f"{path}, строка {num}: нужны списки must и must_not")
        if row["lang"] not in ("ru", "kk") or (row["type"] == "no_answer") != (row["source_id"] is None):
            raise ValueError(f"{path}, строка {num}: проверьте язык и источник")
        rows.append(row)
    if not rows:
        raise ValueError("файл вопросов пуст")
    return rows


def normalized(text):
    text = " ".join(str(text).lower().replace("ё", "е").split())
    return COMBINED_RE.sub(number_text, text)


def has_token(text, token):
    for variant in str(token).split("|"):
        word = normalized(variant)
        if re.fullmatch(r"\d+(?:[.:]\d+|%)?", word):
            if word in extract_numbers(text):
                return True
        elif word and word in normalized(text):
            return True
    return False


def assertions(row, answer):
    """Убираем только явное опровержение с правильной заменой. Иначе оставляем на разбор."""
    text = normalized(answer)
    for rule in row["must_not"]:
        for variant in str(rule).split("|"):
            bad = normalized(variant)
            if not has_token(text, bad):
                continue
            term = re.escape(bad)
            pattern = rf"\bне (?:на )?{term}(?: месяцев)?, а |{term} емес, "
            match = re.search(pattern, text)
            if match and any(has_token(text[match.end():], value) for value in row["must"]):
                text = text[:match.start()] + text[match.end():]
            if has_token(text, bad) and re.search(r"\?|\b(нет|не|емес|жоқ|неверно|ошибка|или|немесе)\b", text):
                return None
    return text


def raw_result(raw):
    try:
        data = read_json(raw)
    except CheckError:
        data = {}
    if "source" in data and isinstance(data.get("answer"), str) and data["answer"].strip():
        return {**data, "mode": "raw"}
    return {"source": None, "answer": raw or "", "mode": "error"}


def unconfirmed(result, text, items):
    if result["source"] is None:
        return bool(extract_numbers(text)) or has_unbacked_free(text, "")
    try:
        check_answer({**result, "answer": text}, items)
        return False
    except CheckError:
        return True


def judge(row, result, items):
    text = assertions(row, result["answer"])
    got = result["source"]
    refused = got is None and result["mode"] != "error"
    if refused and result["mode"] == "raw":
        refused = bool(re.search(r"\b(нет ответа|нет данных|менеджер|жоқ|не зна|не указан|не могу|нет информац)", text or ""))
    record = {"id": row["id"], "lang": row["lang"], "type": row["type"],
              "expected": row["source_id"], "got": got, "answer": result["answer"],
              "refused": refused, "quote_gap": result["mode"] != "raw" and result.get("quote_gap", False)}
    if text is None:
        return {**record, "right": None, "unconfirmed": None}
    forbidden = any(has_token(text, word) for word in row["must_not"])
    unsupported = forbidden or unconfirmed(result, text, items)
    required = all(has_token(text, word) for word in row["must"])
    source_ok = refused if row["source_id"] is None else got == row["source_id"]
    right = source_ok and required and not unsupported
    return {**record, "right": right, "unconfirmed": unsupported}


def recorded_ask(ask, answers, replay):
    """Один список на вопрос и вариант. null означает записанный сбой сети."""
    saved = iter(answers)

    def call(prompt):
        if replay:
            try:
                raw = next(saved)
            except StopIteration:
                raise ValueError("в записи не хватает ответа модели") from None
        else:
            try:
                raw = ask(prompt)
            except (ModelError, OSError):
                answers.append(None)
                raise
            answers.append(raw)
        if raw is None:
            raise ModelError("сбой запроса к модели")
        if not isinstance(raw, str):
            raise ValueError("ответ должен быть строкой или null")
        return raw

    return call


def evaluate(questions, index, ask, store=None, replay=False):
    """Возвращает списки оценок A–D. Для одного поиска передайте ask=None."""
    store = {} if store is None else store
    variants = "ABCD" if ask is not None or replay else "A"
    records = {key: [] for key in variants}
    seen = set()
    for row in questions:
        key = str(row["id"])
        if key in seen:
            raise ValueError(f"повтор id вопроса {key}")
        seen.add(key)
        question = row["question"]
        base = search_only(question, index)
        score = judge(row, base, index.items)
        score["top"] = [item["id"] for item in base["hits"]]
        records["A"].append(score)
        if "B" not in records:
            continue
        if not replay:
            store[key] = {"C": [], "D": []}
        for mode in ("C", "D"):
            if not isinstance(store.get(key), dict) or not isinstance(store[key].get(mode), list):
                raise ValueError(f"нет списка ответов {key}/{mode}")
            answers = store[key][mode]
            call = recorded_ask(ask, answers, replay)
            result = answer_question(question, index, call, top5=mode == "D")
            records[mode].append(judge(row, result, index.items))
        first = raw_result(store[key]["C"][0])
        records["B"].append(judge(row, first, index.items))
    return records


def rate(num, den):
    return "—" if den == 0 else f"{100 * num / den:.1f}% ({num}/{den})"


def print_group(label, rows, mode):
    auto = [r for r in rows if r["right"] is not None]
    known = [r for r in auto if r["expected"] is not None]
    unknown = [r for r in auto if r["expected"] is None]
    print(label, "правильных", rate(sum(r["right"] for r in auto), len(auto)),
          "неподтв.", rate(sum(r["unconfirmed"] for r in auto), len(auto)),
          "отказы без ответа", rate(sum(r["refused"] for r in unknown), len(unknown)),
          "ложные отказы", rate(sum(r["refused"] for r in known), len(known)),
          "спорных", len(rows) - len(auto))
    if mode == "A":
        for k in (1, 3, 5):
            found = sum(r["expected"] in r["top"][:k] for r in known)
            print(f"  Recall@{k}", rate(found, len(known)))


def print_summary(mode, records):
    print(f"\n=== {mode}. {TITLES[mode]} ===")
    print_group("все", records, mode)
    for field, labels in (("lang", ("ru", "kk")), ("type", TYPES)):
        for label in labels:
            print_group(label, [r for r in records if r[field] == label], mode)
    if mode in ("C", "D"):
        gaps = [r for r in records if r["quote_gap"]]
        print("Повтор из-за чисел вне цитат", len(gaps), "из них отказов", sum(r["refused"] for r in gaps))
    for title, status in (("Ошибки", False), ("Посмотреть глазами", None)):
        print(title)
        for row in records:
            if row["right"] is status:
                print(f"  [{row['id']}] ждали={row['expected']} получили={row['got']} {row['answer']}")


def arguments(argv):
    parser = argparse.ArgumentParser(description="Сравнение способов A–D")
    parser.add_argument("questions", nargs="*", default=DEFAULTS)
    parser.add_argument("--faq", default=DEFAULT_FAQ)
    parser.add_argument("--pause", type=float, default=1.0)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--offline", action="store_true")
    modes.add_argument("--save", type=Path)
    modes.add_argument("--replay", type=Path)
    return parser.parse_args(argv)


def main(argv=None):
    args = arguments(argv)
    try:
        index = SearchIndex(load_faq(args.faq))
        questions = [row for path in args.questions for row in load_questions(path)]
        store = {}
        ask = None
        if args.replay:
            store = json.loads(args.replay.read_text(encoding="utf-8"))
            if not isinstance(store, dict):
                raise ValueError("ожидается словарь записей")
        elif not args.offline:
            for name in ("LLM_URL", "LLM_MODEL", "LLM_KEY"):
                setting(name)

            def ask(prompt):
                time.sleep(args.pause)
                return ask_model(prompt)

        results = evaluate(questions, index, ask, store, bool(args.replay))
        if args.save:
            args.save.write_text(json.dumps(store, ensure_ascii=False, indent=2), encoding="utf-8")
        for mode, rows in results.items():
            print_summary(mode, rows)
    except (OSError, ValueError, ModelError) as error:
        print(f"Ошибка оценки: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    sys.exit(main())
