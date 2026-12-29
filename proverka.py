"""Проверка ответа языковой модели по найденным пунктам справочника."""
from decimal import Decimal
import re

COMBINED_RE = re.compile(
    r"(?<!\d)(\d{1,2}):(\d{2})(?!\d)"
    r"|(?<!\d)(\d+(?:[.,]\d+)?)[ \t\u00a0]*(?:тыс\.(?!\w)|тыс(?!\w)|тысяч[аиуе]?(?!\w)|мың(?!\w)|мын(?!\w))"
    r"|(?<!\d)(\d{1,3}(?:[ \t\u00a0]\d{3})+|\d+(?:[.,]\d+)?)([ \t\u00a0]*(?:%|процент\w*|пайыз\w*))?",
    re.IGNORECASE,
)
FREE_CLAIM_RE = re.compile(r"\b(бесплатн\w*|тегін|тегин|даром|ақысыз|без доплаты)\b", re.IGNORECASE)
FREE_ALLOWED = ("бесплатн", "тегін", "без доплат", "ақысыз", "қажеті жоқ")


class CheckError(Exception):
    """Ответ модели не прошёл сверку со справочником."""


class QuoteNumberError(CheckError):
    """Число есть в пункте, но отсутствует в выдержках."""


def _format_number(raw, scale=1, percent=False):
    value = Decimal("".join(raw.split()).replace(",", ".")) * scale
    text = format(value.normalize(), "f")
    return f"{text}%" if percent else text


def extract_numbers(text):
    """Приводит суммы («150 000», «150000», «150 тыс.»), время и проценты к одному виду."""
    return {number_text(match) for match in COMBINED_RE.finditer(text)}


def number_text(match):
    hour, minute, thous, num, pct = match.groups()
    if hour:
        return f"{int(hour)}:{minute}"
    if thous:
        return _format_number(thous, scale=1000)
    return _format_number(num, percent=bool(pct))


def has_unbacked_free(answer, item_text):
    supported = any(marker in item_text.lower() for marker in FREE_ALLOWED)
    return bool(FREE_CLAIM_RE.search(answer)) and not supported


def read_quotes(data, item):
    quotes = data.get("quote", data.get("quotes"))
    if isinstance(quotes, str):
        quotes = [quotes]
    if not isinstance(quotes, list) or not 1 <= len(quotes) <= 2:
        raise CheckError("нужна одна или две цитаты в quote")
    for quote in quotes:
        if not isinstance(quote, str) or len(quote.strip()) < 10:
            raise CheckError("слишком короткая цитата в quote")
        if quote not in item["ru"] and quote not in item["kk"]:
            raise CheckError("цитата не найдена дословно в выбранном пункте")
    return quotes


def check_answer(data, hits, question=""):
    """Проверяет источник, дословную цитату и числа; числа только из вопроса не подтверждают ответ."""
    if not isinstance(data, dict) or "source" not in data or "answer" not in data:
        raise CheckError("в JSON должны быть поля answer, source и quote")
    source = data.get("source")
    if source is None:
        return None
    by_id = {item["id"]: item for item in hits}
    if not isinstance(source, str) or source not in by_id:
        raise CheckError(f"источник {source!r} не входит в найденные пункты")
    answer = data["answer"]
    if not isinstance(answer, str) or not answer.strip():
        raise CheckError("поле answer пустое")
    item = by_id[source]
    quotes = read_quotes(data, item)
    blob = item["ru"] + "\n" + item["kk"]
    numbers = extract_numbers(answer)
    extra = sorted(numbers - extract_numbers(blob))
    if extra:
        bad = extra[0]
        if bad in extract_numbers(question):
            raise CheckError(f"число {bad} взято из вопроса клиента, а в пункте {source} его нет")
        raise CheckError(f"числа {bad} нет в пункте {source}")
    if has_unbacked_free(answer, blob):
        raise CheckError(f"в ответе заявлено «бесплатно», чего нет в пункте {source}")
    missing = numbers - extract_numbers("\n".join(quotes))
    if missing:
        raise QuoteNumberError(f"в цитатах нет чисел {sorted(missing)}. Дай до двух полных цитат")
    return {"answer": answer.strip(), "source": source, "quote": quotes[0] if len(quotes) == 1 else quotes}
