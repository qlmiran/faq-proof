"""Поиск подходящих пунктов справочника по символьным n-граммам и TF-IDF."""
from collections import Counter
import json
import math
from pathlib import Path
import re

DEFAULT_FAQ = Path(__file__).resolve().parent / "data" / "faq.json"
KK_LETTERS = set("әіңғүұқөһ")
KK_MAP = str.maketrans("қәіңғүұөһ", "каингууох")
CAT_MAP = {"а": "a", "б": "b", "в": "b", "с": "c", "д": "d", "a": "a", "b": "b", "c": "c", "d": "d"}
KK_WORDS = {"канша", "калай", "барма", "болама", "керек", "кужат", "сагат", "апта"}


# Разговорные названия нужны только для поиска, в цитаты они не входят.
ALIAS_FILE = DEFAULT_FAQ.with_name("sinonimy.json")


def load_faq(path=DEFAULT_FAQ):
    items = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(items, list) or not items:
        raise ValueError("справочник пуст или не является списком")
    seen = set()
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("пункт справочника должен быть объектом")
        if any(not isinstance(item.get(k), str) or not item[k].strip() for k in ("id", "topic", "ru", "kk")):
            raise ValueError("в пункте должны быть непустые поля id, topic, ru, kk")
        if item["id"] in seen:
            raise ValueError(f"повторяющийся id пункта: {item['id']}")
        seen.add(item["id"])
    return items


def normalize(text):
    """Нижний регистр, ё→е и явная метка категорий cat<a>..cat<d>, чтобы буква не терялась в n-граммах."""
    low = (text or "").lower().replace("ё", "е")
    low = re.sub(r"\b(категори\w*\s+)([a-dабвсд])\b", lambda m: m[1] + "cat" + CAT_MAP[m[2]], low)
    low = re.sub(r"\b([a-dабвсд])(\s+санат\w*)\b", lambda m: "cat" + CAT_MAP[m[1]] + m[2], low)
    return " ".join(re.sub(r"[^\w]+", " ", low).replace("_", " ").split())


def flatten_kk(text):
    return text.translate(KK_MAP)


def ngrams(text, low=3, high=5):
    """Символьные n-граммы 3–5 по тексту и его варианту без казахской раскладки."""
    norm = normalize(text)
    if not norm:
        return Counter()
    orig, flat = f" {norm} ", f" {flatten_kk(norm)} "
    counts = Counter()
    for size in range(low, high + 1):
        for idx in range(len(orig) - size + 1):
            counts[orig[idx:idx + size]] += 1
            if flat[idx:idx + size] != orig[idx:idx + size]:
                counts[flat[idx:idx + size]] += 1
    return counts


def _tfidf_vector(counts, idf):
    # Неизвестные фрагменты не должны увеличивать длину вектора вопроса.
    weights = {g: (1.0 + math.log(c)) * idf[g] for g, c in counts.items() if g in idf}
    norm = math.sqrt(sum(v * v for v in weights.values()))
    return {g: v / norm for g, v in weights.items()} if norm else {}


def _cosine(vec_a, vec_b):
    return sum(val * vec_b.get(gram, 0.0) for gram, val in vec_a.items())


class SearchIndex:
    """Индекс TF-IDF отдельно по русским и казахским текстам, чтобы языки не размывали вес."""

    def __init__(self, items):
        self.items = list(items)
        aliases = json.loads(ALIAS_FILE.read_text(encoding="utf-8"))
        pairs = []
        for item in self.items:
            ru, kk = aliases.get(item["id"], ("", ""))
            pairs.append((ngrams(item["topic"] + " " + item["ru"] + " " + ru), ngrams(item["kk"] + " " + kk)))
        df = Counter(g for pair in pairs for doc in pair for g in doc)
        total = len(pairs) * 2
        self.idf = {g: math.log((1.0 + total) / (1.0 + freq)) + 1.0 for g, freq in df.items()}
        self.vectors = [
            (_tfidf_vector(ru_d, self.idf), _tfidf_vector(kk_d, self.idf))
            for ru_d, kk_d in pairs
        ]

    def search(self, question, top_k=3):
        q_vec = _tfidf_vector(ngrams(question), self.idf)
        scored = []
        for item, (ru_vec, kk_vec) in zip(self.items, self.vectors):
            ru_s, kk_s = _cosine(q_vec, ru_vec), _cosine(q_vec, kk_vec)
            scored.append({**item, "score": round(max(ru_s, kk_s), 4), "ru_score": round(ru_s, 4), "kk_score": round(kk_s, 4)})
        scored.sort(key=lambda row: row["score"], reverse=True)
        return scored[:top_k]

    def detect_lang(self, question, hits=None):
        low = (question or "").lower()
        if any(ch in KK_LETTERS for ch in low):
            return "kk"
        if hits and hits[0]["score"] > 0 and hits[0]["kk_score"] > hits[0]["ru_score"] + 0.02:
            return "kk"
        return "kk" if set(flatten_kk(normalize(low)).split()) & KK_WORDS else "ru"
