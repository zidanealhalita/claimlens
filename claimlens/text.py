"""Text helpers shared by the models and the UI (tokenisation + language guess)."""
from __future__ import annotations

import re

# One token pattern is used by every TF-IDF vectoriser so that explanations can be
# mapped back onto character offsets of the original narrative.
TOKEN_PATTERN = r"(?u)\b\w+\b"
_TOKEN_RE = re.compile(TOKEN_PATTERN)

_ID_WORDS = {
    "saya", "aku", "yang", "dan", "di", "ke", "dari", "untuk", "dengan", "sudah",
    "tidak", "belum", "adalah", "ini", "itu", "karena", "akan", "telah", "pada",
    "oleh", "atau", "kami", "kemarin", "semalam", "tadi", "malam", "mobil", "motor",
    "rumah", "dicuri", "hilang", "rusak", "polis", "ditabrak", "dibatalkan", "ayah",
    "ibu", "minta", "mohon", "tolong", "bagasi", "banjir", "kebakaran", "sakit",
    "dirawat", "punya", "lagi", "juga", "ada", "beli", "minggu", "lalu",
}
_EN_WORDS = {
    "i", "my", "the", "and", "was", "were", "is", "are", "to", "of", "in", "for",
    "with", "have", "has", "had", "not", "a", "an", "at", "on", "that", "this",
    "it", "be", "been", "from", "by", "me", "we", "our", "last", "night", "please",
    "stolen", "damaged", "policy", "flight", "hospital", "car", "house", "need",
    "needed", "no", "only", "week", "yesterday", "attached", "report",
}


def tokenize(text: str) -> list[tuple[str, int, int]]:
    """Lower-cased word tokens with their (start, end) offsets in ``text``."""
    return [(m.group(0).lower(), m.start(), m.end()) for m in _TOKEN_RE.finditer(text)]


def detect_language(text: str) -> str:
    """Very small stop-word heuristic -> ``"id"``, ``"en"`` or ``"unknown"``."""
    words = [t for t, _, _ in tokenize(text)]
    if len(words) < 3:
        return "unknown"
    id_hits = sum(w in _ID_WORDS for w in words)
    en_hits = sum(w in _EN_WORDS for w in words)
    if id_hits == en_hits:
        return "unknown"
    return "id" if id_hits > en_hits else "en"
