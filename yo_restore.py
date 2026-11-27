#!/usr/bin/env python3
"""Restore the Russian letter yo before synthesis (ye -> yo).

Why: XTTS v2 reads yo as a stressed [o], while ye in words written without yo
often comes out as [ye]. Listening tests showed that restoring it (sample C)
beat both the unchanged text (A) and U+0301 accent marks (B). Replies come from
deterministic templates and from free-form LLM text, and both use ye, so the
letter is restored BEFORE synthesis in server.py — one choke point shared by
cameras, ESP32 devices and Telegram.

The rules, and why they are this way:
1. ONLY a whitelist of words where yo is the one possible reading. Homographs
   are excluded by construction, so a false restoration cannot happen.
2. Adjectives are expanded from stems with an EXPLICIT list of endings, so
   words without yo that share a stem are not matched — their endings are not
   in the list.
3. "vse" -> "vso" only when singular/neuter agreement follows it; the plural
   form about people is left alone.
4. U+0301 combining acute marks are stripped: XTTS's BPE tokenizer ignores
   them (sample B did not differ from A) and a stray combining character can
   disturb tokenisation.

The dictionary is a starting set. Extend it ONLY from heard pronunciation
mistakes, and only with unambiguous words.
"""

import re

# --- Complete forms (nouns, verbs, pronouns) --------------------------------
_YO_MAP = {
    "еще": "ещё",
    "еж": "ёж", "ежик": "ёжик",
    "елка": "ёлка", "елки": "ёлки",
    "лед": "лёд", "мед": "мёд", "пес": "пёс",
    "пошел": "пошёл", "пришел": "пришёл", "нашел": "нашёл",
    "зашел": "зашёл", "ушел": "ушёл", "шел": "шёл",
    "привел": "привёл", "провел": "провёл",
    "привез": "привёз", "принес": "принёс",
    # future tense: one form each, no homographs
    "придет": "придёт", "найдет": "найдёт", "пройдет": "пройдёт",
    "уйдет": "уйдёт", "зайдет": "зайдёт",
    "объем": "объём", "отчет": "отчёт", "расчет": "расчёт",
    "счет": "счёт", "учет": "учёт",
    "четвертый": "четвёртый", "трех": "трёх", "четырех": "четырёх",
    "шепот": "шёпот",
    "ее": "её", "нее": "неё",
    "завершен": "завершён", "включен": "включён", "выключен": "выключён",
    "подключен": "подключён", "истек": "истёк",
    "звезды": "звёзды", "звезд": "звёзд",
}

# --- Adjectives: stem without yo -> stem with yo ---------------------------
# Every stem was checked for collisions: words starting with the same stem but
# WITHOUT yo end in -et/-ota/-ok/-ost, none of which appear in the endings
# list below.
_ADJ_STEMS = {
    "черн": "чёрн", "желт": "жёлт", "зелен": "зелён", "темн": "тёмн",
    "весел": "весёл", "дешев": "дешёв", "жестк": "жёстк", "надежн": "надёжн",
    "серьезн": "серьёзн", "легк": "лёгк", "тверд": "твёрд",
}
_ADJ_ENDINGS = ("ый", "ого", "ому", "ым", "ом", "ая", "ой", "ую",
                "ое", "ые", "ых", "ыми")
for _plain, _yo in _ADJ_STEMS.items():
    for _e in _ADJ_ENDINGS:
        _YO_MAP[_plain + _e] = _yo + _e

# --- "vse" -> "vso" when singular/neuter agreement follows -----------------
# The plural form about people is NOT in the list and is left alone.
_ALL_SINGULAR_RE = re.compile(
    r"\b([Вв])се\b(?=\s+(?:готово|включено|выключено|сделано|выполнено"
    r"|работает|в\s+порядке|[Оо]к(?:ей)?|хорошо|на\s+месте))")

_COMBINING_ACUTE = "\u0301"  # combining acute: XTTS ignores it
_WORD_RE = re.compile(r"[А-Яа-яЁё]+")


def restore_yo(text: str) -> tuple[str, list[tuple[str, str]]]:
    """Return (text with yo restored, list of replacements (before, after))."""
    if not text:
        return text, []
    if _COMBINING_ACUTE in text:
        text = text.replace(_COMBINING_ACUTE, "")
    changes: list[tuple[str, str]] = []

    def _map_word(m: re.Match) -> str:
        w = m.group(0)
        rep = _YO_MAP.get(w.lower())
        if rep is None:
            return w
        if w.isupper():
            rep = rep.upper()
        elif w[0].isupper():
            rep = rep[0].upper() + rep[1:]
        changes.append((w, rep))
        return rep

    out = _WORD_RE.sub(_map_word, text)

    def _all_fix(m: re.Match) -> str:
        rep = "Всё" if m.group(1) == "В" else "всё"
        changes.append((m.group(0), rep))
        return rep

    out = _ALL_SINGULAR_RE.sub(_all_fix, out)
    return out, changes


if __name__ == "__main__":
    CASES = [
        ("Скажи еще раз — все готово?", "Скажи ещё раз — всё готово?"),
        ("Черного зеркала, серия 3", "Чёрного зеркала, серия 3"),
        ("Все готовы к обеду", "Все готовы к обеду"),      # people: untouched
        ("Темный режим включен", "Тёмный режим включён"),
        ("Река ведет в лес", "Река ведет в лес"),          # homograph: absent from the map
        ("Дверной замо́к", "Дверной замок"),                # U+0301 stripped
        ("Включила её на кухне", "Включила её на кухне"),  # yo already present
        ("через три минуты", "через три минуты"),          # nominative: no yo
        ("до трех минут", "до трёх минут"),
        ("ЕЩЕ РАЗ", "ЕЩЁ РАЗ"),                            # upper case
        ("Hello world, все ок", "Hello world, всё ок"),
    ]
    ok = True
    for src, want in CASES:
        got, _ = restore_yo(src)
        mark = "OK  " if got == want else "FAIL"
        if got != want:
            ok = False
        print(f"{mark} {src!r} -> {got!r}")
    raise SystemExit(0 if ok else 1)
