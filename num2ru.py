#!/usr/bin/env python3
"""Spell out Russian numerals with case and gender agreement (num2ru).

Why: some TTS engines are silent on bare digits ("1" is not spoken at all).
Conversion happens BEFORE synthesis in server.py — one choke point shared by
cameras, ESP32 devices and Telegram, as with yo restoration.

Approach: num2words + pymorphy3 (the standard local pipeline for Russian).
1. Convert the number to its dictionary form (nominative) with num2words.
2. Detect the case, gender and number of the noun that follows with pymorphy3.
3. Inflect the numeral to the same case, respecting gender (masculine,
   feminine and neuter forms of "one" and "two"; genitive after a preposition).
4. Leave special cases alone (dates, IPs, times, versions, phone numbers).
5. Replace the degree, percent and metres-per-second symbols with words — TTS
   engines silently drop them — and agree the noun with the last numeral word.

The same copy of this module is shipped in the silero_tts/ and coqui/ services.
"""

import logging
import re

log = logging.getLogger("num2ru")

try:
    from num2words import num2words as _n2w
    from pymorphy3 import MorphAnalyzer as _MA
    _morph = _MA()
    _HAVE_MORPH = True
except Exception as _e:  # pragma: no cover — fallback when libraries are missing
    _HAVE_MORPH = False
    log.warning("num2words/pymorphy3 недоступны (%s), используется простой режим без склонения", _e)

# Dates/versions/IPs: three or more dot-separated groups are left untouched.
_MASK_RE = re.compile(r"\d+(?:\.\d+){2,}")
_MASK = "\x00{}\x00"
_UNMASK_RE = re.compile("\x00(\\d+)\x00")

# A "21:45" clock time is two integers separated by a colon.
_TIME_COLON_RE = re.compile(r"(?<=\d):(?=\d)")

# The number itself: optional minus, integer part, optional ,/. decimal tail.
# Boundaries are NOT-a-digit and NOT-\x00 (a mask placeholder contains digits).
_NUM_RE = re.compile(r"(?<![\d\x00])(-)?\d+(?:[.,]\d+)?(?![\d\x00])")

# Russian words (to find the noun following a number).
_WORD_RE = re.compile(r"[А-Яа-яЁё]+")

# pymorphy3 case tags.
_CASES = {"nomn", "gent", "datv", "accs", "ablt", "loct"}

# Tags that identify the word after a number as a noun or adjective
# (both are inflected together with the numeral).
_NOUN_LIKE_POS = {"NOUN", "ADJF", "ADJS", "COMP", "PRTF", "PRTS"}

# Prepositions after which the numeral takes the genitive case.
_GENT_PREPS = {
    "без", "близ", "в ходе", "вне", "для", "до", "из", "из-за", "из-под",
    "кроме", "мимо", "от", "после", "у", "через", "около", "вокруг",
    "вместо", "напротив", "в продолжение", "в течение", "благодаря",
}

# A preposition may be separated from the number by a space: look at the word
# immediately before it. A minus is allowed too — "do -1" is the same genitive
# case as "do 1".
_PREP_RE = re.compile(r"\b([А-Яа-яЁё]+)\s+-?\d")

# Symbols TTS engines SILENTLY DROP. Measured on silero v5_6_ru: "sorok%."
# sounds exactly like "sorok." (2.01 s both), while "sorok procentov." is
# 2.69 s; "nol°" equals "nol" (1.09 s both). All three come from the router's
# deterministic weather builder: degrees (temperature), percent (precipitation
# probability), metres per second (wind).
# Forms are given in [1, 2-4, 5+] order for the NOMINATIVE case; after the
# genitive preposition "do" the noun itself becomes genitive ("do dvukh
# gradusov").
# The noun is inserted BEFORE number conversion — otherwise num2ru sees the
# NEXT word after the numeral ("nochyu", "nebolshoy") and inflects the numeral
# against it, producing "do minus odnoy gradusov", "dvenadtsati gradusov".
_SYMBOL_FORMS = {
    "°": ("градус", "градуса", "градусов"),
    "%": ("процент", "процента", "процентов"),
    "м/с": ("метр в секунду", "метра в секунду", "метров в секунду"),
}
_SYMBOL_RE = re.compile(r"м/с|[%°]", re.IGNORECASE)
_NUM_BEFORE_SYM_RE = re.compile(r"(?<![\d.,])(-)?(\d+(?:[.,]\d+)?)\s*$")

# Dates and times need ordinal numerals plus the words for "hour" and
# "minute". Plain number conversion produces a string like "dvadtsat dva
# noyabrya dve tysyachi dvadtsat shest goda, dvadtsat dvadtsat tri" — exactly
# the text a fallback LLM emits when the router escalates. The patterns are
# narrow: a date is a day number plus a month name; a time is HH:MM in 0-23:59.
_MONTH_WORD = (r"(?:январ|феврал|март|апрел|ма[йя]|июн|июл|август|"
               r"сентябр|октябр|ноябр|декабр)[а-яё]*")
_DATE_RE = re.compile(
    rf"(?<!\d)(\d{{1,2}})\s+({_MONTH_WORD})(?:,?\s+(\d{{4}})(?:\s+года)?)?",
    re.IGNORECASE,
)
_TIME_RE = re.compile(r"(?<![\d:])(\d{1,2}):(\d{2})(?![\d:])")


def _ordinal_word(n: int, case: str, gender: str | None = None) -> str:
    """An ordinal numeral in words (e.g. 'twenty second', '... sixth')."""
    parts = _n2w(n, lang="ru", to="ordinal").split()
    if _HAVE_MORPH:
        tags = {case}
        if gender:
            tags.add(gender)
        inf = _morph.parse(parts[-1])[0].inflect(tags)
        if inf:
            parts[-1] = inf.word
    return " ".join(parts)


def _hour_noun(n: int) -> str:
    last2 = n % 100
    if last2 % 10 == 1 and last2 != 11:
        return "час"
    if 2 <= last2 % 10 <= 4 and not 12 <= last2 <= 14:
        return "часа"
    return "часов"


def _minute_noun(n: int) -> str:
    last2 = n % 100
    if last2 % 10 == 1 and last2 != 11:
        return "минута"
    if 2 <= last2 % 10 <= 4 and not 12 <= last2 <= 14:
        return "минуты"
    return "минут"


def _dates_times_to_words(text: str) -> tuple[str, list[tuple[str, str]]]:
    """Turn '22 November 2026, 20:23' into spelled-out ordinals and time words."""
    changes: list[tuple[str, str]] = []

    def _date(m: re.Match) -> str:
        day, month, year = int(m.group(1)), m.group(2), m.group(3)
        if not 1 <= day <= 31:
            return m.group(0)
        out = _ordinal_word(day, "nomn", "neut") + " " + month
        if year:
            y = int(year)
            if not 1000 <= y <= 9999:
                return m.group(0)
            out += " " + _ordinal_word(y, "gent", "masc") + " года"
        changes.append((m.group(0), out))
        return out

    text = _DATE_RE.sub(_date, text)

    def _time(m: re.Match) -> str:
        h, mi = int(m.group(1)), int(m.group(2))
        if h > 23 or mi > 59:
            return m.group(0)
        out = " ".join(_numeral_to_words(h) + [_hour_noun(h)])
        if mi:
            out += " " + " ".join(_numeral_to_words(mi, gender="femn") + [_minute_noun(mi)])
        changes.append((m.group(0), out))
        return out

    return _TIME_RE.sub(_time, text), changes


def _noun_form(value: float, forms: tuple[str, str, str], gent: bool) -> str:
    """Noun form for a number: singular / paucal / plural (1 / 2-4 / 5+).

    After the genitive preposition "do" everything becomes genitive: one
    degree, two degrees, zero degrees in that case.
    """
    last2 = int(abs(value)) % 100
    if 11 <= last2 <= 14:
        return forms[2]
    last = last2 % 10
    if gent:
        return forms[1] if last == 1 else forms[2]
    if last == 1:
        return forms[0]
    if 2 <= last <= 4:
        return forms[1]
    return forms[2]


def _symbols_to_nouns(text: str) -> tuple[str, list[tuple[str, str]]]:
    """Replace degree / percent / metres-per-second symbols with words BEFORE
    number conversion (see the comment above)."""
    changes: list[tuple[str, str]] = []
    parts: list[str] = []
    pos = 0
    for m in _SYMBOL_RE.finditer(text):
        parts.append(text[pos:m.start()])
        before = text[:m.start()]
        forms = _SYMBOL_FORMS[m.group(0).lower()]
        num = _NUM_BEFORE_SYM_RE.search(before)
        prep = _PREP_RE.search(before)
        gent = bool(prep and prep.group(1).lower() in _GENT_PREPS)
        if num:
            word = _noun_form(float(num.group(2).replace(",", ".")), forms, gent)
        else:
            word = forms[2]  # symbol without a number — read as the plural form
        changes.append((m.group(0), word))
        # "40%" needs a space before the word; "3 m/s" already has one.
        parts.append(("" if m.start() and text[m.start() - 1].isspace() else " ") + word)
        pos = m.end()
    if parts:
        parts.append(text[pos:])
        text = "".join(parts)
    return text, changes


def _context_of(text: str, end: int, force_case=None):
    """Return (case, gender, number) for the first Russian word after offset
    `end`, or None when no noun-like word is found.

    force_case (e.g. gent dictated by a preposition before the number) is used
    instead of the automatically detected case.
    """
    if not _HAVE_MORPH:
        return None
    if force_case:
        # A preceding preposition dictates the case: only gender/number are
        # taken from the word itself.
        m = _WORD_RE.search(text, end)
        if not m:
            return None
        word = m.group(0)
        try:
            parses = _morph.parse(word)
            if not parses:
                return None
            # take the first parse with a suitable part of speech
            for p in parses:
                tag = p.tag
                if tag.POS in _NOUN_LIKE_POS:
                    return (force_case, tag.gender, tag.number)
            return None
        except Exception:
            return None
    m = _WORD_RE.search(text, end)
    if not m:
        return None
    word = m.group(0)
    try:
        parses = _morph.parse(word)
        if not parses:
            return None
        # First look for a nominative plural parse ("okna", "gradusa") —
        # pymorphy3 often returns genitive singular first.
        for p in parses:
            tag = p.tag
            if tag.POS in _NOUN_LIKE_POS and tag.case == "nomn" and tag.number == "plur":
                return ("nomn", tag.gender, "plur")
        # Otherwise take the first suitable parse.
        p = parses[0]
        tag = p.tag
        if tag.POS not in _NOUN_LIKE_POS:
            return None
        case = tag.case
        gender = tag.gender
        number = tag.number
        if case not in _CASES:
            return None
        return (case, gender, number)
    except Exception:
        return None


def _inflect_word(word: str, case: str) -> str:
    """Inflect a numeral word into the requested case."""
    if not _HAVE_MORPH:
        return word
    try:
        parses = _morph.parse(word)
        if not parses:
            return word
        p = parses[0]
        inf = p.inflect({case})
        return inf.word if inf else word
    except Exception:
        return word


def _numeral_to_words(n: int, gender=None) -> list[str]:
    """A non-negative integer -> a list of words in dictionary (nominative) form.

    gender matters only for "one" (masculine/feminine/neuter) and "two"
    (feminine vs other genders).
    """
    if n == 0:
        return ["ноль"]
    if n == 1 and gender:
        return [{"masc": "один", "femn": "одна", "neut": "одно"}.get(gender, "один")]
    if n == 2 and gender == "femn":
        return ["две"]
    return _n2w(n, lang="ru").split()


def _apply_case(words: list[str], case: str) -> list[str]:
    """Apply a case to every word of a multi-word numeral."""
    if not _HAVE_MORPH or case == "nomn":
        return words
    return [_inflect_word(w, case) for w in words]


def _convert_int(n: int, case=None, gender=None, number=None, has_gent_prep=False) -> str:
    """An integer inflected according to the noun that follows it."""
    sign = "минус " if n < 0 else ""
    n = abs(n)
    # Zero is inflected too: genitive after "do", nominative otherwise.
    if n == 0:
        return sign + ("нуля" if case == "gent" else "ноль")
    words = _numeral_to_words(n, gender=gender)
    # After 2-4 the noun takes the GENITIVE SINGULAR ("dva gradusa"), but the
    # numeral stays nominative unless a genitive preposition is present
    # ("do dvukh gradusov" is fully inflected).
    last2 = n % 100
    few = last2 % 10 in (2, 3, 4) and not 12 <= last2 <= 14
    if case == "gent" and not has_gent_prep and (number == "plur" or few):
        case = None
    words = _apply_case(words, case)
    return sign + " ".join(words)


def _frac_to_words(fp: str) -> str:
    """A decimal fraction in words (numerator in nominative: 'four tenths')."""
    if fp.strip("0") == "":
        return ""  # a zero fractional tail ("1,0") is not spoken
    if len(fp) > 3:
        return " ".join(_numeral_to_words(int(c))[0] for c in fp)
    num = int(fp)
    # The numerator of a fraction is feminine ("one tenth", "two hundredths").
    words = _numeral_to_words(num, gender="femn")
    if len(fp) == 1:
        denom = "десятых"
        if num == 1:
            denom = "десятая"
    elif len(fp) == 2:
        denom = "сотых"
        if num == 1:
            denom = "сотая"
    else:
        denom = "тысячных"
        if num == 1:
            denom = "тысячная"
    return " ".join(words) + " " + denom


def numbers_to_words(text: str) -> tuple[str, list[tuple[str, str]]]:
    """Return (text with spelled-out, inflected numerals, list of changes)."""
    if not text:
        return text, []
    # Dates and times are handled BEFORE generic number conversion: otherwise
    # "20:23" becomes "dvadtsat dvadtsat tri" and a full date becomes a
    # sequence of cardinal numbers without ordinals or hour/minute nouns.
    text, changes = _dates_times_to_words(text)
    # The noun must be in place BEFORE number conversion: num2ru inflects the
    # numeral against the following word, not against a bare symbol.
    text, symbol_changes = _symbols_to_nouns(text)
    changes += symbol_changes

    masks: list[str] = []

    def _mask(m: re.Match) -> str:
        masks.append(m.group(0))
        return _MASK.format(len(masks) - 1)

    protected = _MASK_RE.sub(_mask, text)
    protected = _TIME_COLON_RE.sub(" ", protected)

    def _convert(m: re.Match) -> str:
        raw = m.group(0)
        start, end = m.span()
        neg = raw.startswith("-")
        body = raw[1:] if neg else raw
        has_frac = "," in body or "." in body

        # Is there a genitive preposition immediately before the number?
        has_gent_prep = False
        pre = text[max(0, start - 30):end]  # including the number itself
        pm = _PREP_RE.search(pre)
        if pm and pm.group(1).lower() in _GENT_PREPS:
            has_gent_prep = True

        # Context: the word after the number.
        if has_gent_prep:
            ctx = _context_of(protected, end, force_case="gent")
        else:
            ctx = _context_of(protected, end)
        case = gender = number = None
        if ctx:
            case, gender, number = ctx

        if has_frac:
            # A fraction's integer part stays nominative ("23,4 gradusa"), not
            # genitive.
            ip, _, fp = body.replace(",", ".").partition(".")
            out = _convert_int(int(ip), case=None, gender=gender, number=number,
                               has_gent_prep=has_gent_prep)
            frac = _frac_to_words(fp)
            if frac:
                out += " и " + frac
        else:
            out = _convert_int(int(body), case=case, gender=gender, number=number,
                               has_gent_prep=has_gent_prep)
        if neg:
            out = "минус " + out
        changes.append((raw, out))
        return out

    out = _NUM_RE.sub(_convert, protected)
    out = _UNMASK_RE.sub(lambda m: masks[int(m.group(1))], out)
    return out, changes


if __name__ == "__main__":
    CASES = [
        # digit-reading test cases — the original user complaint
        ("Включаю 1 светильник", "Включаю один светильник"),
        ("1", "один"),
        ("Канал 2 выключен", "Канал два выключен"),
        # case and gender agreement
        ("1 окно", "одно окно"),
        ("1 лампа", "одна лампа"),
        ("2 окна", "два окна"),
        ("5 окон", "пять окон"),
        ("у 5 окон", "у пяти окон"),
        ("к 3 окнам", "к трём окнам"),
        ("с 2 окнами", "с двумя окнами"),
        ("около 1 окна", "около одного окна"),
        ("около 2 окон", "около двух окон"),
        # integers, magnitudes and scale-word agreement
        ("0", "ноль"),
        ("11", "одиннадцать"),
        ("100", "сто"),
        ("2000", "две тысячи"),
        ("2005", "две тысячи пять"),
        ("21000", "двадцать одна тысяча"),
        ("112000", "сто двенадцать тысяч"),
        ("1000000", "один миллион"),
        ("2000000", "два миллиона"),
        # decimals (the fraction numerator is NOT inflected)
        ("23,4", "двадцать три и четыре десятых"),
        ("23.4 градуса", "двадцать три и четыре десятых градуса"),
        ("0,05", "ноль и пять сотых"),
        ("1,0", "один"),
        ("1,505", "один и пятьсот пять тысячных"),
        ("1,1234", "один и один два три четыре"),
        # negative numbers
        ("-5", "минус пять"),
        # clock times — hours and minutes need their nouns; the old form
        # "dvadtsat dvadtsat tri" was unreadable.
        ("в 21:45", "в двадцать один час сорок пять минут"),
        ("20:23", "двадцать часов двадцать три минуты"),
        ("10:30", "десять часов тридцать минут"),
        ("в 10:00", "в десять часов"),
        ("0:05", "ноль часов пять минут"),
        # dates: a neuter ordinal day + an ordinal year in the genitive case.
        ("Сейчас воскресенье, 22 ноября 2026 года, 20:23.",
         "Сейчас воскресенье, двадцать второе ноября две тысячи двадцать шестого года, "
         "двадцать часов двадцать три минуты."),
        ("22 ноября", "двадцать второе ноября"),
        ("1 января 2026 года", "первое января две тысячи двадцать шестого года"),
        # dates, versions and IPs are left untouched
        ("11.11.2026", "11.11.2026"),
        ("192.0.2.10", "192.0.2.10"),
        # Symbols TTS silently drops (measured on silero): "sorok%." sounds
        # like "sorok." (2.01 s both), "sorok procentov." is 2.69 s, and
        # "nol°" equals "nol" (1.09 s both).
        ("Вероятность осадков 40%.", "Вероятность осадков сорок процентов."),
        ("Завтра ожидается небольшой снег: днём до 0°, ночью до -1°. Вероятность осадков 40%.",
         "Завтра ожидается небольшой снег: днём до нуля градусов, ночью до минус одного градуса. "
         "Вероятность осадков сорок процентов."),
        ("Сейчас на улице 12°, небольшой дождь, ветер 3 м/с.",
         "Сейчас на улице двенадцать градусов, небольшой дождь, ветер три метра в секунду."),
        # noun form agrees with the LAST word of the numeral.
        ("1%", "один процент"),
        ("2%", "два процента"),
        ("5%", "пять процентов"),
        ("21°", "двадцать один градус"),
        ("22°", "двадцать два градуса"),
        # The genitive preposition "do" governs both numeral and noun.
        ("до 0°", "до нуля градусов"),
        ("до -1°", "до минус одного градуса"),
        ("до 2°", "до двух градусов"),
        ("до 21°", "до двадцати одного градуса"),
        ("до 40%", "до сорока процентов"),
        # no digits
        ("без цифр", "без цифр"),
        ("", ""),
    ]
    ok = True
    for src, want in CASES:
        got, _ = numbers_to_words(src)
        mark = "OK  " if got == want else "FAIL"
        if got != want:
            ok = False
        print(f"{mark} {src!r} -> {got!r}")
    raise SystemExit(0 if ok else 1)
