"""Which day does a header mean?"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field, replace
from datetime import date, timedelta

DAY_KEYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]

# Per language, Monday first: every way the day is written (lower case, without accents).
_WORDS: dict[str, list[str]] = {
    "en": ["monday mon mo", "tuesday tue tues tu", "wednesday wed weds we", "thursday thu thur thurs th",
           "friday fri fr", "saturday sat sa", "sunday sun su"],
    "de": ["montag mo mon", "dienstag di die", "mittwoch mi mit", "donnerstag do don", "freitag fr fre",
           "samstag sonnabend sa sam", "sonntag so son"],
    "fr": ["lundi lun lu", "mardi mar ma", "mercredi mer me", "jeudi jeu je", "vendredi ven ve",
           "samedi sam sa", "dimanche dim di"],
    "es": ["lunes lun lu", "martes mar ma", "miercoles mie mier mi x", "jueves jue ju", "viernes vie vi",
           "sabado sab sa", "domingo dom do"],
    "it": ["lunedi lun lu", "martedi mar ma", "mercoledi mer me", "giovedi gio gi", "venerdi ven ve",
           "sabato sab sa", "domenica dom do"],
    "pt": ["segunda segunda-feira seg", "terca terca-feira ter", "quarta quarta-feira qua",
           "quinta quinta-feira qui", "sexta sexta-feira sex", "sabado sab", "domingo dom"],
    "nl": ["maandag ma maa", "dinsdag di din", "woensdag wo woe", "donderdag do don", "vrijdag vr vri",
           "zaterdag za zat", "zondag zo zon"],
    "tr": ["pazartesi pzt pts", "sali sal", "carsamba car crs", "persembe per prs", "cuma cum",
           "cumartesi cmt cts", "pazar paz pzr"],
    "pl": ["poniedzialek pon pn", "wtorek wt wto", "sroda sr sro", "czwartek czw cz", "piatek pt pia",
           "sobota sob sb", "niedziela ndz nd niedz nie"],
}
_LETTERS = {"en": "mtwtfss", "de": "mdmdfss", "fr": "lmmjvsd", "es": "lmxjvsd", "it": "lmmgvsd",
            "pt": "stqqssd", "nl": "mdwdvzz", "tr": "pscpccp", "pl": "pwscpsn"}
_BY_WORD: dict[str, dict[str, int]] = {
    lang: {word: i for i, words in enumerate(days) for word in words.split()} for lang, days in _WORDS.items()
}
_MONTHS: dict[str, int] = {}
for _names in (
    "january february march april may june july august september october november december",
    "jan feb mar apr may jun jul aug sep oct nov dec", "januar februar marz april mai juni juli august september oktober november dezember",
    "jan feb mrz apr mai jun jul aug sept okt nov dez", "janner feber maerz april mai juni juli august september oktober november dezember",
    "janvier fevrier mars avril mai juin juillet aout septembre octobre novembre decembre",
    "janv fevr mars avr mai juin juil aout sept oct nov dec",
    "enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre",
    "ene feb mar abr may jun jul ago sep oct nov dic",
    "gennaio febbraio marzo aprile maggio giugno luglio agosto settembre ottobre novembre dicembre",
    "gen feb mar apr mag giu lug ago set ott nov dic",
    "janeiro fevereiro marco abril maio junho julho agosto setembro outubro novembro dezembro",
    "januari februari maart april mei juni juli augustus september oktober november december",
    "ocak subat mart nisan mayis haziran temmuz agustos eylul ekim kasim aralik",
    "styczen luty marzec kwiecien maj czerwiec lipiec sierpien wrzesien pazdziernik listopad grudzien",
    "stycznia lutego marca kwietnia maja czerwca lipca sierpnia wrzesnia pazdziernika listopada grudnia",
):
    for _i, _name in enumerate(_names.split(), start=1):
        _MONTHS.setdefault(_name, _i)


def current_day() -> date:
    """Today, asked for in this one place by everything that reads a file."""
    return date.today()


def plain(text: object) -> str:
    """Lower case without accents: 'Çarşamba' -> 'carsamba', 'Środa' -> 'sroda'."""
    lowered = str(text if text is not None else "").replace("⏎", " ").strip().lower()
    folded = unicodedata.normalize("NFKD", lowered.replace("ı", "i").replace("ł", "l").replace("ß", "ss"))
    return "".join(c for c in folded if not unicodedata.combining(c))


@dataclass(frozen=True)
class Day:
    """What one label means. `weekday` 0 = Monday; `date` when the calendar day is known."""

    weekday: int | None
    date: date | None = None
    # "11/02" where nothing in the line says whether the day or the month stands first
    either_way: bool = field(default=False, compare=False)

    @property
    def key(self) -> str:
        return DAY_KEYS[self.weekday] if self.weekday is not None else ""


@dataclass
class _Parts:
    words: str = ""  # what is left for a weekday
    day: int | None = None
    month: int | None = None
    year: int | None = None
    swapped: bool = False  # d/m written as m/d would also be possible
    slashed: bool = False  # written with / or -, as month/day is; never with dots


_ISO_RE = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})(?!\d)")
_TIME_AFTER_RE = re.compile(r"[t\s,]+\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?\s?(?:[ap]\.?m\.?|z|[+-]\d{2}:?\d{2})?\s*$")  # beside a full date
_DM_RE = re.compile(r"\b(\d{1,2})\s?[./-]\s?(\d{1,2})(?:\s?[./-]\s?(\d{4}|\d{2})\b|\.|\b)(?!:)")
_DAY_RE = re.compile(r"\b(\d{1,2})(?:\.|st|nd|rd|th|er|º|°)?(?![\d:])")
_YEAR_RE = re.compile(r"\b(20\d{2})\b")


def _parts(text: str, mar_is_march: bool = True) -> _Parts | None:
    """The pieces of one label, or None when it holds more than a day. "mar" is March, or Tuesday in
    French, Spanish and Italian: Tuesday beside another month ("mar 15 de junio")."""
    label = plain(text)
    if not label or len(label) > 40:
        return None
    out = _Parts()
    rest = label
    if iso := _ISO_RE.search(rest):
        out.year, out.month, out.day = (int(g) for g in iso.groups())
        rest = _TIME_AFTER_RE.sub(" ", rest).replace(iso.group(0), " ")
    elif dm := _DM_RE.search(rest):
        first, second, year = int(dm.group(1)), int(dm.group(2)), dm.group(3)
        if first > 12 >= second or first <= 12:
            out.day, out.month = first, second
        if second > 12 >= first:  # 11/25: month first
            out.day, out.month = second, first
        out.swapped = first <= 12 and second <= 12
        out.slashed = "." not in dm.group(0)
        if year:
            out.year = int(year) + (2000 if len(year) == 2 else 0)
            rest = _TIME_AFTER_RE.sub(" ", rest)
        rest = rest.replace(dm.group(0), " ")
    else:
        if year := _YEAR_RE.search(rest):
            out.year = int(year.group(1))
            rest = rest.replace(year.group(0), " ")
        months = [word for word in re.findall(r"[a-z]{3,}", rest) if word in _MONTHS]
        sure = [word for word in months if word not in _ALL_WORDS]
        if sure or months and mar_is_march and re.search(r"\d", rest):
            word = (sure or months)[0]
            out.month = _MONTHS[word]
            rest = re.sub(rf"\b{word}\b", " ", rest, count=1)
        if day := _DAY_RE.search(rest):
            out.day = int(day.group(1))
            rest = rest.replace(day.group(0), " ", 1)
    if re.search(r"\d", rest):
        return None
    if (out.day is not None and not 1 <= out.day <= 31) or (out.month is not None and not 1 <= out.month <= 12):
        return None
    out.words = " ".join(re.findall(r"[a-z]+(?:-feira)?", rest))
    return out


_ALL_WORDS = {word for words in _BY_WORD.values() for word in words}


def _weekday_word(words: str, language: str) -> int | None:
    table = _BY_WORD[language]
    if words in table:
        return table[words]
    first = words.split(" ", 1)[0] if words else ""
    return table.get(first) if len(first) > 1 else None


def _letter_run(letters: dict[int, str]) -> dict[int, int]:
    """Single letters ('L M X J V S D') -> weekdays, when the whole run fits one language and
    one starting day. Weeks of five or six columns are tried too."""
    order = sorted(letters)
    if len(order) < 5:
        return {}
    found: list[dict[int, int]] = []
    for pattern in dict.fromkeys(_LETTERS.values()):
        for width in (7, 6, 5):
            for start in range(width):
                days = [(start + i) % width for i in range(len(order))]
                if all(pattern[d] == letters[p] or (pattern[d] == "x" and letters[p] == "m") for d, p in zip(days, order)):
                    found.append(dict(zip(order, days)))
            if found:
                return found[0] if all(f == found[0] for f in found) else {}
    return {}


_AND_RE = re.compile(r"\s*(?:[,;/+&|⏎]|\s(?:und|and|et|y|e|i|en|ve)\s)\s*")
_THROUGH_RE = re.compile(r"\s*(?:[-–—]|\s(?:bis|to|through|thru|a|à|al|do|tot)\s)\s*")


def several_days(labels: dict[int, str]) -> dict[int, list[int]]:
    """Labels that name more than one weekday: 'Monday, Tuesday, Friday', 'Mo-Fr', 'Sa + So' ->
    the weekdays. One language has to explain every piece of all of them."""
    pieces = {p: [_THROUGH_RE.split(part) for part in _AND_RE.split(text) if part.strip()]
              for p, label in labels.items() if (text := plain(label).replace("-feira", "")) and len(text) <= 120 and not re.search(r"\d", text)}
    pieces = {p: parts for p, parts in pieces.items() if len(parts) > 1 or parts and len(parts[0]) == 2}
    best: dict[int, list[int]] = {}
    for table in _BY_WORD.values():
        found: dict[int, list[int]] = {}
        for p, parts in pieces.items():
            days: set[int] = set()
            for ends in parts:
                known = [table.get(word.strip(" .")) for word in ends]
                if None in known or len(known) > 2:
                    break
                days |= {(known[0] + i) % 7 for i in range((known[-1] - known[0]) % 7 + 1)}
            else:
                if len(days) > 1:
                    found[p] = sorted(days)
        if len(found) > len(best):
            best = found
    return best


def _read_weekdays(words: dict[int, str]) -> dict[int, int]:
    """Weekday per position from the words alone: the language that explains the most, and
    explains it in calendar order, wins."""
    filled = {p: w for p, w in words.items() if w}
    if not filled:
        return {}
    letters = {p: w for p, w in filled.items() if len(w) == 1}
    if len(letters) >= 5 and len(letters) >= 0.8 * len(filled):
        run = _letter_run(letters)
        if run:
            return run
    best: dict[int, int] = {}
    best_score = (0.0, 0)
    for language in _WORDS:
        got = {p: d for p, w in filled.items() if (d := _weekday_word(w, language)) is not None}
        order = sorted(got)
        steps = sum(1 for a, b in zip(order, order[1:]) if (got[b] - got[a]) % 7 in (0, 1) or got[b] == 0)
        long_words = sum(1 for p in got if len(filled[p]) > 2)
        score = (len(got) + steps / (len(order) + 1), long_words)
        if got and score > best_score:
            best, best_score = got, score
    for p, w in filled.items():  # a stray label in another language
        if p not in best:
            hits = {d for language in _WORDS if (d := _weekday_word(w, language)) is not None}
            if len(hits) == 1 and len(w) > 2:
                best[p] = hits.pop()
    return best


def _real_date(year: int | None, month: int | None, day: int | None) -> date | None:
    try:
        return date(year, month, day) if year and month and day else None
    except ValueError:
        return None


def read_line(
    labels: dict[int, str],
    *,
    beside: list[dict[int, str]] | None = None,
    month: tuple[int, int] | None = None,
    today: date | None = None,
) -> dict[int, Day]:
    """Every position of a label line whose day is known."""
    more_than_one = several_days(labels)
    parts = {p: got for p, text in labels.items() if p not in more_than_one and (got := _parts(text)) is not None}
    if any(got.words and got.day and not got.month for got in parts.values()):  # "mar. 7 | mer. 8": a Tuesday
        parts = {p: _parts(labels[p], mar_is_march=False) or got if got.month and not got.words else got for p, got in parts.items()}
    weekday_words = {p: got.words for p, got in parts.items()}
    weekdays = _read_weekdays(weekday_words)
    either_way = False
    if any(got.swapped for got in parts.values()):
        proof = [_month_first(labels[p]) for p, got in parts.items() if got.month and not got.swapped and got.day and got.day > 12]
        month_first = any(proof)  # one label of the line proves the order
        if not proof:
            month_first, either_way = _month_before_day(parts, weekdays, month, today or current_day())
        if month_first:
            parts = {p: _turned(got) for p, got in parts.items()}
    # A word that is no weekday makes the label something else ("Summe 3", "Bar 2"), and a
    # neighbouring line must not turn it into a day after all.
    for p in [p for p, words in weekday_words.items() if words and p not in weekdays]:
        del parts[p]
    other_things = {p for p, text in labels.items() if str(text).strip() and p not in parts}
    for other in beside or []:
        extra = {p: got for p, text in other.items() if p not in other_things and (got := _parts(text)) is not None}
        extra_days = _read_weekdays({p: got.words for p, got in extra.items() if got.day is None})
        if len(extra_days) >= 2:
            for p, d in extra_days.items():
                weekdays.setdefault(p, d)
                parts.setdefault(p, _Parts())
        numbers = {p: got for p, got in extra.items() if got.day is not None and not got.words}
        if len(numbers) >= 2 and len(numbers) >= 0.6 * len(parts) and not any(got.day for got in parts.values()):
            for p, got in numbers.items():
                if p in parts:
                    parts[p].day, parts[p].month, parts[p].year = got.day, got.month, got.year
    order = sorted(parts)
    dates = _line_dates(order, parts, weekdays, month, today or current_day())
    out: dict[int, Day] = {}
    for p in order:
        real = dates.get(p)
        weekday = weekdays.get(p)
        if real is not None and weekday is not None and real.weekday() != weekday:
            real = None  # the written weekday wins over a date that was worked out
        if real is not None and weekday is None:
            weekday = real.weekday()
        if weekday is not None or real is not None:
            out[p] = Day(weekday, real, either_way and parts[p].swapped)
    # Day numbers whose neighbours have a weekday: count on from them.
    anchors = [(parts[p].day, out[p].weekday) for p in out if parts[p].day and out[p].weekday is not None and not parts[p].month]
    if anchors and len({(w - d) % 7 for d, w in anchors}) == 1:
        shift = (anchors[0][1] - anchors[0][0]) % 7
        for p in order:
            if p not in out and parts[p].day:
                out[p] = Day((parts[p].day + shift) % 7)
    return out


def _turned(got: _Parts) -> _Parts:
    return replace(got, day=got.month, month=got.day) if got.swapped else got


def _month_before_day(parts: dict[int, _Parts], weekdays: dict[int, int], month: tuple[int, int] | None,
                      today: date) -> tuple[bool, bool]:
    """(is it month/day?, could it be either?) for a line in which every date reads both ways
    ("11/02 … 11/08"). The weekdays written beside them decide, else what a schedule looks
    like: neighbouring days, not one day out of each of seven months."""
    if any(got.month and not got.swapped or got.swapped and not got.slashed for got in parts.values()):
        return False, False
    if len({(got.day, got.month) for got in parts.values() if got.swapped}) < 3:
        return False, False
    order = sorted(parts)
    ways = [_line_dates(order, line, weekdays, month, today) for line in (parts, {p: _turned(got) for p, got in parts.items()})]
    known = [p for p in order if p in weekdays and parts[p].day]
    if known:
        fits = [sum(1 for p in known if p in way and way[p].weekday() == weekdays[p]) for way in ways]
        return fits[1] > fits[0], False
    if not all(ways):  # no year to try them with: any year shows how far apart they are
        ways = [_line_dates(order, line, weekdays, (today.year, 1), today) for line in (parts, {p: _turned(g) for p, g in parts.items()})]
    spans = [(max(way.values()) - min(way.values())).days + 1 if way else 10_000 for way in ways]
    if spans[1] * 4 <= spans[0]:
        return True, False
    return False, spans[0] * 4 > spans[1]


def _month_first(text: str) -> bool:
    hit = _DM_RE.search(plain(text))
    return bool(hit) and int(hit.group(1)) <= 12 < int(hit.group(2))


def _line_dates(order: list[int], parts: dict[int, _Parts], weekdays: dict[int, int],
                month: tuple[int, int] | None, today: date) -> dict[int, date]:
    numbered = [p for p in order if parts[p].day]
    if not numbered:
        return {}
    stated_year = next((parts[p].year for p in numbered if parts[p].year), None)
    stated_month = next((parts[p].month for p in numbered if parts[p].month), None)

    def build(year: int | None, first_month: int | None) -> dict[int, date]:
        if year is None:
            return {}
        out: dict[int, date] = {}
        current = first_month
        last_day, last_month = 0, None
        for p in numbered:
            got = parts[p]
            y = got.year or year
            if got.month:
                if last_month is not None and got.month < last_month - 6 and not got.year:
                    year += 1
                    y = year
                current, last_month = got.month, got.month
            elif current is None:
                continue
            elif got.day < last_day - 20:  # 30, 31, 1, 2: the next month began
                current += 1
                if current > 12:
                    current, year = 1, year + 1
                y = year
            last_day = got.day
            real = _real_date(y, current, got.day)
            if real is not None:
                out[p] = real
        return out

    first_month = stated_month if any(parts[p].month for p in numbered[:1]) else (month[1] if month else stated_month)
    if stated_year:
        return build(stated_year, first_month)
    if month and month[0]:
        years = [month[0]]
        if stated_month and stated_month < month[1] - 6:
            years.append(month[0] + 1)
    else:
        years = sorted(range(today.year - 4, today.year + 2), key=lambda y: (abs(y - today.year), -y))
    best: dict[int, date] = {}
    best_hits = -1
    known = [p for p in numbered if p in weekdays]
    for year in years:
        got = build(year, first_month)
        hits = sum(1 for p in known if p in got and got[p].weekday() == weekdays[p])
        if hits > best_hits:
            best, best_hits = got, hits
    if known and best_hits < 0.8 * len(known):
        return {}
    if not known and not (month and month[0]):
        return {}  # no year and nothing to check it against
    return best


def find_month(texts: list[str]) -> tuple[int, int] | None:
    for text in texts:
        label = plain(text)
        year = _YEAR_RE.search(label)
        if not year:
            continue
        for word in re.findall(r"[a-z]{3,}", label):
            if word in _MONTHS:
                return int(year.group(1)), _MONTHS[word]
        numeric = re.search(r"\b(\d{1,2})\s?[/.-]\s?(20\d{2})\b", label)
        if numeric and 1 <= int(numeric.group(1)) <= 12 and not _DM_RE.search(label.replace(numeric.group(0), " ")):
            return int(numeric.group(2)), int(numeric.group(1))
    return None


def find_month_name(texts: list[str], short: bool = False) -> int | None:
    """The month a title names without a year ('march rota', 'Dienstplan_Maerz'). `short`: also
    'Dez', where it is known that months are named ('mar' is a Tuesday as well)."""
    for text in texts:
        for word in re.findall(r"[a-z]{3,}" if short else r"[a-z]{4,}", plain(text)):
            if word in _MONTHS:
                return _MONTHS[word]
    return None


def recent(month: int, today: date | None = None) -> tuple[int, int]:
    """(year, month) of the latest such month that has begun."""
    now = today or current_day()
    return (now.year if month <= now.month else now.year - 1), month


def label_month(labels: list[str]) -> int | None:
    """The month the first dated label of a line names ('Mar 1', '3.3.')."""
    return next((got.month for text in labels if (got := _parts(text)) is not None and got.month), None)


def week_start(day: date) -> date:
    return day - timedelta(days=day.weekday())
