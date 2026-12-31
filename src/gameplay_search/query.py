"""Turns a typed sentence into steps in time order.

"lost the cops, then crashed right after"
    step 1  escaped_police
    step 2  crash, starting within 20 s of step 1

Rules do this, not a language model, so the same sentence always gives the same plan, at once and
for free. Only a sentence in which the rules find no event at all goes to the model, if there is one.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from .profile import Profile

SOON, LATER = 20.0, 180.0  # "right after" and plain "then", in seconds
NUMBERS = {
    "a": 1,
    "an": 1,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "ten": 10,
    "fifteen": 15,
    "twenty": 20,
    "thirty": 30,
    "couple of": 2,
    "a couple of": 2,
    "few": 8,
    "a few": 8,
}
_NUMBER = r"(\d+|a couple of|couple of|a few|few|an?|one|two|three|four|five|six|ten|fifteen|twenty|thirty)"
_TIME = _NUMBER + r"[ -]?(seconds?|secs?|s|minutes?|mins?|m)\b"

# Words that say how two things relate in time. Longer ones first.
CONNECTORS: list[tuple[str, str]] = [
    ("near", rf"within {_TIME} of"),
    ("within", rf"within (?:the (?:next|first) )?{_TIME}(?: after(?: that| this| it)?)?"),
    ("later", rf"{_TIME} (?:later|after(?:wards?)?(?: that)?)"),
    (
        "then soon",
        r"(?:and )?(?:then )?(?:right|just|immediately|straight|directly|shortly|soon|moments|seconds) after(?:wards?| that| this| it)\b",
    ),
    ("then soon", r"(?:and )?(?:then )?(?:immediately|instantly|straight ?away|right away|at once)\b"),
    ("then soon", r"(?:and |but |which |only to )?end(?:s|ed|ing)? up\b"),
    ("ends", r"(?:and |that |which |until it )?(?:end(?:s|ed|ing)?|finish(?:es|ed|ing)?) (?:with|in|by)\b(?: me| us)?"),
    ("ends", r"(?:until|till)\b"),
    ("after soon", r"(?:right|just|immediately|straight|directly|shortly|soon|moments|seconds) after\b"),
    ("after soon", r"(?:as soon as|the moment)\b"),
    ("before soon", r"(?:right|just|immediately|shortly|moments|seconds) before\b"),
    ("then", r"(?:and )?(?:then )?(?:after (?:that|this|it)|afterwards?|later on|later|next)\b"),
    ("then", r"(?:and |but )?then\b"),
    (
        "then",
        r"(?:which |that )?(?:follow(?:ed|s) by|lead(?:s|ing)? to|led to|caus(?:ed|es|ing)|result(?:ed|s|ing) in)\b",
    ),
    ("after", r"(?:after|once|following)\b"),
    ("before", r"before\b"),
    ("during", r"(?:while|whilst|during|in the middle of|in the midst of|mid)\b"),
    ("when", r"(?:when|as)\b"),
    ("next", r"(?:,|;|\+|&|->|→|>|\band\b|\bbut\b|\bplus\b)"),
]
_CONNECTOR = re.compile(
    "|".join(f"(?P<c{i}>{'' if p.startswith('(?:,') else chr(92) + 'b'}{p})" for i, (_, p) in enumerate(CONNECTORS))
)
_NOT = re.compile(r"\b(without|didn t|did not|never|not|no(?! longer)|don t|wasn t|avoid\w*)\b")

FILLER = set(
    """a an and are as at back be been being but by can clip clips could did do does even every ever find
finally from get gets getting go goes going gonna got had happen happened happens has have he her him his how i if im in
into is it its just know like literally look made make me moment moments moments' my myself nice of off on one onto or our
out over part please point really recording right s scene scenes see she show shows so some somehow somewhere still
straight suddenly t that the their them there these they thing this those time times to together too totally trying up us
video videos was we went were what where which who will with would wow you your when while then after before again all any
s ve ll d re m am playing play played game gta six 6 vi stuff situation incident part finally footage bit almost""".split()
)


@dataclass
class Step:
    words: str  # what the person typed for this step
    events: list[str] = field(default_factory=list)  # any of these will do; empty = free text
    describe: str = ""  # words left over, matched against scenes and speech
    stars: int | None = None  # "a five star chase"


@dataclass
class Link:
    """How step n+1 relates to step n."""

    kind: str = "after"  # after, during, ends, when (about the same time) or near (any order)
    within: float = LATER


@dataclass
class Plan:
    sentence: str
    steps: list[Step]
    links: list[Link]
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


def simplify(sentence: str) -> str:
    text = sentence.lower().replace("’", "'")
    text = re.sub(r"(\w)'(\w)", r"\1 \2", text)  # didn't -> didn t
    text = re.sub(r"[\"“”.!?()\[\]:*_/\\]", " ", text)
    return re.sub(r"\s+", " ", text).strip(" ,;-")


def parse(sentence: str, profile: Profile) -> Plan:
    text = simplify(sentence)
    spans = _mentions(text, profile)
    pieces = _separate(_split(text, [(a, b) for a, b, _ in spans]), profile)
    clauses, relations, notes = _order(pieces)

    steps: list[Step] = []
    links: list[Link] = []
    waiting: Link | None = None
    for i, clause in enumerate(clauses):
        step = _step(clause, profile)
        joins = relations[i - 1] if i else None
        if joins:
            waiting = _tighter(waiting, joins)
        if step is None:
            continue
        if steps:
            link = waiting or Link()
            if link.kind == "when" and any(profile.events[e].period for e in steps[-1].events):
                link = Link("during", link.within)
            links.append(link)
        waiting = None
        steps.append(step)
    if _NOT.search(text):
        notes.append('Words like "without" and "never" are not understood yet, so that part was not checked.')
    return Plan(sentence.strip(), steps, links, notes)


def from_model(sentence: str, understood, profile: Profile) -> Plan | None:
    """A plan made by a language model, if it makes sense. It may only use names we know."""
    steps = [
        Step(s.words, [e for e in s.events if e in profile.events], s.describe.strip().lower(), s.stars or None)
        for s in understood.steps
        if s.events or s.describe.strip()
    ]
    if not any(s.events for s in steps) or len(understood.links) < len(steps) - 1:
        return None
    return Plan(sentence.strip(), steps, [Link(k.kind, k.within) for k in understood.links[: len(steps) - 1]])


def _tighter(a: Link | None, b: Link) -> Link:
    if a is None or a.kind == "after" and a.within >= b.within:
        return b
    return a


def _mentions(text: str, profile: Profile) -> list[tuple[int, int, str]]:
    """Where events are named. When two overlap, the longer wording wins."""
    found = {
        (m.start(), m.end(), e.name) for e in profile.events.values() for words in e.say for m in words.finditer(text)
    }
    kept: list[tuple[int, int, str]] = []
    for a, b, name in sorted(found, key=lambda s: (s[0] - s[1], s)):
        if all(b <= x or a >= y or (a, b) == (x, y) for x, y, _ in kept):
            kept.append((a, b, name))
    return sorted(kept)


def _seconds(match: re.Match) -> float | None:
    found = re.search(_TIME, match.group())
    if not found:
        return None
    amount = NUMBERS.get(found[1]) or int(found[1])
    return amount * (60 if found[2].startswith("m") else 1)


def _split(text: str, protected: list[tuple[int, int]]) -> list[tuple[str, str, float | None]]:
    """The sentence as a list of ("text", words) and ("join", kind, seconds)."""
    out: list[tuple[str, str, float | None]] = []
    at = 0
    for m in _CONNECTOR.finditer(text):
        if any(a < m.end() and m.start() < b for a, b in protected):
            continue
        if words := text[at : m.start()].strip(" ,"):
            out.append(("text", words, None))
        out.append(("join", CONNECTORS[int(m.lastgroup[1:])][0], _seconds(m)))
        at = m.end()
    if words := text[at:].strip(" ,"):
        out.append(("text", words, None))
    return out


def _separate(pieces: list[tuple[str, str, float | None]], profile: Profile) -> list[tuple[str, str, float | None]]:
    """ "losing the cops I crashed" names two events: cut it behind the first one."""
    out = []
    for piece in pieces:
        kind, words, _ = piece
        spans = _mentions(words, profile) if kind == "text" else []
        cuts = [a[1] for a, b in zip(spans, spans[1:]) if a[:2] != b[:2] and a[2] != b[2]]
        at = 0
        for cut in cuts:
            out += [("text", words[at:cut].strip(), None), ("join", "next", None)]
            at = cut
        out.append(("text", words[at:].strip(), None) if cuts else piece)
    return out


def _link(kind: str, seconds: float | None) -> Link:
    if kind == "within":
        return Link("after", seconds or SOON)
    if kind == "later":
        return Link("after", max(SOON, (seconds or SOON) * 1.5))
    if kind == "near":
        return Link("near", seconds or SOON)
    if kind in ("during", "ends", "when"):
        return Link(kind, SOON)
    return Link("after", SOON if "soon" in kind else LATER)


def _order(pieces: list[tuple[str, str, float | None]]) -> tuple[list[str], list[Link], list[str]]:
    """Puts the clauses in the order things happened. "A after B" means B came first."""
    clauses: list[str] = []
    links: list[Link] = []
    i = 0

    def insert(clause: str, link: Link, position: int) -> None:
        """Adds a clause at a position, with `link` between it and its neighbour."""
        if not clauses:
            clauses.append(clause)
            return
        clauses.insert(position, clause)
        links.insert(min(position, len(links)), link)

    while i < len(pieces):
        kind, words, _ = pieces[i]
        if kind == "text":  # the very first clause, or text without a connector
            insert(words, Link(), len(clauses))
            i += 1
            continue
        joins = []
        while i < len(pieces) and pieces[i][0] == "join":
            joins.append((pieces[i][1], pieces[i][2]))
            i += 1
        strong = [j for j in joins if j[0] != "next"] or joins[:1]
        name, seconds = strong[-1]
        times = [j for j in strong if j[0] in ("within", "later", "near")]
        if i >= len(pieces):  # "... then crashed right after": tightens the last link
            if links and name != "next":
                old, new = links[-1], _link(*(times[-1] if times else (name, seconds)))
                links[-1] = Link(old.kind, min(old.within, new.within) if not times else new.within)
            break
        clause = pieces[i][1]
        i += 1
        link = _link(*(times[-1] if times else (name, seconds)))
        backwards = name.split()[0] in ("after", "when")
        # "after B, A": the clause that follows the comma belongs to this connector
        led_by_comma = joins[0][0] == "next" and len(joins) > 1
        prefix = (not clauses or led_by_comma) and i < len(pieces)
        if name in ("during",):
            if not clauses and i < len(pieces):  # "while being chased, I crashed"
                insert(clause, Link(), 0)
                clause, i = _following(pieces, i)
                insert(clause, link, len(clauses))
            else:  # "crashed while being chased": the chase comes first
                insert(clause, link, max(0, len(clauses) - 1))
        elif backwards:
            if prefix:
                insert(clause, _link("next", None), len(clauses))
                clause, i = _following(pieces, i)
                insert(clause, link, len(clauses))
            elif not clauses:
                insert(clause, link, 0)
            else:  # "A after B"
                insert(clause, link, len(clauses) - 1)
        elif name.startswith("before") and not clauses and i < len(pieces):
            later = clause  # "before B, A"
            clause, i = _following(pieces, i)
            insert(clause, Link(), 0)
            insert(later, link, 1)
        else:
            insert(clause, link, len(clauses))
    return clauses, links, []


def _following(pieces: list[tuple[str, str, float | None]], i: int) -> tuple[str, int]:
    while i < len(pieces) and pieces[i][0] == "join":
        i += 1
    return (pieces[i][1], i + 1) if i < len(pieces) else ("", i)


_STARS = re.compile(r"\b([1-6]|one|two|three|four|five|six)[- ]stars?\b")


def _step(clause: str, profile: Profile) -> Step | None:
    stars = None
    if found := _STARS.search(clause):
        stars = NUMBERS.get(found[1]) or int(found[1])
    spans = _mentions(clause, profile)
    names = list(dict.fromkeys(name for _, _, name in spans))
    left = list(clause)
    for a, b, _ in spans:
        left[a:b] = " " * (b - a)
    if found:
        left[found.start() : found.end()] = " " * (found.end() - found.start())
        if not names:
            names = ["wanted_up", "wanted_start"]
        elif names == ["wanted_start"]:
            names = ["wanted_start", "wanted_up"]
    words = [w for w in re.findall(r"[\w'-]+", "".join(left)) if w not in FILLER]
    if not names and not words:
        return None
    return Step(clause, names, " ".join(words), stars)
