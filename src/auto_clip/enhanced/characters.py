"""Ground character references in dialogue, independently of speaker attribution."""

import re
from collections import defaultdict

from auto_clip.enhanced.identities import _NAME, _SKIP, _TITLE, _resolve

_ALIAS = re.compile(rf"\b({_NAME} {_NAME}), (?:also known as|known as|aka) ({_NAME})\b")
_RELATION = re.compile(rf"\b({_NAME} {_NAME}), (?:her|his|my|their) (ex|boss|father|mother|brother|sister)\b")
_KIN = re.compile(rf"\b(Aunt|Uncle) ({_NAME})\b")


class Cast:
    """Require an explicit full name or an unambiguous repeated title.

    A local relation describes the named person. It cannot resolve the other
    end of a pronoun or identify the voice in a later scene.
    """

    def __init__(self, planner):
        names = defaultdict(set)
        titles = defaultdict(set)
        declarations, relations = [], []
        for key, name, kind in _resolve(planner.lines):
            if kind in {"self", "relationship"}:
                declarations.append((key, name, None))
        for key, (_, _, text) in planner.lines.items():
            for name, alias in _ALIAS.findall(text):
                if not _SKIP.intersection([*name.split(), alias]):
                    declarations.append((key, name, alias))
            for title, surname in _TITLE.findall(text):
                titles[surname].add(title.rstrip(".").title() + ". " + surname)
            relations.extend((key, name, rel) for name, rel in _RELATION.findall(text))
            relations.extend((key, short, rel.lower()) for rel, short in _KIN.findall(text))

        for key, name, alias in declarations:
            for spelling in [name, *name.split(), alias]:
                if spelling:
                    names[spelling].add(name)
        for surname, forms in titles.items():
            for form in forms:
                if len(forms) == 1:
                    names[form].update(names.get(surname) or {form})
                else:
                    names[form].update(forms)
        self.ambiguous = sorted(k for k, v in names.items() if len(v) > 1)
        aliases = {k: next(iter(v)) for k, v in names.items() if len(v) == 1}
        self.mentions = defaultdict(dict)
        self.relations = []
        for key, name, relation in relations:
            if name in aliases:
                self.relations.append({"id": key, "name": aliases[name], "relation": relation})
        if not aliases:
            return
        token = re.compile(r"\b(?:" + "|".join(map(re.escape, sorted(names, key=lambda k: (-len(k), k)))) + r")\b")
        for key, (_, _, text) in planner.lines.items():
            normalized = _TITLE.sub(lambda m: m[1].rstrip(".").title() + ". " + m[2], text)
            for match in token.finditer(normalized):
                spelling = match[0]
                if spelling in aliases:
                    name = aliases[spelling]
                    # A surname like June can also be a month. Require a title
                    # or a full name, and exclude calendar uses of given names.
                    if (spelling == name.split()[-1] and spelling != name
                            or re.search(r"\b(?:in|during|until|last|next) $", normalized[:match.start()], re.IGNORECASE)
                            and spelling in {"April", "May", "June", "August"}):
                        continue
                    if spelling == name or key not in self.mentions[name]:
                        self.mentions[name][key] = spelling

    def describe(self):
        return {"ambiguous": self.ambiguous, "relations": self.relations,
                "mentions": {name: dict(rows) for name, rows in self.mentions.items()}}

    def links(self, seen):
        """Only reward an alias when its full-name introduction also survives."""
        links = []
        for name, rows in self.mentions.items():
            full = next((k for k, token in rows.items() if k in seen and token == name), None)
            if not full:
                continue
            for row in self.relations:
                key = row["id"]
                if row["name"] != name or key not in seen:
                    continue
                other = next((k for k, token in rows.items() if k in seen and token != name), None)
                if other and other != full:
                    links.append({"name": name, "relation": row["relation"],
                                  "refs": list(dict.fromkeys((full, key, other)))})
        return links


_REQUEST = r"\b(?:look into|investigate|check on)\b"
_LOCAL = (
    ("goal", "investigate", _REQUEST),
    ("knowledge", "report_ready", r"\b(?:I've got it|here's the report|I found out)\b"),
    ("emotion", "fear_of_loss", r"\b(?:gonna|going to|might|could) lose my (?:job|home)\b"),
    ("action", "defend", r"\byou touch .{1,25} and I'll (?:kill|stop|hurt) you\b"),
    ("emotion", "alarm", r"^(?:help|help me)[.!]+$"),
    ("knowledge", "accident", r"\b(?:voice (?:note|memo)|message|recording) was an accident\b"),
    ("goal", "keep_working", r"\b(?:not leaving|can't leave)\b.{0,60}\buntil\b"),
    ("knowledge", "trapped", r"\b(?:door is locked|we're trapped|can't get out)\b"),
    ("goal", "confront", r"\b(?:talk|ask) about .{0,32}\b(?:recording|voice note|message)\b"),
)
_NAMED = (
    ("action", "caregiving", r"(?:'s| is) raising\b"),
    ("action", "coercion", r" won't let me (?:leave|go)\b"),
    ("knowledge", "debt", r", (?:her|his|my) ex, .{0,24}\bdebts?\b"),
)
_INQUIRY = re.compile(_REQUEST + r" ([A-Z][a-z]+)\b", re.IGNORECASE)


_HEDGE = re.compile(
    r"\b(?:nobody|no one|never|isn't|wasn't|didn't|doesn't|don't|cannot|can't|"
    r"might not|not|unsure|doubt|unclear|possibly|maybe|if|whether)\b", re.IGNORECASE,
)


def affirmed(pattern, text):
    """Match the relevant clause, ignoring speculation and negation near the event."""
    text = text.replace("’", "'")
    for match in re.finditer(pattern, text, re.IGNORECASE):
        prefix = re.split(r"[.!?,;]|\bbut\b", text[:match.start()], flags=re.IGNORECASE)[-1]
        if not _HEDGE.search(prefix[-55:]) and not _HEDGE.search(match[0]):
            return True
    return False


def timeline(planner, cast, sources):
    """Keep heard statements apart from beliefs or identities inferred by the editor."""
    from auto_clip.enhanced.states import turns

    tracks = []
    for scene, block in enumerate(planner.blocks):
        for key in block:
            text = planner.lines[key][2].strip().replace("’", "'")
            if (not text or text.endswith("?")
                    or re.search(r"\b(?:don't|never|didn't|not going to|won't) (?:look into|check on|investigate|"
                                 r"talk about|ask about)\b", text, re.IGNORECASE)):
                continue
            facts = []
            for dimension, state, pattern in _LOCAL:
                if (re.search(pattern, text, flags=re.IGNORECASE) if state in {"keep_working", "fear_of_loss"}
                        else affirmed(pattern, text)):
                    facts.append((dimension, state, None))
            for name, mentions in cast.mentions.items():
                if key not in mentions:
                    continue
                token = re.escape(mentions[key])
                for dimension, state, pattern in _NAMED:
                    if re.search(r"\b" + token + pattern, text):
                        facts.append((dimension, state, name))
                query = _INQUIRY.search(text)
                if query and query[1] == mentions[key] and affirmed(_REQUEST, text):
                    facts.append(("action", "investigation_requested", name))
            for dimension, state, name in facts:
                tracks.append({"scene": scene, "name": name, "scope": "named_subject" if name else "local",
                               "dimension": dimension, "state": state, "refs": [key]})
    return {"facts": tracks, "changes": [
        {"kind": t.kind, "before": t.before, "after": t.after, "refs": list(t.refs),
         "scope": "episode_speaker" if t.actor else "local", "speaker": t.actor}
        for t in turns(planner, sources)
    ]}
