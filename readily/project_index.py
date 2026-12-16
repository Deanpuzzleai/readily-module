"""Build policy-only FTS passages and rank exact source ranges without billed requests."""

import re
from collections import Counter
from math import fsum, log

from .embeddings import passage_input, vector_key
from .lexical import lexical_terms, normalize_lexical
from .passages import _HEADER, _LABEL, _groups
from .policy_spans import passage, ranked_spans
from .project_store import connect, read_page
from .ranking import fuse, weave
from .sources import check_spans, page_spans

LIMIT = re.compile(
    r"\b(except(?:ions?)?|exclud\w+|unless|however|only if|does not apply|"
    r"not (?:covered|eligible|required|authorized)|limitations?|no later than)\b",
    re.I,
)


def chunks(db, meta, pages, inputs=None):
    """Keep original page offsets. Normalization affects only full-text search."""
    title = normalize_lexical(meta["code"] + " " + meta["title"])
    doc = meta["document"]
    info = {**meta, "pages": len(pages)}
    for n, text in enumerate(pages, 1):
        spans = list(page_spans(doc, n, text))
        if not spans:
            continue
        check_spans(text, spans)
        for group in _groups(text, spans, info, n):
            a, b = group[0]["start"], group[-1]["end"]
            body = text[a:b]
            db.execute(
                "INSERT INTO terms VALUES(?,?,?,?,?,?)",
                (title, normalize_lexical(body), doc, n, a, b),
            )
            value = passage_input(meta, {"text": body})
            key = vector_key(value)
            if inputs is not None:
                inputs[key] = value
            yield (doc, n, a, b), key


def lexical(db, terms, *, limits=False):
    if not terms:
        return []
    expr = " OR ".join('"' + w.replace('"', '""') + '"' for w in terms)
    if limits:
        expr = (
            "("
            + expr
            + ') AND body : (except OR exception OR excluded OR unless OR however OR limitations OR "not covered" OR "not required")'
        )
    rows = db.execute(
        "SELECT doc,page FROM terms WHERE terms MATCH ? ORDER BY bm25(terms,0.5,1),rowid LIMIT 48",
        (expr,),
    )
    return list(dict.fromkeys((doc, n) for doc, n in rows))[:24]


def page(db, loc):
    p = read_page(db, *loc)
    if not p or p["role"] != "policy":
        raise ValueError("Invalid policy page.")
    p["spans"] = [
        {**s, "text": p["text"][s["start"] : s["end"]]} for s in page_spans(*loc, p["text"])
    ]
    return p


def _already_shown(text, start, end, ranges):
    """Consider adjacent observations together, ignoring only whitespace gaps."""
    for a, b in ranges:
        if a > start and text[start : min(a, end)].strip():
            return False
        start = max(start, b)
        if start >= end:
            return True
    return False


def _analyst_hits(db, locations, terms, limit, exclude=(), *, units=None):
    """Keep separate clauses on one page without letting it crowd out other sources."""
    covered = {}
    for identity in exclude:
        doc, n, start, end = identity.split(".")
        covered.setdefault((doc, int(n)), []).append((int(start), int(end)))

    query = set(terms)
    hits = []
    for rank, loc in enumerate(dict.fromkeys(locations)):
        p = page(db, loc)
        if units is not None:
            p["spans"] = [
                dict(id=f"{loc[0]}.{loc[1]}.{a}.{b}", start=a, end=b, text=p["text"][a:b])
                for a, b in units(p)
            ]
        ranges = sorted(covered.get(loc, []))
        spans = ranked_spans(p, query)
        matches = [
            (s, common) for s in spans if (common := query.intersection(lexical_terms(s["text"])))
        ]
        # A direct policy-code or title lookup may match only the indexed metadata.
        if not matches and not ranges and spans:
            matches = [(spans[0], set())]
        seen = set()
        for span, common in matches:
            text = " ".join(span["text"].split())
            if text in seen or _already_shown(p["text"], span["start"], span["end"], ranges):
                continue
            # Preserve BM25 page order for the first match. Discount later matches
            # and pages already represented in the analyst's shortlist.
            priority = rank + (len(seen) + bool(ranges)) * (limit - 2)
            # Agent searches prefer phrase hits, then words, then metadata alone.
            if units is not None:
                priority = (not common, not any(" " in term for term in common), priority)
            hits.append((priority, passage(p, span)))
            seen.add(text)
            if len(seen) == limit:
                break
    return [hit for _, hit in sorted(hits, key=lambda pair: pair[0])[:limit]]


def manual(folder, q):
    terms = lexical_terms(q)
    with connect(folder) as db:
        return _analyst_hits(db, lexical(db, terms), terms, 8)


def related(folder, q, exclude):
    """An independent pass for policy excerpts outside the shortlist, requested by the analyst."""
    terms = lexical_terms(q)
    with connect(folder) as db:
        ranked = lexical(db, terms)
        limits = lexical(db, terms, limits=True)
        return _analyst_hits(db, [*ranked[:7], *limits[:4], *ranked[7:]], terms, 10, exclude)


def match_terms(q):
    """Keep index and search term normalization consistent."""
    return lexical_terms(q)


# Match on the substantive words of each requirement. Units, actors and modal verbs
# remain useful for ranking, but do not establish a connection by themselves.
_COMMON = set(
    """shall must require required policy plan member provider service
    within before after day month hour year week minute business calendar working
    only not may each following applicable""".split()
)
_CONTINUATION = re.compile(
    r"^(?:this |these |such |however\b|except\b|unless\b|provided that\b|within \d)", re.I
)


def _features(terms):
    return {re.sub(r"(?<=[a-z]{3})(?<!s)s\b", "", w) for w in terms}


def _content(words):
    return {
        w for w in words if " " not in w and not w.isnumeric() and w not in _COMMON and len(w) > 1
    }


def _windows(p):
    """Keep introductory labels and dependent sentences with their exact adjacent wording."""
    header = _HEADER.match(p["text"])
    previous = None
    for raw in p["spans"]:
        a, b = raw["start"], raw["end"]
        if header:
            a = max(a, header.end())
        if a >= b:
            continue
        text = p["text"][a:b]
        if _LABEL.fullmatch(text.strip()):
            continue
        if (
            previous
            and b - previous["start"] <= 700
            and (previous["text"].endswith(":") or _CONTINUATION.match(text))
        ):
            a = previous["start"]
        previous = raw
        if text.endswith(":") or not re.search("[a-zA-Z]", text):
            continue
        span = dict(id=f"{p['document']}.{p['page']}.{a}.{b}", start=a, end=b, text=p["text"][a:b])
        yield span, _features(lexical_terms(span["text"]))


def _relevance(query, words, weights):
    common = query & words
    anchors = _content(common)
    numbers = {w for w in common if w.isnumeric()}
    if not anchors or (len(anchors) < 2 and len(_content(query)) > 1 and not numbers):
        return 0
    # Weight distinctive clauses, exact phrases and limits more than frequent topic words.
    strength = fsum(weights[w] for w in common)
    return strength / (10 + len(words)) ** 0.5


class Search:
    """Offline wording search, also used when assisted review is unavailable."""

    def __init__(self, db, *, reranker=None):
        self.db = db
        self.reranker = reranker

    def candidates(self, q):
        terms = match_terms(q)
        initial = fuse([lexical(self.db, terms)], limit=14)
        return initial, lexical(self.db, terms, limits=True)

    def review(self, item):
        """Surface search matches for inspection. No model claims, synthetic quotes or decisions."""
        checks = item["checks"]
        initial, exceptions = self.candidates(item["question"])
        terms = {c["id"]: _features(match_terms(c["text"])) for c in checks}
        rankings = [initial, exceptions[:5]]
        for c in checks:
            if c["text"] != item["question"]:
                best, limits = self.candidates(c["text"])
                rankings.extend([best[:5], limits[:2]])
        locations = weave(rankings)[: min(45, 12 + len(checks))]
        windows = []
        for loc in locations:
            p = page(self.db, loc)
            windows.extend((p, s, w) for s, w in _windows(p))
        df = Counter(w for _, _, words in windows for w in words)
        freq = Counter(w for query in terms.values() for w in query)
        weights = {
            w: (0.2 if w in _COMMON else 2 if w.isnumeric() else 1.5 if " " in w else 1)
            * log(1 + len(windows) / (1 + df[w]))
            / freq[w] ** 0.5
            for w in freq
        }
        options = []
        for p, s, words in windows:
            scores = {k: _relevance(query, words, weights) for k, query in terms.items()}
            if max(scores.values(), default=0):
                role = "qualification" if LIMIT.search(s["text"]) else "relevant"
                options.append((scores, passage(p, s, role)))

        # Filter links separately per check. A passage can be strong for one part of a
        # compound question and incidental for another. Reserve room for each part.
        for k, query in terms.items():
            best = max((scores[k] for scores, _ in options), default=0)
            floor = max(
                best * 0.48, fsum(weights[w] for w in query) * 0.16 / (10 + len(query)) ** 0.5
            )
            for scores, e in options:
                if scores[k] and scores[k] >= floor:
                    e["checks"].append(k)
        options = [(scores, e) for scores, e in options if e["checks"]]
        options.sort(key=lambda pair: max(pair[0].values()), reverse=True)
        # The local cross-encoder can refine a short list, never invent a check link.
        boosts = {}
        if self.reranker and len(options) > 1:
            shortlist = options[:16]
            values = self.reranker.score(
                item["question"][:350], [e["quote"][:900] for _, e in shortlist]
            )
            for i, index in enumerate(
                sorted(range(len(values)), key=values.__getitem__, reverse=True)
            ):
                _, e = shortlist[index]
                boosts[e["id"]] = 1 + 0.5 / (1 + i / 3)
        picks = []
        for role, count in (("relevant", 6), ("qualification", 3)):
            pool = [(scores, e) for scores, e in options if e["role"] == role]
            seen = set()

            def value(pair):
                scores, e = pair
                gain = max(scores[k] * (1 if k in seen else 2) for k in e["checks"])
                return gain * boosts.get(e["id"], 1)

            for _ in range(count):
                if not pool:
                    break
                chosen = max(pool, key=value)
                picks.append(chosen[1])
                seen.update(chosen[1]["checks"])
                pool.remove(chosen)
        return {
            **item,
            "coverage": {"pages": len(locations), "policies": len({d for d, _ in locations})},
            "evidence": picks,
        }
