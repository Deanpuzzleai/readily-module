"""Process immutable uploads in a separate job, with opt-in assisted review."""

import re
import sys
from datetime import datetime
from itertools import zip_longest
from pathlib import Path

from .curation import curate, reference_ranges, sections
from .policies import parse_policy
from .privacy import mask_credentials, restricted_originals
from .project_index import Search, chunks
from .project_store import (
    append,
    connect,
    progress,
    read_page,
    status,
    update,
    worker_lock,
)
from .project_text import extract
from .regulatory_context import resolve
from .scope import eligible, upload_program
from .sources import _extract, digest, encode, source_text

LETTER = re.compile(r"\b(?:APL|All Plan Letter(?:\s*\(APL\))?)[ -]+(\d{2}-\d{3})\b", re.I)


class InputError(Exception):
    pass


def read_files(folder, db, files, publish=None):
    documents = {}
    for i, row in enumerate(files, 1):
        doc, role, name = row["id"], row["role"], row["name"]
        progress(
            db,
            stage="Reading PDFs",
            done=i - 1,
            total=len(files),
            detail=f"Reading {name}",
        )
        if publish:
            publish.progress(status(db))
        file = folder / (doc + ".pdf")
        try:
            if digest(file) != row["sha"]:
                raise InputError(f"{name} changed during upload. Please upload it again.")
            pages = _extract(file.read_bytes())
        except InputError:
            raise
        except Exception as exc:
            raise InputError(
                f"Could not read {name}. Check for a damaged or password-protected PDF."
            ) from exc
        if not pages or not any(text.strip() for text in pages):
            raise InputError(
                f"{name} contains no selectable text. Please use an OCR or text-based PDF."
            )
        restricted = bool(restricted_originals({(doc, n): p for n, p in enumerate(pages)}))
        pages = [mask_credentials(p) for p in pages]
        fields = parse_policy(name, pages) if role == "policy" else {}
        stem = Path(name).stem
        code = fields.get("code") or stem
        if role == "apl" and (letter := LETTER.search(pages[0][:1500])):
            code = "APL " + letter[1]
        info = dict(
            document=doc,
            role=role,
            title=fields.get("title") or stem,
            code=code,
            total_pages=len(pages),
            revised=fields.get("revised"),
            programs=fields.get("programs", []),
            restricted=restricted,
            eligible=True,
        )
        documents[doc] = (info, pages)
    return documents


def audience(docs):
    # A missing or conflicting declaration keeps all policies in the search.
    programs = {
        upload_program(meta["role"], pages)
        for meta, pages in docs.values()
        if meta["role"] != "policy"
    }
    return next(iter(programs)) if len(programs) == 1 else None


def edition_date(text):
    """Use an explicit issue or update label. Never infer a date from the file name."""
    values = re.findall(
        r"(?im)^[ \t]*(?:date|updated|issued|published)[ \t:]+([^\n]{4,30})$", text[:2000]
    )
    if len(values) != 1:
        return None
    for fmt in ("%B %d, %Y", "%m/%d/%Y", "%Y-%m-%d", "%B %Y"):
        try:
            day = datetime.strptime(values[0].strip(), fmt)
            return day.strftime("%Y-%m") if fmt == "%B %Y" else day.date().isoformat()
        except ValueError:
            continue
    return None


def build_index(db, docs, program, warnings, publish=None, inputs=None):
    keys = []
    excluded = 0
    blank = 0
    for i, (doc, (meta, pages)) in enumerate(docs.items(), 1):
        progress(
            db,
            stage="Building index",
            done=i - 1,
            total=len(docs),
            detail=f"Indexing {meta['title']}",
        )
        if publish:
            publish.progress(status(db))
        if meta["role"] == "policy" and program and not eligible(meta, program):
            meta["eligible"] = False
            excluded += 1
        with db:
            db.execute("UPDATE files SET meta=? WHERE id=?", (encode(meta), doc))
            if not meta["eligible"]:
                continue
            blank += sum(not p.strip() for p in pages)
            db.executemany(
                "INSERT INTO pages VALUES(?,?,?)",
                ((doc, n, p) for n, p in enumerate(pages, 1)),
            )
            if meta["role"] == "policy":
                keys.extend(chunks(db, meta, pages, inputs))
    if excluded:
        warnings.append(
            f"Excluded {excluded} policies whose program markings did not include {program}."
        )
    if not program:
        warnings.append(
            "No single program identified. All uploaded policies were searchable. Check applicability."
        )
    if blank:
        warnings.append(f"{blank} pages contained no selectable text. Check the original PDFs.")
    if not keys:
        raise InputError(
            "No searchable policy pages were available for this review. Check the program and files."
        )
    return keys


def anchor(docs, doc, loc):
    meta, pages = docs[doc]
    n, a, b = loc["page"], loc["start"], loc["end"]
    if meta["role"] == "policy":
        raise InputError("The regulatory source could not be verified.")
    try:
        text = source_text(pages, loc)
    except ValueError:
        raise InputError("The regulatory source could not be verified.") from None
    if loc.get("quote", text) != text:
        raise InputError("The regulatory wording differs from the saved source.")
    return dict(
        id=f"{doc}.{n}.{a}.{b}",
        document=doc,
        code=meta["code"],
        title=meta["title"],
        page=n,
        start=a,
        end=b,
        quote=text,
        role="source",
        checks=[],
        revised=None,
        total_pages=len(pages),
    )


def prepare(db, docs, warnings, publish=None, ai=None):
    forms, guides, referenced = [], [], set()
    extraction_notices = 0
    ledger = []
    offset = 0
    letters = {}
    for doc, (meta, pages) in docs.items():
        if meta["role"] == "apl" and (match := LETTER.search(pages[0][:1500])):
            letters.setdefault(match[1], []).append(doc)
    sources = [
        doc
        for role in ("form", "guide", "apl")
        for doc, (meta, _) in docs.items()
        if meta["role"] == role
    ]
    for i, doc in enumerate(sources):
        meta, pages = docs[doc]
        progress(
            db,
            stage="Extracting items",
            done=i,
            total=len(sources),
            detail=f"Reading requirements in {meta['title']}",
        )
        if publish:
            publish.progress(status(db))
        if doc in referenced:
            continue
        role = meta["role"]
        headings = sections(pages) if role != "form" else {}
        target = forms if role == "form" else guides
        first = len(target)
        source_date = edition_date(pages[0]) if role != "form" else None
        items, blocks = extract(role, pages)
        if ai is not None:
            from .assisted_text import enhance

            def report(done, total):
                progress(
                    db,
                    stage="Extracting items",
                    done=done,
                    total=total,
                    detail=f"Checking source sections in {meta['title']}",
                )
                if publish:
                    publish.progress(status(db))

            items, blocks, notices = enhance(role, pages, items, blocks, ai, report)
            extraction_notices += len(notices)
            warnings.extend(f"{meta['code']} · {notice}" for notice in notices)
        for item in items:
            item_date = source_date
            n = len(target) + 1
            notes = list(item["warnings"])
            context = []
            anchors = [anchor(docs, doc, s) for s in item["sources"]]
            checks = [{"id": f"{role}{n}.{j}", "text": c} for j, c in enumerate(item["checks"], 1)]
            if match := LETTER.search(item.get("reference", "")):
                ids = letters.get(match[1], [])
                if len(ids) == 1:
                    linked = ids[0]
                    item_date = edition_date(docs[linked][1][0])
                    referenced.add(linked)
                    for p in item.get("apl_pages", []):
                        linked_pages = docs[linked][1]
                        if 1 <= p <= len(linked_pages) and linked_pages[p - 1].strip():
                            anchors.append(
                                anchor(
                                    docs,
                                    linked,
                                    dict(
                                        page=p,
                                        start=0,
                                        end=len(linked_pages[p - 1]),
                                    ),
                                )
                            )
                        else:
                            notes.append(f"Referenced APL page {p} is unavailable.")
                else:
                    notes.append("Check the APL reference. No unique matching letter was uploaded.")
            if role == "form":
                checks, context, notices = resolve(
                    item["question"],
                    checks,
                    [a for a in anchors if docs[a["document"]][0]["role"] == "apl"],
                    n,
                )
                notes.extend(notices)
            else:
                # Retain the original actor, qualifications and nearby text
                # when an extracted action is only a fragment of the source.
                context = [
                    a["quote"][:1200]
                    for a in anchors[:3]
                    if " ".join(a["quote"].split()) != item["question"]
                ]
            target.append(
                dict(
                    number=n,
                    question=item["question"],
                    source=anchors,
                    checks=checks,
                    warnings=notes,
                    sourceDate=item_date,
                    **({"regulatoryContext": context} if context and ai is not None else {}),
                    **(
                        {"section": meta["code"] + " · " + headings[anchors[0]["page"]]}
                        if headings
                        else {}
                    ),
                )
            )
        if not items:
            warnings.append(
                f"No individual items identified in {meta['title']}. Inspect the source."
            )
        if role != "form":
            for b in blocks:
                ledger.append(
                    {
                        **b,
                        "document": doc,
                        "code": meta["code"],
                        "source_page": b["page"],
                        "page": b["page"] + offset,
                        "numbers": [n + first for n in b["numbers"]],
                    }
                )
            offset += len(pages)
    if not forms and not guides and not ledger:
        raise InputError(
            "No questions or obligations could be extracted. Check the document type and text."
        )
    if ai is not None:
        warnings.append(
            "Check the original wording before citing. AI can miss requirements or flag unrelated rules."
        )
    elif forms or guides:
        warnings.append(
            "Search suggests passages by wording. Check scope, exceptions and omissions."
        )
    if ai is None and any(
        doc not in referenced and docs[doc][0]["role"] != "form" for doc in sources
    ):
        warnings.append(
            "Extraction looks for explicit duties. Review unlinked narrative in guide coverage."
        )
    covered = sorted({b["page"] for b in ledger})
    guide = dict(
        title="Guides and All Plan Letters",
        pages=offset,
        covered_pages=covered,
        ledger=ledger,
        issues=[],
    )
    name = status(db)["id"]
    base = dict(
        schema="evidence-v1",
        snapshot=name,
        version="upload-1",
        forms=[],
        guideReviews=[],
        guide=guide,
    )
    with db:
        db.execute("UPDATE state SET overview=?", (encode(base),))
        update(
            db,
            stage="Finding evidence",
            done=0,
            total=len(forms) + len(guides),
            formTotal=len(forms),
            guideTotal=len(guides),
            warnings=warnings,
            detail="Preparing policy searches.",
            blocks=len(ledger),
            previewVersion=2,
            extractionNotices=extraction_notices,
        )
    return forms, guides


def verify(db, item):
    ids = {c["id"] for c in item["checks"]}
    for e in item["evidence"]:
        if item.get("analysis", {}).get("relations") == "v1":
            direct = set(e["directChecks"])
            limits = set(e["qualificationChecks"])
            if direct & limits or not (direct | limits) <= set(e["checks"]):
                raise InputError("Evidence relationships could not be verified.")
        p = read_page(db, e["document"], e["page"])
        if (
            not p
            or p["role"] != "policy"
            or not set(e["checks"]) <= ids
            or not e["checks"]
            or e["role"] not in {"relevant", "qualification"}
            or e["id"] != f"{e['document']}.{e['page']}.{e['start']}.{e['end']}"
            or not 0 <= e["start"] < e["end"] <= len(p["text"])
            or e["quote"] != p["text"][e["start"] : e["end"]]
            or any(e[k] != p[k] for k in ("title", "code", "total_pages", "revised"))
        ):
            raise InputError(
                "A policy quotation could not be verified. The affected item was withheld."
            )


def process(folder, root, db, *, publish=None, ai=None):
    with db:
        db.execute("BEGIN IMMEDIATE")
        if status(db)["status"] != "queued":
            return
        update(
            db,
            status="processing",
            stage="Reading PDFs",
            detail="Preparing the uploaded PDFs.",
        )
    files = db.execute("SELECT * FROM files ORDER BY role,name,id").fetchall()
    warnings = list(status(db).get("warnings", []))
    docs = read_files(folder, db, files, publish)
    program = audience(docs)
    inputs = {} if ai else None
    keys = build_index(db, docs, program, warnings, publish, inputs)
    if ai is not None:
        from .assisted import Vectors, investigate_all
        from .request_cache import CachedReview
        from .reuse import PolicyVectors

        cache = None
        if publish is not None:
            ai = CachedReview(ai)
            cache = PolicyVectors(publish.workspace.bucket, files, keys)

        def notify(done, total):
            progress(
                db,
                stage="Building index",
                detail="Indexing the meaning of policy passages",
                done=done,
                total=total,
                ai=ai.budget.stats(),
            )
            if publish:
                publish.progress(status(db))

        notify(0, len(inputs))
        vectors = Vectors(db, keys, inputs, ai, notify, cache=cache)
        if vectors.missing:
            warnings.append(
                f"{vectors.missing} passages had no vector. Full-text search remained available."
            )
        with db:
            update(
                db,
                mode="AI-assisted review",
                vectorCount=len(inputs) - vectors.missing,
                reusedPolicyVectors=vectors.reused,
                missingPolicyVectors=vectors.missing,
                chunkCount=len(keys),
            )
        del inputs
    forms, guides = prepare(db, docs, warnings, publish, ai)
    ranges = reference_ranges(
        (doc, n, text)
        for doc, (meta, pages) in docs.items()
        if meta["role"] == "policy" and meta["eligible"]
        for n, text in enumerate(pages, 1)
    )
    del docs
    if publish:
        publish.index_ready(db)
    ranker = None
    model_dir = root / "models" / "minilm"
    if model_dir.is_dir() and (forms or guides):
        from .minilm import MiniLM

        try:
            ranker = MiniLM(model_dir, threads=1 if ai is not None else 4)
        except (ImportError, ValueError, OSError, RuntimeError):
            warnings.append("Reranking unavailable. Using the passage index.")
    tasks = (
        (kind, item)
        for pair in zip_longest(forms, guides)
        for kind, item in zip(("forms", "guides"), pair)
        if item is not None
    )
    if ai is not None:
        incomplete = unavailable = 0
        for kind, result in investigate_all(folder, tasks, ai, vectors, ranker, ranges):
            result.pop("regulatoryContext", None)
            verify(db, result)
            result = curate(result, ranges)
            incomplete += result["analysis"]["status"] != "complete"
            unavailable += result["analysis"]["status"] == "unavailable"
            progress(
                db,
                ai=ai.budget.stats(),
                detail="Checking sources and looking for competing policy language",
            )
            append(db, kind, result)
            if publish:
                publish.item_ready(status(db), kind, result)
        if incomplete:
            subject = "1 item needs" if incomplete == 1 else f"{incomplete} items need"
            warnings.append(
                f"{subject} manual follow-up because part of the evidence search was incomplete."
            )
        if ai.budget.capped:
            warnings.append(
                "Some AI requests exceeded the remaining allowance. Check incomplete items."
            )
        progress(
            db,
            status="complete",
            mode="Policy search"
            if unavailable == len(forms) + len(guides)
            else "AI-assisted review",
            stage="Complete",
            detail="All available items are ready.",
            warnings=warnings,
            incompleteItems=incomplete,
            ai=ai.stats() if isinstance(ai, CachedReview) else ai.budget.stats(),
        )
        return
    search = Search(db, reranker=ranker)
    for kind, item in tasks:
        label = "question" if kind == "forms" else "obligation"
        progress(db, detail=f"Checking policy excerpts for {label} {item['number']}.")
        result = search.review(item)
        verify(db, result)
        result = curate(result, ranges)
        append(db, kind, result)
        if publish:
            publish.item_ready(status(db), kind, result)
    progress(
        db,
        status="complete",
        stage="Complete",
        detail="All available items are ready.",
        warnings=warnings,
    )


def run(folder, root):
    with worker_lock(folder) as acquired, connect(folder) as db:
        if not acquired:
            return
        try:
            process(folder, root, db)
        except InputError as exc:
            progress(db, status="failed", stage="Review stopped", error=str(exc))
        except Exception:
            progress(
                db,
                status="failed",
                stage="Review stopped",
                error="Processing stopped. Check the supplied files and retry.",
            )
            raise


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
