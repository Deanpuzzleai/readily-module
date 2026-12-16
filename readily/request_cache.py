"""Coalesce identical structured requests within a single review job."""

from collections import Counter
from concurrent.futures import Future
from copy import deepcopy
from threading import Lock

from .openai_review import _matches
from .privacy import has_credentials, require_safe_text
from .reuse import fingerprint
from .sources import encode
from .vertex import MODEL, SYSTEM


def _cacheable(task, payload, schema, value):
    if not _matches(value, schema) or has_credentials(encode(value)):
        return False
    if task == "select" and "passages" in payload:
        ids = {p[0] for p in payload["passages"]}
        checks = {c[0] for c in payload["checks"]}
        return len(value["passages"]) <= 10 and all(
            r["id"] in ids and r["checks"] and set(r["checks"]) <= checks for r in value["passages"]
        )
    return True


class CachedReview:
    def __init__(self, client):
        self.client = client
        self.budget, self.map, self.vector = client.budget, client.map, client.vector
        self.ranker = getattr(client, "ranker", None)
        self.sdk_review = getattr(client, "sdk_review", False) is True
        self.review_workers = getattr(client, "review_workers", 10)
        self._lock = Lock()
        self._requests = {}
        self._hits = Counter()

    def model_for(self, task):
        return self.client.model_for(task) if hasattr(type(self.client), "model_for") else MODEL

    def stats(self):
        with self._lock:
            hits = dict(self._hits)
        return dict(self.budget.stats(), responseCacheHits=hits)

    def close(self):
        self.client.close()

    def investigate(self, case):
        # A follow-up can depend on the entire policy index. Reuse only inside
        # this job, with the same ordered packet, coordinates and instructions.
        return self._share(
            "investigate",
            case.key,
            lambda: self.client.investigate(case),
            lambda result: result["valid"],
        )

    def ask(self, task, instructions, payload, schema, *, max_output=2048):
        def generate():
            return self.client.ask(task, instructions, payload, schema, max_output=max_output)

        # Ordered lists, exact wording, provider configuration and schema all matter.
        require_safe_text(encode(payload))
        key = fingerprint(
            self.model_for(task),
            task,
            SYSTEM,
            instructions,
            payload,
            schema,
            max_output,
        )
        return self._share(
            task, key, generate, lambda value: _cacheable(task, payload, schema, value)
        )

    def _share(self, task, key, generate, valid_answer):
        with self._lock:
            pending = self._requests.get(key)
            owner = pending is None
            if owner:
                pending = self._requests[key] = Future()
        if not owner:
            result = pending.result()
            with self._lock:
                self._hits[task] += 1
            return deepcopy(result)

        keep = False
        try:
            answer = generate()
            # Never cache an exception, refusal, incomplete response or malformed JSON.
            # The ordinary source and check validators run again on every consumer.
            valid = valid_answer(answer)
            pending.set_result(deepcopy(answer))
            keep = valid
            return answer
        except BaseException as error:
            pending.set_exception(error)
            raise
        finally:
            with self._lock:
                if not keep:
                    self._requests.pop(key, None)
                elif len(self._requests) > 1024:
                    # Never evict a request another worker is still executing.
                    oldest = next((k for k, f in self._requests.items() if f.done()), None)
                    self._requests.pop(oldest, None)
