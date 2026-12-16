"""Optional CPU-only cross-encoder. Download public weights only on explicit CLI request."""

import argparse
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from .sources import digest

REPO = "cross-encoder/ms-marco-MiniLM-L6-v2"
REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
FILES = {
    "onnx/model_quint8_avx2.onnx": "c80a8b34256ea453093d612e3ac48d3d965a0c0a48c7906709af8b8e28461bf9",
    "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
}
DEFAULT = Path("artifacts/models/minilm")


def prepare(folder: Path, *, download: bool = False) -> None:
    for name, expected in FILES.items():
        path = folder / name
        if download and not path.exists():
            with urlopen(
                f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}", timeout=90
            ) as response:
                data = response.read(25_000_000)
            if sha256(data).hexdigest() != expected:
                raise ValueError(f"Unexpected download digest for {name}")
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(data)
        if not path.is_file() or digest(path) != expected:
            raise ValueError(
                f"Missing or invalid {name}. Run python -m readily.minilm to prepare weights."
            )


class MiniLM:
    name = f"{REPO}@{REVISION}/quint8"

    def __init__(self, folder: Path = DEFAULT, *, threads=4):
        from onnxruntime import InferenceSession, SessionOptions
        from tokenizers import Tokenizer

        prepare(folder)
        options = SessionOptions()
        options.intra_op_num_threads = threads
        self.model = InferenceSession(
            str(folder / "onnx/model_quint8_avx2.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()

    def score(self, query: str, texts: list[str]) -> list[float]:
        # Score every token of long passages by overlapping windows, keep the maximum.
        q = self.tokenizer.encode(query, add_special_tokens=False)
        width = 512 - len(q.ids) - 3
        if width < 64:
            raise ValueError("Query too long for this reranker")
        batches = []
        for i, passage in enumerate(texts):
            p = self.tokenizer.encode(passage, add_special_tokens=False)
            if len(p.ids) > width:
                p.truncate(width, stride=32)
            for window in [p, *p.overflowing]:
                pair = self.tokenizer.post_process(q, window)
                batches.append((i, pair))
        scores = [-float("inf")] * len(texts)
        for start in range(0, len(batches), 8):
            group = batches[start : start + 8]
            longest = max(len(pair.ids) for _, pair in group)
            for _, pair in group:
                pair.pad(longest)
            inputs = {
                "input_ids": np.array([p.ids for _, p in group], dtype=np.int64),
                "attention_mask": np.array([p.attention_mask for _, p in group], dtype=np.int64),
                "token_type_ids": np.array([p.type_ids for _, p in group], dtype=np.int64),
            }
            logits = self.model.run(None, inputs)[0].reshape(-1)
            if not np.isfinite(logits).all():
                raise ValueError("Nonfinite MiniLM score")
            for (i, _), logit in zip(group, logits, strict=True):
                scores[i] = max(scores[i], float(logit))
        return scores


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, default=DEFAULT)
    prepare(cli.parse_args().folder, download=True)
    print(f"Verified {REPO}@{REVISION}")
