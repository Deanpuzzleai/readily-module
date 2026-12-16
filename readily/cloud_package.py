"""Stage an allowlisted build context with only the app and pinned public model weights."""

from pathlib import Path
from shutil import copyfile
from tempfile import mkdtemp

from .minilm import DEFAULT, FILES, prepare
from .sources import digest

ROOT = Path(__file__).resolve().parents[1]


MODULES = (
    "reuse",
    "request_cache",
    "regulatory_context",
    "gate",
    "vertex",
    "openai_review",
    "agent_review",
    "agent_tools",
    "sdk_meter",
    "assisted",
    "assisted_text",
    "cloud_app",
    "cloud_store",
    "cloud_worker",
    "projects",
    "project_store",
    "project_worker",
    "project_text",
    "project_index",
    "curation",
    "form",
    "ranking",
    "policy_spans",
    "minilm",
    "__init__",
    "embeddings",
    "lexical",
    "passages",
    "policies",
    "privacy",
    "scope",
    "sources",
)


def _copy(root: Path, name: Path, target: Path, expected: str | None = None):
    """Copy a regular file inside the approved source tree."""
    source = root / name
    if (
        name.is_absolute()
        or ".." in name.parts
        or source.is_symlink()
        or not source.resolve(strict=True).is_relative_to(root.resolve(strict=True))
        or not source.is_file()
    ):
        raise ValueError("Invalid package path")
    out = target / name
    out.parent.mkdir(parents=True, exist_ok=True)
    copyfile(source, out)
    if expected and digest(out) != expected:
        raise ValueError("Packaged model differs from the verified version")


def stage():
    if 'name="readily-build" content="cloud"' not in (ROOT / "web/dist/index.html").read_text(
        encoding="utf8"
    ):
        raise ValueError("Run npm --prefix web run build:cloud before staging the hosted app.")
    prepare(ROOT / DEFAULT)
    dest = Path(mkdtemp(prefix="cloud-", dir=ROOT / "artifacts"))
    for module in MODULES:
        _copy(ROOT, Path("readily") / f"{module}.py", dest)
    for name in (
        "requirements.txt",
        "requirements-rank.txt",
        "requirements-agents.txt",
        "requirements-cloud.txt",
        "web/dist/index.html",
        "web/dist/mark.svg",
        "web/dist/readily.png",
        "readily/login.html",
    ):
        _copy(ROOT, Path(name), dest)
    for asset in (ROOT / "web/dist/assets").iterdir():
        if asset.suffix not in {".js", ".css", ".woff2"}:
            raise ValueError("Unexpected web asset")
        _copy(ROOT, asset.relative_to(ROOT), dest)
    for name, expected in FILES.items():
        _copy(ROOT / DEFAULT, Path(name), dest / "runtime/models/minilm", expected)
    copyfile(ROOT / "deploy/Dockerfile", dest / "Dockerfile")
    return dest


if __name__ == "__main__":
    print(stage())
