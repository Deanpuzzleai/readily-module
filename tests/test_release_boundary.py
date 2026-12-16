"""Stage the release without any real model files or project data."""

import shutil
import subprocess
import sys

import pytest

from readily import cloud_package, minilm
from readily.sources import digest


def test_release_contains_only_runtime_files_and_imports_in_isolation(tmp_path, monkeypatch):
    root = cloud_package.ROOT
    for subdir in ("readily", "deploy", "web/dist/assets"):
        (tmp_path / subdir).mkdir(parents=True)
    for source in [
        *root.glob("requirements*.txt"),
        *root.glob("readily/*.py"),
        root / "readily/login.html",
        root / "deploy/Dockerfile",
    ]:
        shutil.copyfile(source, tmp_path / source.relative_to(root))
    (tmp_path / "web/dist/index.html").write_text('<meta name="readily-build" content="cloud">')
    (tmp_path / "web/dist/mark.svg").write_text("<svg/>")
    (tmp_path / "web/dist/readily.png").write_bytes(b"logo")
    (tmp_path / "web/dist/assets/main.js").write_text("void 0")
    weights = tmp_path / minilm.DEFAULT / "weights"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"test weights")
    for path in ("artifacts/project.pdf", "readily/unrelated.py", "web/dist/project.json", ".env"):
        (tmp_path / path).write_text("private data")

    monkeypatch.setattr(cloud_package, "ROOT", tmp_path)
    monkeypatch.setattr(cloud_package, "FILES", {"weights": digest(weights)})
    monkeypatch.setattr(minilm, "FILES", cloud_package.FILES)
    build = cloud_package.stage()
    assert {p.name for p in build.rglob("*") if p.is_file()}.isdisjoint(
        {"project.pdf", "unrelated.py", "project.json", ".env"}
    )
    assert (build / "runtime/models/minilm/weights").read_bytes() == weights.read_bytes()
    check = (
        "from importlib import import_module\n"
        "from pathlib import Path\n"
        "import readily\n"
        "assert Path(readily.__file__).resolve().parent == Path('readily').resolve()\n"
        "for p in Path('readily').glob('*.py'):\n"
        "    import_module('readily.'+p.stem)\n"
    )
    subprocess.run([sys.executable, "-c", check], cwd=build, check=True, timeout=60)


def test_unknown_model_weights_are_rejected_before_use(tmp_path):
    for name in minilm.FILES:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Missing or invalid"):
        minilm.prepare(tmp_path)
