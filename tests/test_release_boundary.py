"""Stage the release from a clean checkout without project data."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from readily import cloud_package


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
    for path in ("project.pdf", "readily/unrelated.py", "web/dist/project.json", ".env"):
        (tmp_path / path).write_text("private data")

    monkeypatch.setattr(cloud_package, "ROOT", tmp_path)
    build = cloud_package.stage()
    assert {p.name for p in build.rglob("*") if p.is_file()}.isdisjoint(
        {"project.pdf", "unrelated.py", "project.json", ".env"}
    )
    assert (build / "readily/google_rank.py").is_file()
    assert not (build / "runtime").exists()
    for line in (build / "requirements-cloud.txt").read_text().splitlines():
        if line.startswith("-r "):
            assert (build / line.removeprefix("-r ")).is_file()
    check = (
        "from importlib import import_module\n"
        "from pathlib import Path\n"
        "import readily\n"
        "assert Path(readily.__file__).resolve().parent == Path('readily').resolve()\n"
        "for p in Path('readily').glob('*.py'):\n"
        "    import_module('readily.'+p.stem)\n"
    )
    subprocess.run([sys.executable, "-c", check], cwd=build, check=True, timeout=60)


def test_release_rejects_files_outside_the_source_tree(tmp_path):
    root = tmp_path / "app"
    root.mkdir()
    secret = tmp_path / ".env"
    secret.write_text("private data")
    with pytest.raises(ValueError, match="Invalid package path"):
        cloud_package._copy(root, Path("../.env"), tmp_path / "build")
