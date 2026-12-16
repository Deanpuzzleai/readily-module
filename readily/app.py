"""Run the Readily workspace with local storage and offline policy search."""

import argparse
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .projects import router, workspace

ROOT = Path(__file__).resolve().parent.parent


def application(root: Path, dist: Path) -> FastAPI:
    app = workspace(router(root, ROOT / "artifacts"), dist)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, default=ROOT / "artifacts/projects")
    parser.add_argument("--port", type=int, default=8020)
    args = parser.parse_args()
    dist = ROOT / "web/dist"
    if not (dist / "index.html").is_file():
        parser.error("Build the web app first with npm --prefix web run build.")
    uvicorn.run(
        application(args.project_dir, dist),
        host="127.0.0.1",
        port=args.port,
        access_log=False,
        proxy_headers=False,
    )


if __name__ == "__main__":
    main()
