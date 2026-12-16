"""Rotate the demo gate without placing a password in the command line, image or checkout."""

import argparse
from getpass import getpass
import os
import subprocess

from readily.gate import make_secret


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True)
    args = parser.parse_args()
    password = getpass("New workspace password: ")
    if password != getpass("Confirm workspace password: "):
        raise SystemExit("The passwords differ.")
    secret = make_secret(password)
    subprocess.run(
        [
            "gcloud.cmd" if os.name == "nt" else "gcloud",
            "secrets",
            "versions",
            "add",
            "readily-shared-gate",
            "--project=" + args.project,
            "--data-file=-",
            "--quiet",
        ],
        input=secret.encode("ascii"),
        check=True,
    )
    print("Redeploy the shared service to rotate all running instances.")


if __name__ == "__main__":
    main()
