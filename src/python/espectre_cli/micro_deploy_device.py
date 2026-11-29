# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Filesystem operations executed in the board's root directory during deploy."""

import hashlib
import os

LAUNCHER = b"""import os
entries = os.listdir(".")
if "src" not in entries and "src.previous" in entries:
    os.rename("src.previous", "src")
from src.main import main
main()
"""


def remove_tree(path):
    for name in os.listdir(path):
        child = path + "/" + name
        try:
            os.remove(child)
        except OSError:
            remove_tree(child)
    os.rmdir(path)


def prepare():
    entries = os.listdir(".")
    if "src.previous" in entries:
        if "src" in entries:
            remove_tree("src.previous")
        else:
            os.rename("src.previous", "src")
    if "src.stage" in entries:
        remove_tree("src.stage")
    os.mkdir("src.stage")


def file_digest(path):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        while True:
            block = source.read(512)
            if not block:
                break
            digest.update(block)
    return digest.digest().hex()


def staged_manifest():
    return {name: file_digest("src.stage/" + name) for name in os.listdir("src.stage")}


def stage_launcher_backup():
    path = "src.stage/main.bak"
    with open("main.py", "rb") as source, open(path, "wb") as output:
        while True:
            block = source.read(512)
            if not block:
                break
            if output.write(block) != len(block):
                raise OSError("Incomplete boot launcher backup")
    if file_digest(path) != file_digest("main.py"):
        raise OSError("Could not verify boot launcher backup")


def activate():
    entries = os.listdir(".")
    install_launcher = True
    backup = None
    if "main.py" in entries:
        with open("main.py", "rb") as existing:
            install_launcher = existing.read(len(LAUNCHER) + 1) != LAUNCHER
        if install_launcher:
            backup = "main.py.bak"
            while backup in entries:
                backup += ".bak"
            stage_launcher_backup()

    if install_launcher:
        with open("src.stage/main.new", "wb") as output:
            if output.write(LAUNCHER) != len(LAUNCHER):
                raise OSError("Incomplete boot launcher")

    had_src = "src" in entries
    try:
        # On an upgrade the recovery launcher must be live before moving src.
        # On a first install the application must be in place before the launcher.
        launcher_dir = "src.stage" if had_src else "src"
        if not had_src:
            os.rename("src.stage", "src")
        if backup:
            os.rename(launcher_dir + "/main.bak", backup)
        if install_launcher:
            os.rename(launcher_dir + "/main.new", "main.py")
        if had_src:
            os.rename("src", "src.previous")
            os.rename("src.stage", "src")
    except BaseException:
        current = os.listdir(".")
        if "src.stage" not in current:
            os.rename("src", "src.stage")
        if "src.previous" in current:
            os.rename("src.previous", "src")
        if backup and backup in current:
            os.rename(backup, "main.py")
        elif "main.py" not in entries and "main.py" in current:
            os.remove("main.py")
        raise

    if had_src:
        remove_tree("src.previous")
    for path in ("config_local.py", "config_local.mpy"):
        if path in entries:
            os.remove(path)
