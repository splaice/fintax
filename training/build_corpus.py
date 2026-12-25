#!/usr/bin/env python3
"""Deterministic corpus builder for fintax train/val/blind splits."""

import argparse
import hashlib
import json
import os
import random
import shutil
import subprocess
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

LABELS = [
    "plain", "rust", "python", "javascript", "go", "c", "java", "csharp",
    "swift", "kotlin", "ruby", "php", "lua", "sql", "yaml", "toml",
    "markdown", "shell", "json", "html", "css", "ini", "make", "docker", "diff",
]

MAX_FILE_BYTES = 256 * 1024
MAX_SAMPLE_DEDUP = 8192

PYGMENTS_ALIASES = {
    "rust": ["rust"],
    "python": ["python"],
    "javascript": ["js", "jsx", "ts", "tsx"],
    "go": ["go"],
    "c": ["c", "cpp", "cuda", "arduino"],
    "java": ["java"],
    "csharp": ["csharp"],
    "swift": ["swift"],
    "kotlin": ["kotlin"],
    "ruby": ["rb"],
    "php": ["php"],
    "lua": ["lua", "luau"],
    "sql": ["psql", "postgresql", "tsql"],
    "yaml": ["yaml", "yaml+jinja"],
    "toml": ["toml"],
    "markdown": ["markdown", "md"],
    "shell": ["bash", "fish", "tcsh"],
    "json": ["json", "jsonld"],
    "html": ["html", "xml", "xslt", "vue", "rhtml"],
    "css": ["css"],
    "ini": ["ini", "properties", "unixconfig", "pkgconfig", "ldaprc", "pacmanconf"],
    "make": ["make"],
    "docker": ["docker"],
    "diff": [],
}

EXACT_FILENAME_RULES = {
    "makefile": "make",
    "gnumakefile": "make",
    "bsdmakefile": "make",
    "justfile": "make",
    "dockerfile": "docker",
    "containerfile": "docker",
    "cargo.lock": "toml",
    "rust-toolchain": "toml",
    "rust-toolchain.toml": "toml",
    "uv.lock": "toml",
    "poetry.lock": "toml",
    ".bashrc": "shell",
    ".bash_profile": "shell",
    ".bash_login": "shell",
    ".bash_logout": "shell",
    ".bash_aliases": "shell",
    ".profile": "shell",
    ".zshrc": "shell",
    ".zshenv": "shell",
    ".zprofile": "shell",
    ".zlogin": "shell",
    ".zlogout": "shell",
    ".kshrc": "shell",
    "pkgbuild": "shell",
    ".xprofile": "shell",
    "bashrc": "shell",
    "zshrc": "shell",
    ".gitconfig": "ini",
    ".editorconfig": "ini",
    ".npmrc": "ini",
    ".inputrc": "ini",
    ".pylintrc": "ini",
    ".flake8": "ini",
    ".coveragerc": "ini",
    "sshd_config": "ini",
    "gemfile": "ruby",
    "rakefile": "ruby",
    "vagrantfile": "ruby",
    "brewfile": "ruby",
    "podfile": "ruby",
    "guardfile": "ruby",
}

PLAIN_FILENAMES = {
    "license",
    "license.txt",
    "copying",
    "copying.txt",
    "copyright.txt",
    "authors",
    "notice",
}

SKIP_TXT_FILENAMES = {
    "cmakelists.txt",
    "entry_points.txt",
    "top_level.txt",
    "sources.txt",
    "dependency_links.txt",
    "installed-files.txt",
    "requires.txt",
    "namespace_packages.txt",
    "requirements.txt",
    "constraints.txt",
}

EXTENSION_RULES = {
    "rs": "rust",
    "py": "python",
    "pyi": "python",
    "js": "javascript",
    "jsx": "javascript",
    "mjs": "javascript",
    "cjs": "javascript",
    "ts": "javascript",
    "tsx": "javascript",
    "go": "go",
    "c": "c",
    "h": "c",
    "cc": "c",
    "cpp": "c",
    "cxx": "c",
    "hpp": "c",
    "hh": "c",
    "hxx": "c",
    "cu": "c",
    "java": "java",
    "cs": "csharp",
    "swift": "swift",
    "kt": "kotlin",
    "kts": "kotlin",
    "rb": "ruby",
    "rake": "ruby",
    "gemspec": "ruby",
    "php": "php",
    "lua": "lua",
    "sql": "sql",
    "yml": "yaml",
    "yaml": "yaml",
    "toml": "toml",
    "md": "markdown",
    "markdown": "markdown",
    "mdx": "markdown",
    "sh": "shell",
    "bash": "shell",
    "zsh": "shell",
    "fish": "shell",
    "ksh": "shell",
    "json": "json",
    "jsonc": "json",
    "html": "html",
    "htm": "html",
    "xhtml": "html",
    "xml": "html",
    "svg": "html",
    "vue": "html",
    "css": "css",
    "scss": "css",
    "less": "css",
    "ini": "ini",
    "cfg": "ini",
    "service": "ini",
    "desktop": "ini",
    "conf": "ini",
    "mk": "make",
    "mak": "make",
    "dockerfile": "docker",
    "diff": "diff",
    "patch": "diff",
    "txt": "plain",
}

SHEBANG_RULES = {
    "sh": "shell",
    "bash": "shell",
    "zsh": "shell",
    "dash": "shell",
    "ksh": "shell",
    "fish": "shell",
    "ash": "shell",
    "mksh": "shell",
    "python": "python",
    "pypy": "python",
    "node": "javascript",
    "nodejs": "javascript",
    "deno": "javascript",
    "bun": "javascript",
    "ruby": "ruby",
    "php": "php",
    "lua": "lua",
    "luajit": "lua",
    "make": "make",
}

SKIP_DIR_NAMES = {
    ".git",
    ".hg",
    ".svn",
    "target",
    "node_modules",
    "__pycache__",
    ".fintax-data",
    ".blood",
    ".venv",
    "venv",
}

DEFAULT_LICENSE_BY_SOURCE = {
    "curated": "repo-curated",
    "system": "system-package",
    "cargo": "cargo-crate",
    "project": "local-project",
    "pygments": "pygments-bsd-2-clause",
    "oss_repo": "oss-permissive",
    "oss_git_diff": "oss-permissive",
    "extra": "external-source",
}

NON_DOCKER_PREFIX_EXTENSIONS = {
    "vim", "el", "lisp", "scm", "clj", "scala", "hs", "ml", "erl", "ex", "exs",
    "r", "jl", "pl", "pm", "tcl", "awk", "sed", "cmake", "nix", "zig", "nim",
    "dart", "groovy", "gradle", "sbt", "tf", "hcl", "rst", "tex", "adoc", "org",
    "man", "1", "2", "3", "4", "5", "6", "7", "8", "in", "am", "ac", "m4",
    "tmpl", "template", "j2", "jinja", "jinja2", "erb", "ejs", "hbs", "mustache",
    "twig", "dockerignore", "ignore", "bak", "orig", "lock", "log", "swp", "swo",
}

OSS_REPOS = [
    {
        "name": "pygments",
        "url": "https://github.com/pygments/pygments.git",
        "spdx": "BSD-2-Clause",
        "depth": 1,
        "sparse": ["tests/examplefiles", "tests/snippets"],
        "mode": "pygments",
    },
    # Go
    {"name": "cobra", "url": "https://github.com/spf13/cobra.git", "spdx": "Apache-2.0", "depth": 50, "diff_commits": 50},
    {"name": "gin", "url": "https://github.com/gin-gonic/gin.git", "spdx": "MIT", "depth": 50, "diff_commits": 50},
    {"name": "cli", "url": "https://github.com/cli/cli.git", "spdx": "MIT", "depth": 1, "sparse": ["pkg", "internal", "git"]},
    # Java
    {"name": "gson", "url": "https://github.com/google/gson.git", "spdx": "Apache-2.0", "depth": 50, "diff_commits": 50},
    {"name": "commons-lang", "url": "https://github.com/apache/commons-lang.git", "spdx": "Apache-2.0", "depth": 50, "diff_commits": 50},
    # C#
    {"name": "newtonsoft-json", "url": "https://github.com/JamesNK/Newtonsoft.Json.git", "spdx": "MIT", "depth": 50, "diff_commits": 50},
    {"name": "dapper", "url": "https://github.com/DapperLib/Dapper.git", "spdx": "Apache-2.0", "depth": 50, "diff_commits": 50},
    # Swift
    {"name": "swift-argument-parser", "url": "https://github.com/apple/swift-argument-parser.git", "spdx": "Apache-2.0", "depth": 50, "diff_commits": 50},
    {"name": "alamofire", "url": "https://github.com/Alamofire/Alamofire.git", "spdx": "MIT", "depth": 50, "diff_commits": 50},
    {"name": "vapor", "url": "https://github.com/vapor/vapor.git", "spdx": "MIT", "depth": 50, "diff_commits": 50},
    # Kotlin
    {"name": "okio", "url": "https://github.com/square/okio.git", "spdx": "Apache-2.0", "depth": 50, "diff_commits": 50},
    {"name": "koin", "url": "https://github.com/InsertKoinIO/koin.git", "spdx": "Apache-2.0", "depth": 50, "diff_commits": 50},
    # PHP
    {"name": "monolog", "url": "https://github.com/Seldaek/monolog.git", "spdx": "MIT", "depth": 50, "diff_commits": 50},
    {"name": "guzzle", "url": "https://github.com/guzzle/guzzle.git", "spdx": "MIT", "depth": 50, "diff_commits": 50},
    {"name": "php-parser", "url": "https://github.com/nikic/PHP-Parser.git", "spdx": "BSD-3-Clause", "depth": 50, "diff_commits": 50},
    # SQL
    {"name": "sqlfluff", "url": "https://github.com/sqlfluff/sqlfluff.git", "spdx": "MIT", "depth": 1, "sparse": ["test/fixtures/dialects"]},
    {"name": "chinook", "url": "https://github.com/lerocha/chinook-database.git", "spdx": "MIT", "depth": 1, "sparse": ["ChinookDatabase/DataSources"]},
    # TypeScript / TSX / .d.ts (javascript)
    {"name": "zod", "url": "https://github.com/colinhacks/zod.git", "spdx": "MIT", "depth": 50, "diff_commits": 50},
    {"name": "zustand", "url": "https://github.com/pmndrs/zustand.git", "spdx": "MIT", "depth": 50, "diff_commits": 50},
    {"name": "preact", "url": "https://github.com/preactjs/preact.git", "spdx": "MIT", "depth": 50, "diff_commits": 50},
    # Modern C++17/20 (c)
    {"name": "nlohmann-json", "url": "https://github.com/nlohmann/json.git", "spdx": "MIT", "depth": 1, "sparse": ["include", "tests/src"]},
    {"name": "fmt", "url": "https://github.com/fmtlib/fmt.git", "spdx": "MIT", "depth": 50, "diff_commits": 50},
    # SVG (html) & CSS (css)
    {"name": "lucide", "url": "https://github.com/lucide-icons/lucide.git", "spdx": "ISC", "depth": 1, "sparse": ["icons"]},
    {"name": "pico", "url": "https://github.com/picocss/pico.git", "spdx": "MIT", "depth": 1},
    {"name": "bulma", "url": "https://github.com/jgthms/bulma.git", "spdx": "MIT", "depth": 1},
    {"name": "bootstrap", "url": "https://github.com/twbs/bootstrap.git", "spdx": "MIT", "depth": 1, "sparse": ["scss", "dist/css"]},
    # Dockerfiles (docker)
    {"name": "jessfraz-dockerfiles", "url": "https://github.com/jessfraz/dockerfiles.git", "spdx": "MIT", "depth": 1},
    {"name": "docker-python", "url": "https://github.com/docker-library/python.git", "spdx": "MIT", "depth": 1},
    {"name": "docker-golang", "url": "https://github.com/docker-library/golang.git", "spdx": "MIT", "depth": 1},
    {"name": "docker-postgres", "url": "https://github.com/docker-library/postgres.git", "spdx": "MIT", "depth": 1},
    {"name": "docker-ruby", "url": "https://github.com/docker-library/ruby.git", "spdx": "MIT", "depth": 1},
    {"name": "buildkit", "url": "https://github.com/moby/buildkit.git", "spdx": "Apache-2.0", "depth": 1},
    # Makefiles (make)
    {"name": "freebsd-mk", "url": "https://github.com/freebsd/freebsd-src.git", "spdx": "BSD-2-Clause", "depth": 1, "sparse": ["share/mk", "bin", "sbin", "usr.bin"]},
    {"name": "valkey", "url": "https://github.com/valkey-io/valkey.git", "spdx": "BSD-3-Clause", "depth": 1},
]


def looks_xml_or_html(data: bytes) -> bool:
    head = data[:512].lstrip().lower()
    return (
        head.startswith(b"<?xml")
        or head.startswith(b"<!doctype")
        or head.startswith(b"<html")
        or head.startswith(b"<svg")
        or head.startswith(b"<fontconfig")
        or head.startswith(b"<xml")
    )


def detect_shebang_rule(data: bytes) -> tuple[str, str] | None:
    if not data.startswith(b"#!"):
        return None
    newline = data.find(b"\n")
    first = data[: newline if newline != -1 else min(len(data), 256)]
    try:
        text = first[2:].decode("utf-8").strip()
    except UnicodeDecodeError:
        return None
    parts = text.split()
    if not parts:
        return None
    interp = os.path.basename(parts[0]).lower()
    if interp == "env":
        interp = ""
        for token in parts[1:]:
            if not token.startswith("-") and "=" not in token:
                interp = os.path.basename(token).lower()
                break
        if not interp:
            return None
    norm = interp
    if norm.startswith("python"):
        norm = "python"
    elif norm.startswith("pypy"):
        norm = "pypy"
    label = SHEBANG_RULES.get(norm)
    if label is None:
        return None
    return label, f"shebang:{interp}"


def classify_file(path: Path, data: bytes) -> tuple[str, str] | None:
    name = path.name.lower()
    if any(part.lower().endswith((".egg-info", ".dist-info")) for part in path.parts):
        return None
    if name in EXACT_FILENAME_RULES:
        return EXACT_FILENAME_RULES[name], f"filename:{name}"
    if name in PLAIN_FILENAMES:
        if looks_xml_or_html(data):
            return None
        return "plain", f"filename:{name}"
    if name in SKIP_TXT_FILENAMES or (name.startswith(("requirements", "constraints")) and name.endswith(".txt")):
        return None

    if "." in name and not name.startswith("."):
        ext = name.rsplit(".", 1)[1]
        if name.startswith(("dockerfile.", "containerfile.")) and ext in NON_DOCKER_PREFIX_EXTENSIONS:
            return None
        label = EXTENSION_RULES.get(ext)
        if label is not None:
            if label == "ini" and ext == "conf":
                if looks_xml_or_html(data):
                    return None
                if b"[" not in data[:4096] and b"=" not in data[:4096]:
                    return None
            if label == "plain" and ext == "txt":
                if looks_xml_or_html(data):
                    return None
            return label, f"ext:.{ext}"

    if name.startswith("dockerfile.") or name.startswith("containerfile."):
        return "docker", f"filename:{name}"

    if "." not in name:
        return detect_shebang_rule(data)
    return None


def validate_text_bytes(data: bytes) -> bool:
    if not data or len(data) > MAX_FILE_BYTES:
        return False
    if b"\x00" in data or not data.strip():
        return False
    try:
        data.decode("utf-8")
        return True
    except UnicodeDecodeError:
        return False


def read_validated_bytes(path: Path) -> bytes | None:
    try:
        st = path.lstat()
    except OSError:
        return None
    if not os.path.stat.S_ISREG(st.st_mode):
        return None
    if st.st_size == 0 or st.st_size > MAX_FILE_BYTES:
        return None
    try:
        data = path.read_bytes()
    except OSError:
        return None
    if not validate_text_bytes(data):
        return None
    return data


def read_pygments_snippet(path: Path) -> bytes | None:
    data = read_validated_bytes(path)
    if data is None:
        return None
    start = data.find(b"---input---")
    if start == -1:
        return None
    start += len(b"---input---")
    end = data.find(b"---tokens---", start)
    if end == -1:
        end = len(data)
    body = data[start:end].strip(b"\r\n")
    if not validate_text_bytes(body):
        return None
    return body


def extract_spdx_from_bytes(data: bytes) -> str | None:
    head = data[:2048].decode("utf-8", errors="ignore")
    marker = "SPDX-License-Identifier:"
    idx = head.find(marker)
    if idx == -1:
        return None
    rest = head[idx + len(marker) :].splitlines()[0].strip()
    rest = rest.rstrip("*/#>").strip()
    if rest:
        return f"spdx:{rest[:64]}"
    return None


class LicenseLocator:
    def __init__(self) -> None:
        self.dir_cache: dict[tuple[Path, Path], str | None] = {}

    def find_nearby(self, dirpath: Path, root: Path) -> str | None:
        key = (dirpath, root)
        if key in self.dir_cache:
            return self.dir_cache[key]
        cur = dirpath
        found: str | None = None
        while True:
            for candidate in ("LICENSE", "LICENSE.txt", "LICENSE.md", "COPYING", "COPYING.txt"):
                lic = cur / candidate
                if lic.is_file():
                    found = f"file:{candidate}"
                    break
            if found is not None or cur == root or cur.parent == cur:
                break
            cur = cur.parent
        self.dir_cache[key] = found
        return found

    def hint(self, source_type: str, path: Path, root: Path, data: bytes) -> str:
        spdx = extract_spdx_from_bytes(data)
        if spdx is not None:
            return spdx
        if source_type in ("cargo", "project", "extra"):
            nearby = self.find_nearby(path.parent, root)
            if nearby is not None:
                return nearby
        return DEFAULT_LICENSE_BY_SOURCE.get(source_type, "unknown")


def prefix_sha256(data: bytes) -> str:
    return hashlib.sha256(data[:MAX_SAMPLE_DEDUP]).hexdigest()


def load_fixture_hashes(fixtures_dir: Path) -> set[str]:
    hashes: set[str] = set()
    if not fixtures_dir.is_dir():
        return hashes
    for path in sorted(fixtures_dir.rglob("*")):
        if path.is_file():
            try:
                hashes.add(prefix_sha256(path.read_bytes()))
            except OSError:
                continue
    return hashes


def register_doc(
    label: str,
    data: bytes,
    source_type: str,
    source_origin: str,
    license_hint: str,
    label_rule: str,
    fixture_hashes: set[str],
    seen_prefix_hashes: set[str],
    stats: Counter,
    records_by_label: dict[str, list[dict]],
    repo_url: str = "",
    commit_sha: str = "",
) -> None:
    p_digest = prefix_sha256(data)
    if p_digest in fixture_hashes:
        stats["skipped_fixture_hash"] += 1
        return
    if p_digest in seen_prefix_hashes:
        stats["dedup_skipped"] += 1
        return
    seen_prefix_hashes.add(p_digest)
    rec = {
        "label": label,
        "data": data,
        "sha256": hashlib.sha256(data).hexdigest(),
        "prefix_sha256": p_digest,
        "bytes": len(data),
        "source_type": source_type,
        "source_origin": source_origin,
        "license_hint": license_hint,
        "label_rule": label_rule,
    }
    if repo_url:
        rec["repo_url"] = repo_url
    if commit_sha:
        rec["commit_sha"] = commit_sha
    records_by_label[label].append(rec)


def collect_curated(
    curated_dir: Path,
    fixture_hashes: set[str],
    seen_hashes: set[str],
    stats: Counter,
    records_by_label: dict[str, list[dict]],
) -> None:
    if not curated_dir.is_dir():
        return
    for label in LABELS:
        folder = curated_dir / label
        if not folder.is_dir():
            continue
        for path in sorted(folder.rglob("*")):
            if not path.is_file():
                continue
            data = read_validated_bytes(path)
            if data is None:
                stats["filtered_invalid"] += 1
                continue
            register_doc(
                label=label,
                data=data,
                source_type="curated",
                source_origin=str(path),
                license_hint=extract_spdx_from_bytes(data) or "repo-curated",
                label_rule="curated_dir",
                fixture_hashes=fixture_hashes,
                seen_prefix_hashes=seen_hashes,
                stats=stats,
                records_by_label=records_by_label,
            )


def collect_pygments(
    pygments_dir: Path,
    fixture_hashes: set[str],
    seen_hashes: set[str],
    stats: Counter,
    records_by_label: dict[str, list[dict]],
    repo_url: str = "",
    commit_sha: str = "",
    spdx: str = "BSD-2-Clause",
) -> None:
    if not pygments_dir.is_dir():
        return
    examples = pygments_dir / "tests" / "examplefiles"
    snippets_root = pygments_dir / "tests" / "snippets"
    license_hint = f"spdx:{spdx}" if repo_url else "pygments-bsd-2-clause"
    for label, aliases in PYGMENTS_ALIASES.items():
        for alias in aliases:
            folder = examples / alias
            if folder.is_dir():
                for path in sorted(folder.rglob("*")):
                    if not path.is_file() or path.name.endswith(".output"):
                        continue
                    data = read_validated_bytes(path)
                    if data is None:
                        stats["filtered_invalid"] += 1
                        continue
                    register_doc(
                        label=label,
                        data=data,
                        source_type="pygments",
                        source_origin=str(path),
                        license_hint=license_hint,
                        label_rule=f"pygments_example:{alias}",
                        fixture_hashes=fixture_hashes,
                        seen_prefix_hashes=seen_hashes,
                        stats=stats,
                        records_by_label=records_by_label,
                        repo_url=repo_url,
                        commit_sha=commit_sha,
                    )
            sdir = snippets_root / alias
            if sdir.is_dir():
                for path in sorted(sdir.rglob("*")):
                    if not path.is_file():
                        continue
                    data = read_pygments_snippet(path)
                    if data is None:
                        stats["filtered_invalid"] += 1
                        continue
                    register_doc(
                        label=label,
                        data=data,
                        source_type="pygments",
                        source_origin=str(path),
                        license_hint=license_hint,
                        label_rule=f"pygments_snippet:{alias}",
                        fixture_hashes=fixture_hashes,
                        seen_prefix_hashes=seen_hashes,
                        stats=stats,
                        records_by_label=records_by_label,
                        repo_url=repo_url,
                        commit_sha=commit_sha,
                    )


def collect_directory_root(
    root: Path,
    source_type: str,
    excluded_paths: set[Path],
    visited_dirs: set[tuple[int, int]],
    fixture_hashes: set[str],
    seen_hashes: set[str],
    license_locator: LicenseLocator,
    stats: Counter,
    records_by_label: dict[str, list[dict]],
    repo_url: str = "",
    commit_sha: str = "",
    spdx: str = "",
) -> None:
    if not root.is_dir():
        return
    resolved_root = root.resolve()
    for dirpath_str, dirnames, filenames in os.walk(resolved_root, followlinks=False):
        dirpath = Path(dirpath_str)
        try:
            st = dirpath.stat()
            dir_id = (st.st_dev, st.st_ino)
        except OSError:
            dirnames[:] = []
            continue
        if dir_id in visited_dirs:
            dirnames[:] = []
            continue
        visited_dirs.add(dir_id)

        kept_dirs = []
        for d in sorted(dirnames):
            if d in SKIP_DIR_NAMES:
                continue
            cand = (dirpath / d).resolve()
            if cand in excluded_paths:
                continue
            kept_dirs.append(d)
        dirnames[:] = kept_dirs

        for fn in sorted(filenames):
            fpath = dirpath / fn
            if fpath.resolve() in excluded_paths:
                continue
            data = read_validated_bytes(fpath)
            if data is None:
                stats["filtered_invalid"] += 1
                continue
            classified = classify_file(fpath, data)
            if classified is None:
                stats["unmatched_rule"] += 1
                continue
            label, rule = classified
            license_hint = f"spdx:{spdx}" if spdx else license_locator.hint(source_type, fpath, resolved_root, data)
            origin = str(fpath)
            if repo_url:
                try:
                    rel = fpath.relative_to(resolved_root)
                    origin = f"{repo_url}@{commit_sha}:{rel}"
                except ValueError:
                    origin = str(fpath)
            register_doc(
                label=label,
                data=data,
                source_type=source_type,
                source_origin=origin,
                license_hint=license_hint,
                label_rule=rule,
                fixture_hashes=fixture_hashes,
                seen_prefix_hashes=seen_hashes,
                stats=stats,
                records_by_label=records_by_label,
                repo_url=repo_url,
                commit_sha=commit_sha,
            )


def collect_oss_git_diffs(
    repo_dir: Path,
    repo_url: str,
    commit_sha: str,
    spdx: str,
    max_commits: int,
    fixture_hashes: set[str],
    seen_hashes: set[str],
    stats: Counter,
    records_by_label: dict[str, list[dict]],
) -> None:
    if not (repo_dir / ".git").exists() or max_commits <= 0:
        return
    marker = "===FINTAX_COMMIT:"
    cmd = [
        "git", "-C", str(repo_dir), "log",
        "-n", str(max_commits),
        "--no-merges", "--no-color",
        f"--format={marker}%H===",
        "-p",
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, check=True)
    except (subprocess.CalledProcessError, OSError):
        return
    raw = res.stdout
    chunks = raw.split(marker.encode("ascii"))
    for chunk in chunks:
        if not chunk:
            continue
        nl = chunk.find(b"===\n")
        if nl == -1:
            continue
        sha = chunk[:nl].decode("ascii", errors="ignore").strip()
        if len(sha) != 40:
            continue
        patch = chunk[nl + 4 :].lstrip(b"\r\n")
        if not patch or len(patch) < 120 or len(patch) > MAX_FILE_BYTES:
            continue
        if not (patch.startswith(b"diff --git ") or patch.startswith(b"--- ")):
            continue
        if patch.count(b"\n") < 6:
            continue
        if not validate_text_bytes(patch):
            stats["filtered_invalid"] += 1
            continue
        register_doc(
            label="diff",
            data=patch,
            source_type="oss_git_diff",
            source_origin=f"{repo_url}@{sha}",
            license_hint=f"spdx:{spdx}",
            label_rule="git_log_patch",
            fixture_hashes=fixture_hashes,
            seen_prefix_hashes=seen_hashes,
            stats=stats,
            records_by_label=records_by_label,
            repo_url=repo_url,
            commit_sha=sha,
        )


def git_head_sha(repo_dir: Path) -> str:
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        )
        return res.stdout.strip()
    except (subprocess.CalledProcessError, OSError):
        return ""


def fetch_oss_repos(raw_dir: Path) -> list[dict]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    fetched_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    sources = []
    for spec in OSS_REPOS:
        name = spec["name"]
        url = spec["url"]
        spdx = spec["spdx"]
        depth = int(spec.get("depth", 1))
        sparse = spec.get("sparse")
        dest = raw_dir / name
        meta_path = dest / ".oss_meta.json"
        if (dest / ".git").exists() and meta_path.is_file():
            sha = git_head_sha(dest)
            print(f"[fetch-oss] existing {name} ({sha[:12]})")
        else:
            if dest.exists():
                shutil.rmtree(dest)
            cmd = ["git", "clone", "--depth", str(depth)]
            if sparse:
                cmd += ["--filter=blob:none", "--sparse"]
            cmd += [url, str(dest)]
            print(f"[fetch-oss] cloning {name} from {url} (depth={depth})...")
            subprocess.run(cmd, check=True)
            if sparse:
                subprocess.run(
                    ["git", "-C", str(dest), "sparse-checkout", "set", *sparse],
                    check=True,
                )
            sha = git_head_sha(dest)
        meta = {
            "name": name,
            "url": url,
            "spdx": spdx,
            "commit_sha": sha,
            "depth": depth,
            "sparse": sparse or [],
            "mode": spec.get("mode", "repo"),
            "diff_commits": int(spec.get("diff_commits", 0)),
            "fetched_at": fetched_at,
        }
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        sources.append(meta)
    (raw_dir / "SOURCES.json").write_text(json.dumps(sources, indent=2) + "\n", encoding="utf-8")
    return sources


def stratified_pool_order(pool: list[dict], rng: random.Random) -> list[dict]:
    buckets: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for rec in pool:
        buckets[(rec["source_type"], rec["label_rule"])].append(rec)
    keys = sorted(buckets.keys())
    rng.shuffle(keys)
    for key in keys:
        buckets[key].sort(key=lambda r: (r["prefix_sha256"], r["sha256"], r["source_origin"]))
        rng.shuffle(buckets[key])
    ordered: list[dict] = []
    idx = 0
    while True:
        added = False
        for key in keys:
            group = buckets[key]
            if idx < len(group):
                ordered.append(group[idx])
                added = True
        if not added:
            break
        idx += 1
    return ordered


def split_class_docs(
    curated: list[dict],
    pool: list[dict],
    label: str,
    seed: int,
    max_train: int,
    max_val: int,
    max_blind: int,
) -> tuple[list[dict], list[dict], list[dict]]:
    curated_sorted = sorted(curated, key=lambda r: (r["prefix_sha256"], r["sha256"], r["source_origin"]))
    rng = random.Random(f"{seed}:{label}")
    rng.shuffle(curated_sorted)

    train_docs = curated_sorted[:max_train]
    if not pool:
        return train_docs, [], []

    rem_train_cap = max(0, max_train - len(train_docs))
    # Cap pool via stratified round-robin across (source_type, label_rule) so
    # dialect/source diversity is preserved when a single source dominates.
    ordered_pool = stratified_pool_order(pool, rng)
    target_pool_cap = rem_train_cap + max_val + max_blind
    pool_selected = ordered_pool[:target_pool_cap]
    rng.shuffle(pool_selected)

    n_pool = len(pool_selected)
    total_docs = len(train_docs) + n_pool
    if total_docs >= 3 and n_pool >= 2:
        if n_pool == 2 and len(train_docs) >= 1:
            n_val, n_blind = 1, 1
        elif n_pool == 2:
            n_val, n_blind = 0, 0
        else:
            n_val = min(max_val, max(1, int(round(n_pool * 0.15))))
            n_blind = min(max_blind, max(1, int(round(n_pool * 0.15))))
            while n_val + n_blind > n_pool - (1 if not train_docs else 0):
                if n_blind >= n_val and n_blind > 1:
                    n_blind -= 1
                elif n_val > 1:
                    n_val -= 1
                else:
                    break
    else:
        n_val, n_blind = 0, 0

    val_docs = pool_selected[:n_val]
    blind_docs = pool_selected[n_val : n_val + n_blind]
    train_pool = pool_selected[n_val + n_blind : n_val + n_blind + rem_train_cap]
    return train_docs + train_pool, val_docs, blind_docs


def clean_output(out_dir: Path) -> None:
    for name in ("train", "val", "blind"):
        target = out_dir / name
        if target.exists():
            shutil.rmtree(target)
    for name in ("PROVENANCE.jsonl", "MANIFEST.json"):
        target = out_dir / name
        if target.exists():
            target.unlink()


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Build deterministic train/val/blind corpus for fintax.")
    parser.add_argument("--out", default=str(repo_root / ".fintax-data"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--curated", default=str(repo_root / "training" / "curated"))
    parser.add_argument("--fixtures", default=str(repo_root / "tests" / "fixtures"))
    parser.add_argument("--pygments", default="")
    parser.add_argument("--extra-root", action="append", default=[])
    parser.add_argument("--fetch-oss", action="store_true", help="Shallow-clone permissive OSS repos into <out>/raw")
    parser.add_argument("--fetch-only", action="store_true", help="Only fetch OSS repos and exit")
    parser.add_argument("--max-train", type=int, default=2000)
    parser.add_argument("--max-val", type=int, default=150)
    parser.add_argument("--max-blind", type=int, default=150)
    args = parser.parse_args()

    out_dir = Path(args.out).resolve()
    raw_dir = out_dir / "raw"
    if args.fetch_oss:
        fetch_oss_repos(raw_dir)
        if args.fetch_only:
            return 0
    if args.clean:
        clean_output(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    curated_dir = Path(args.curated).resolve()
    fixtures_dir = Path(args.fixtures).resolve()
    excluded_paths = {out_dir, fixtures_dir, curated_dir}

    fixture_hashes = load_fixture_hashes(fixtures_dir)
    seen_hashes: set[str] = set()
    visited_dirs: set[tuple[int, int]] = set()
    stats: Counter = Counter()
    curated_by_label: dict[str, list[dict]] = defaultdict(list)
    pool_by_label: dict[str, list[dict]] = defaultdict(list)

    collect_curated(curated_dir, fixture_hashes, seen_hashes, stats, curated_by_label)

    roots_scanned: list[dict[str, str]] = [
        {"path": str(curated_dir), "source_type": "curated", "status": "scanned" if curated_dir.is_dir() else "missing"}
    ]

    if args.pygments:
        pyg_dir = Path(args.pygments).resolve()
        roots_scanned.append({
            "path": str(pyg_dir),
            "source_type": "pygments",
            "status": "scanned" if pyg_dir.is_dir() else "missing",
        })
        collect_pygments(pyg_dir, fixture_hashes, seen_hashes, stats, pool_by_label)

    if raw_dir.is_dir():
        locator = LicenseLocator()
        for spec in OSS_REPOS:
            rdir = raw_dir / spec["name"]
            if not rdir.is_dir():
                continue
            meta_path = rdir / ".oss_meta.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
            repo_url = meta.get("url", spec["url"])
            commit_sha = meta.get("commit_sha") or git_head_sha(rdir)
            spdx = meta.get("spdx", spec["spdx"])
            roots_scanned.append({
                "path": str(rdir),
                "source_type": "pygments" if spec.get("mode") == "pygments" else "oss_repo",
                "repo_url": repo_url,
                "commit_sha": commit_sha,
                "spdx": spdx,
                "status": "scanned",
            })
            if spec.get("mode") == "pygments":
                if not args.pygments:
                    collect_pygments(
                        rdir, fixture_hashes, seen_hashes, stats, pool_by_label,
                        repo_url=repo_url, commit_sha=commit_sha, spdx=spdx,
                    )
            else:
                collect_directory_root(
                    rdir,
                    "oss_repo",
                    excluded_paths,
                    visited_dirs,
                    fixture_hashes,
                    seen_hashes,
                    locator,
                    stats,
                    pool_by_label,
                    repo_url=repo_url,
                    commit_sha=commit_sha,
                    spdx=spdx,
                )
                diff_commits = int(spec.get("diff_commits", 0))
                if diff_commits > 0:
                    collect_oss_git_diffs(
                        rdir,
                        repo_url=repo_url,
                        commit_sha=commit_sha,
                        spdx=spdx,
                        max_commits=diff_commits,
                        fixture_hashes=fixture_hashes,
                        seen_hashes=seen_hashes,
                        stats=stats,
                        records_by_label=pool_by_label,
                    )

    default_roots = [
        (Path("/usr/include"), "system"),
        (Path("/usr/lib"), "system"),
        (Path("/usr/share"), "system"),
        (Path("/usr/share/doc"), "system"),
        (Path.home() / ".cargo" / "registry" / "src", "cargo"),
        (Path.home() / "Projects", "project"),
    ]
    for root_path, source_type in default_roots:
        exists = root_path.is_dir()
        roots_scanned.append({
            "path": str(root_path),
            "source_type": source_type,
            "status": "scanned" if exists else "missing",
        })
        if exists:
            collect_directory_root(
                root_path,
                source_type,
                excluded_paths,
                visited_dirs,
                fixture_hashes,
                seen_hashes,
                LicenseLocator(),
                stats,
                pool_by_label,
            )

    locator = LicenseLocator()
    for extra in args.extra_root:
        epath = Path(extra)
        exists = epath.is_dir()
        roots_scanned.append({
            "path": str(epath.resolve()) if exists else str(epath),
            "source_type": "extra",
            "status": "scanned" if exists else "missing",
        })
        if exists:
            collect_directory_root(
                epath,
                "extra",
                excluded_paths,
                visited_dirs,
                fixture_hashes,
                seen_hashes,
                locator,
                stats,
                pool_by_label,
            )

    collected_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    provenance_path = out_dir / "PROVENANCE.jsonl"
    split_counts: dict[str, dict[str, int]] = {
        "train": {},
        "val": {},
        "blind": {},
    }
    split_totals = Counter()
    all_hashes_by_split: dict[str, set[str]] = {"train": set(), "val": set(), "blind": set()}
    all_prefix_hashes_by_split: dict[str, set[str]] = {"train": set(), "val": set(), "blind": set()}

    with provenance_path.open("w", encoding="utf-8") as prov_handle:
        for label in LABELS:
            train_docs, val_docs, blind_docs = split_class_docs(
                curated_by_label[label],
                pool_by_label[label],
                label,
                args.seed,
                args.max_train,
                args.max_val,
                args.max_blind,
            )
            for split_name, docs in (("train", train_docs), ("val", val_docs), ("blind", blind_docs)):
                split_dir = out_dir / split_name / label
                split_dir.mkdir(parents=True, exist_ok=True)
                split_counts[split_name][label] = len(docs)
                split_totals[split_name] += len(docs)
                for idx, doc in enumerate(docs):
                    fname = f"{idx:05d}_{doc['prefix_sha256'][:12]}.sample"
                    dest = split_dir / fname
                    dest.write_bytes(doc["data"])
                    all_hashes_by_split[split_name].add(doc["sha256"])
                    all_prefix_hashes_by_split[split_name].add(doc["prefix_sha256"])
                    rel_sample_path = f"{split_name}/{label}/{fname}"
                    record = {
                        "sample_path": rel_sample_path,
                        "split": split_name,
                        "label": label,
                        "sha256": doc["sha256"],
                        "prefix_sha256": doc["prefix_sha256"],
                        "bytes": doc["bytes"],
                        "source_type": doc["source_type"],
                        "source_origin": doc["source_origin"],
                        "license_hint": doc["license_hint"],
                        "label_rule": doc["label_rule"],
                        "collected_at": collected_at,
                    }
                    if "repo_url" in doc:
                        record["repo_url"] = doc["repo_url"]
                    if "commit_sha" in doc:
                        record["commit_sha"] = doc["commit_sha"]
                    prov_handle.write(json.dumps(record) + "\n")

    assert not (all_hashes_by_split["train"] & all_hashes_by_split["val"])
    assert not (all_hashes_by_split["train"] & all_hashes_by_split["blind"])
    assert not (all_hashes_by_split["val"] & all_hashes_by_split["blind"])
    assert not (all_prefix_hashes_by_split["train"] & all_prefix_hashes_by_split["val"])
    assert not (all_prefix_hashes_by_split["train"] & all_prefix_hashes_by_split["blind"])
    assert not (all_prefix_hashes_by_split["val"] & all_prefix_hashes_by_split["blind"])

    manifest = {
        "created_at": collected_at,
        "seed": args.seed,
        "caps": {
            "max_train": args.max_train,
            "max_val": args.max_val,
            "max_blind": args.max_blind,
        },
        "roots_scanned": roots_scanned,
        "dedup_stats": {
            "fixture_hashes_excluded": len(fixture_hashes),
            "unique_hashes_accepted": len(seen_hashes),
            "dedup_skipped": stats["dedup_skipped"],
            "skipped_fixture_hash": stats["skipped_fixture_hash"],
            "filtered_invalid": stats["filtered_invalid"],
            "unmatched_rule": stats["unmatched_rule"],
        },
        "split_totals": dict(split_totals),
        "per_class": {
            label: {
                "train": split_counts["train"][label],
                "val": split_counts["val"][label],
                "blind": split_counts["blind"][label],
                "pool_available": len(curated_by_label[label]) + len(pool_by_label[label]),
            }
            for label in LABELS
        },
    }
    (out_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(
        f"Built corpus: train={split_totals['train']} val={split_totals['val']} "
        f"blind={split_totals['blind']} (unique={len(seen_hashes)}, dedup_skipped={stats['dedup_skipped']})"
    )
    for label in LABELS:
        c = manifest["per_class"][label]
        print(f"  {label:12s} train={c['train']:4d} val={c['val']:3d} blind={c['blind']:3d} (avail={c['pool_available']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
