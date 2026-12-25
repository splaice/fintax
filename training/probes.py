#!/usr/bin/env python3
"""Reproducible empirical probe suite for fintax edge cases."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path


def run_fintax(binary: str, target: str) -> dict:
    cmd = [binary, "--content-only", "--json", "--top", "25", target]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(res.stdout)


def build_probes(repo_root: Path) -> list[dict]:
    japanese_prose = (
        "今朝の東京はよく晴れていて、駅へ向かう通りには涼しい風が吹いていた。"
        "パン屋の前では焼きたての香りが広がり、通勤客が足早に通り過ぎていく。"
        "川沿いの並木道では鳥の声が聞こえ、昨日の雨で洗われた葉が朝日を受けて静かに光っていた。"
        "週末の予定を思い浮かべながら、いつもの電車に乗り込んだ。"
    )
    assert len(japanese_prose.encode("utf-8")) >= 330

    return [
        {
            "id": "curated_cpp_sample2",
            "description": "Curated C++ sample2.sample",
            "expected": "c",
            "file": str(repo_root / "training" / "curated" / "c" / "sample2.sample"),
        },
        {
            "id": "short_python_return_out",
            "description": "5-line Python function ending with return out",
            "expected": "python",
            "content": (
                "def normalize(items):\n"
                "    out = []\n"
                "    for item in items:\n"
                "        out.append(item.strip())\n"
                "    return out\n"
            ),
        },
        {
            "id": "typescript_interface",
            "description": "TypeScript interface declaration",
            "expected": "javascript",
            "content": (
                "export interface UserProfile {\n"
                "    id: string;\n"
                "    displayName: string;\n"
                "    roles: readonly string[];\n"
                "    active: boolean;\n"
                "}\n"
            ),
        },
        {
            "id": "react_tsx",
            "description": "React TSX component",
            "expected": "javascript",
            "content": (
                "import React from \"react\";\n\n"
                "export function Badge({ label }: { label: string }) {\n"
                "    return <span className=\"badge\">{label}</span>;\n"
                "}\n"
            ),
        },
        {
            "id": "svg_with_xml_decl",
            "description": "SVG document starting with <?xml declaration",
            "expected": "html",
            "content": (
                "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
                "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 100 100\">\n"
                "  <circle cx=\"50\" cy=\"50\" r=\"40\" fill=\"#336699\" />\n"
                "</svg>\n"
            ),
        },
        {
            "id": "ini_shift_h",
            "description": "INI key-value config with shift=h",
            "expected": "ini",
            "content": (
                "[keys]\n"
                "shift=h\n"
                "up=k\n"
                "down=j\n"
            ),
        },
        {
            "id": "bash_filetype_json",
            "description": "Bash script assigning FILETYPE=json (no shebang)",
            "expected": "shell",
            "content": (
                "FILETYPE=json\n"
                "if [ -f \"$1\" ]; then\n"
                "    echo \"Reading $1 as $FILETYPE\"\n"
                "fi\n"
            ),
        },
        {
            "id": "cpp_std_vector_style",
            "description": "C++ function using std::vector<Style> without #include",
            "expected": "c",
            "content": (
                "namespace ui {\n"
                "std::vector<Style> build_styles(const std::string& theme) {\n"
                "    std::vector<Style> result;\n"
                "    return result;\n"
                "}\n"
                "}\n"
            ),
        },
        {
            "id": "markdown_inline_script_tag",
            "description": "Markdown prose mentioning `<script>` in inline backticks",
            "expected": "markdown",
            "content": (
                "# Escaping HTML tags\n\n"
                "Never insert an unescaped `<script>` element directly into output.\n"
                "Always sanitize `<script>` before rendering.\n"
            ),
        },
        {
            "id": "markdown_fence_no_blank_line",
            "description": "Markdown fenced code block immediately after prose without blank line",
            "expected": "markdown",
            "content": (
                "Example configuration:\n"
                "```rust\n"
                "fn main() {\n"
                "    println!(\"hello\");\n"
                "}\n"
                "```\n"
            ),
        },
        {
            "id": "japanese_utf8_prose",
            "description": "330+ byte Japanese UTF-8 prose",
            "expected": "plain",
            "content": japanese_prose + "\n",
            "check_alternatives_ordered": True,
        },
        {
            "id": "empty_dev_null_alternatives",
            "description": "Empty input /dev/null should have plain first in alternatives matching language",
            "expected": "plain",
            "file": "/dev/null",
            "check_alternatives_ordered": True,
        },
    ]


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Run fintax empirical probes.")
    parser.add_argument("--bin", default=str(repo_root / "target" / "blood" / "fintax"))
    parser.add_argument("--json-out", default="")
    args = parser.parse_args()

    probes = build_probes(repo_root)
    results = []
    passed = 0

    with tempfile.TemporaryDirectory(prefix="fintax-probes-") as tmpdir:
        tmp = Path(tmpdir)
        for probe in probes:
            target = probe.get("file")
            if target is None:
                p = tmp / f"{probe['id']}.sample"
                p.write_text(probe["content"], encoding="utf-8")
                target = str(p)
            data = run_fintax(args.bin, target)
            alts = data.get("alternatives", [])
            top_alt = alts[0]["language"] if alts else None
            lang_ok = data["language"] == probe["expected"]
            alt_ok = True
            if probe.get("check_alternatives_ordered"):
                confs = [float(a["confidence"]) for a in alts]
                alt_ok = (top_alt == data["language"]) and (confs == sorted(confs, reverse=True))
            ok = lang_ok and alt_ok
            if ok:
                passed += 1
            results.append({
                "id": probe["id"],
                "description": probe["description"],
                "expected": probe["expected"],
                "predicted": data["language"],
                "confidence": data["confidence"],
                "content_confidence": data.get("content_confidence"),
                "sufficient_content": data.get("sufficient_content"),
                "top_alternative": top_alt,
                "top_alternatives": alts[:3],
                "passed": ok,
                "lang_ok": lang_ok,
                "alt_ok": alt_ok,
            })

    summary = {
        "total": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "results": results,
    }
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"probes: {passed}/{len(results)} passed")
    for r in results:
        status = "PASS" if r["passed"] else "FAIL"
        print(
            f"  [{status}] {r['id']:30s} expected={r['expected']:10s} "
            f"got={r['predicted']:10s} conf={r['confidence']:.4f} top_alt={r['top_alternative']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
