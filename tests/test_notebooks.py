"""
Tier 1: notebooks are well-formed and reference real scripts.

Checks:
  - every notebook in notebooks/ parses as valid JSON
  - every notebook has at least one markdown cell explaining what it does
  - every `python ../scripts/X.py` or `../bam_run.py` reference in any
    notebook resolves to a real file in the repo
"""
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


def main() -> int:
    failures = []
    notebook_dir = REPO_ROOT / "notebooks"

    notebooks = sorted(notebook_dir.glob("*.ipynb"))
    if not notebooks:
        failures.append(f"No notebooks found in {notebook_dir}")

    # Pattern for references in code cells: python ../bam_run.py or python ../scripts/X.py
    script_ref = re.compile(r"\.\.(/[a-z_0-9]+)+\.py")

    for nb_path in notebooks:
        try:
            d = json.loads(nb_path.read_text())
        except json.JSONDecodeError as e:
            failures.append(f"{nb_path.name}: invalid JSON: {e}")
            continue

        # Count cells of each type
        n_markdown = sum(1 for c in d["cells"] if c.get("cell_type") == "markdown")
        n_code = sum(1 for c in d["cells"] if c.get("cell_type") == "code")

        if n_markdown < 1:
            failures.append(f"{nb_path.name}: no markdown cells (should explain what it does)")

        # Check script references
        for cell in d["cells"]:
            src_blob = cell.get("source", "")
            if isinstance(src_blob, list):
                src_blob = "".join(src_blob)
            for match in script_ref.findall(src_blob):
                # The regex returns the LAST captured group; recompose the full path
                pass
            # Use finditer to get the full match string
            for m in script_ref.finditer(src_blob):
                ref = m.group(0)
                # ref is something like ../scripts/sweep_distillation.py
                # Resolve relative to notebooks/
                target = (notebook_dir / ref).resolve()
                if not target.exists():
                    failures.append(f"{nb_path.name}: references {ref} which doesn't exist (resolved to {target})")

        print(f"  OK   {nb_path.name}: {n_markdown} markdown + {n_code} code cells, valid JSON")

    print()
    if failures:
        for f in failures:
            print(f"  FAIL: {f}")
        print(f"\nFAIL: {len(failures)} notebook issues")
        return 1
    print(f"PASS: {len(notebooks)} notebooks valid + all script references resolve")
    return 0


if __name__ == "__main__":
    sys.exit(main())
