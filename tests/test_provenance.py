"""
Tier 1: provenance audit — every function/class in bam/ + models/ either
matches a canonical lift or is on the allow-list of known infrastructure.

Fails if someone adds new "invented" algorithm code without listing it
in INVENTED_ALLOWED.
"""
import ast
import hashlib
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


# These are the functions/classes that are LEGITIMATELY new (infrastructure,
# not algorithm). Anything else that's not a byte-faithful lift fails the test.
INVENTED_ALLOWED = {
    # bam/attack.py — THE unified class
    ("bam/attack.py", "BAM"),
    ("bam/attack.py", "BAMResult"),
    # bam/datasets.py — registry
    ("bam/datasets.py", "DatasetConfig"),
    ("bam/datasets.py", "get_dataset"),
    ("bam/datasets.py", "list_datasets"),
    # bam/defenses.py — wrapper API (algorithm itself is lifted)
    ("bam/defenses.py", "train_defensive_distillation"),
    ("bam/defenses.py", "train_gradient_regularization"),
    ("bam/defenses.py", "ConfidenceMaskedVictim"),
    # bam/enhancements/class_balance.py — back-compat alias
    ("bam/enhancements/class_balance.py", "multi_stage_select"),
    # bam/loaders.py — image-loader factory (no canonical equivalent)
    ("bam/loaders.py", "make_loader_for_dataset"),
    ("bam/loaders.py", "parallel_load_images"),
    # bam/storage.py — free-function form of a legacy method
    ("bam/storage.py", "find_last_completed_generation"),
    # models/registry.py — model factory for --dataset dispatch
    ("models/registry.py", "build_victim"),
    ("models/registry.py", "build_surrogate"),
}


def main() -> int:
    # Build hashes of every function/class in the canonical sources
    SOURCES = [
        REPO_ROOT / "scripts" / "legacy",
        Path("/home/benchayi/bam_reproducibility"),
    ]
    source_hashes = {}
    for root in SOURCES:
        if not root.exists():
            continue
        for f in root.rglob("*.py"):
            if "__pycache__" in str(f):
                continue
            try:
                src = f.read_text()
                tree = ast.parse(src)
                lines = src.splitlines()
                for node in ast.walk(tree):
                    if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                        body = "\n".join(lines[node.lineno-1:node.end_lineno])
                        h = hashlib.md5(body.encode()).hexdigest()[:8]
                        source_hashes.setdefault((node.name, h), str(f))
            except Exception:
                pass

    lifted = 0
    unexpected_invented = []
    expected_invented = 0
    total = 0

    for d in [REPO_ROOT / "bam", REPO_ROOT / "models"]:
        for f in sorted(d.rglob("*.py")):
            if "__pycache__" in str(f) or f.name == "__init__.py":
                continue
            try:
                src = f.read_text()
                tree = ast.parse(src)
                lines = src.splitlines()
            except Exception:
                continue
            rel_path = str(f.relative_to(REPO_ROOT))
            for node in ast.iter_child_nodes(tree):
                if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                    if node.name.startswith('_') and not node.name.startswith('__'):
                        continue
                    total += 1
                    body = "\n".join(lines[node.lineno-1:node.end_lineno])
                    h = hashlib.md5(body.encode()).hexdigest()[:8]
                    if (node.name, h) in source_hashes:
                        lifted += 1
                    elif (rel_path, node.name) in INVENTED_ALLOWED:
                        expected_invented += 1
                    else:
                        unexpected_invented.append((rel_path, node.name, h))

    print(f"  Byte-faithful lifts:        {lifted}/{total} ({100*lifted//total}%)")
    print(f"  Allow-listed infrastructure: {expected_invented}")
    print(f"  Unexpected invented:         {len(unexpected_invented)}")

    if unexpected_invented:
        print()
        print("UNEXPECTED invented functions (algorithm code not lifted from canonical source):")
        for rel_path, name, h in unexpected_invented:
            print(f"  {rel_path}::{name}  (hash {h})")
        print()
        print("Either:")
        print("  (a) Lift the canonical version from scripts/legacy/ or bam_reproducibility/")
        print("  (b) Add to INVENTED_ALLOWED in tests/test_provenance.py if it's genuinely new infra")
        return 1

    print()
    print(f"PASS: all unexpected-invented checks pass")
    print(f"      ({lifted} canonical lifts + {expected_invented} allow-listed infra = {total} total)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
