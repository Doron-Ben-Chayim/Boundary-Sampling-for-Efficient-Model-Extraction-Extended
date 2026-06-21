"""
Fetch the pretrained victim + surrogate checkpoints needed for paper
reproduction.

This is a thin wrapper around wget/curl. It expects the artifacts to be
hosted as a single tarball on Zenodo (or any URL the user provides).

Usage::

    # Default: fetch from Zenodo (URL to be filled in by the maintainer)
    python scripts/download_artifacts.py --bundle victims

    # Custom URL (e.g. a Drive link the maintainer shares)
    python scripts/download_artifacts.py --bundle victims --url https://example.com/bam_victims.tar.gz

    # Download to a specific directory (default: config.CHECKPOINTS_ROOT)
    python scripts/download_artifacts.py --bundle surrogates --output_dir ~/bam_checkpoints

After downloading + unpacking, you can verify the checkpoints exist with:
    python tests/test_paper_match.py

The actual hosting URL is intentionally left empty in this scaffold — the
maintainer should fill it in after uploading to Zenodo.
"""
import argparse
import hashlib
import os
import sys
import subprocess
import tarfile
from pathlib import Path


# Filled in by the maintainer after uploading to Zenodo / HuggingFace.
# Format: {bundle_name: (url, expected_sha256_or_None)}
BUNDLES = {
    "victims": (
        # "https://zenodo.org/records/PLACEHOLDER/files/bam_victims.tar.gz",
        None,  # MAINTAINER: fill in when ready
        None,  # SHA256: optional integrity check
    ),
    "surrogates": (
        None,
        None,
    ),
    "cifar10_generations_sample": (
        # Optional: a small (~10 GB) example of BAM-generated query data
        None,
        None,
    ),
}


def fetch(url: str, out_path: Path, expected_sha256: str = None) -> bool:
    """Download with wget, verify checksum if provided. Returns True on success."""
    print(f"  Fetching {url} → {out_path}")
    rc = subprocess.run(["wget", "-c", "-O", str(out_path), url]).returncode
    if rc != 0:
        return False
    if expected_sha256:
        h = hashlib.sha256()
        with out_path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        actual = h.hexdigest()
        if actual != expected_sha256:
            print(f"  CHECKSUM MISMATCH:\n    expected {expected_sha256}\n    got      {actual}")
            return False
        print(f"  checksum verified")
    return True


def extract(tar_path: Path, dest: Path) -> None:
    print(f"  Extracting {tar_path} → {dest}")
    with tarfile.open(tar_path, "r:*") as tf:
        tf.extractall(dest)


def main():
    p = argparse.ArgumentParser(
        description="Download BAM paper artifacts (victims, surrogates, or sample generations)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--bundle", choices=list(BUNDLES.keys()), required=True,
                   help="Which bundle to download")
    p.add_argument("--url", default=None,
                   help="Override the default Zenodo URL")
    p.add_argument("--output_dir", type=Path, default=None,
                   help="Where to extract the bundle (default: derived from config.py)")
    p.add_argument("--keep_archive", action="store_true",
                   help="Don't delete the .tar.gz after extracting")
    args = p.parse_args()

    # Default output dir = repo's config.CHECKPOINTS_ROOT
    if args.output_dir is None:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        import config
        args.output_dir = config.CHECKPOINTS_ROOT
        args.output_dir.mkdir(parents=True, exist_ok=True)

    url, expected_sha = BUNDLES[args.bundle]
    if args.url:
        url = args.url

    if url is None:
        print(f"ERROR: No hosting URL configured for bundle {args.bundle!r}.")
        print(f"")
        print(f"This is intentional in the scaffold — the maintainer needs to:")
        print(f"  1. Upload the bundle to Zenodo (or wherever)")
        print(f"  2. Fill in the URL in scripts/download_artifacts.py::BUNDLES")
        print(f"")
        print(f"For now, pass --url <URL> to point at a custom location.")
        print(f"Or just copy the checkpoints manually to {args.output_dir}/")
        return 1

    tar_path = args.output_dir / f"{args.bundle}.tar.gz"
    if not fetch(url, tar_path, expected_sha):
        print(f"FAIL: could not download bundle")
        return 1

    extract(tar_path, args.output_dir)
    if not args.keep_archive:
        tar_path.unlink()

    print(f"\nDONE: {args.bundle} extracted to {args.output_dir}")
    print(f"\nVerify with: python tests/test_paper_match.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
