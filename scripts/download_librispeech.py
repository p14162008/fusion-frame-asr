"""Download and extract a LibriSpeech subset.

Usage:
    python scripts/download_librispeech.py --subset train-clean-100
    python scripts/download_librispeech.py --subset dev-clean --out ./data
"""
import argparse
import os
import sys
import tarfile
import urllib.request

SUBSETS = {
    "dev-clean":        "https://www.openslr.org/resources/12/dev-clean.tar.gz",
    "dev-other":        "https://www.openslr.org/resources/12/dev-other.tar.gz",
    "test-clean":       "https://www.openslr.org/resources/12/test-clean.tar.gz",
    "test-other":       "https://www.openslr.org/resources/12/test-other.tar.gz",
    "train-clean-100":  "https://www.openslr.org/resources/12/train-clean-100.tar.gz",
    "train-clean-360":  "https://www.openslr.org/resources/12/train-clean-360.tar.gz",
    "train-other-500":  "https://www.openslr.org/resources/12/train-other-500.tar.gz",
}


def _report(block_num, block_size, total_size):
    downloaded = block_num * block_size
    if total_size > 0:
        pct = min(100.0, downloaded * 100.0 / total_size)
        sys.stdout.write(
            f"\r  {downloaded / 1e6:8.1f} MB / {total_size / 1e6:8.1f} MB  ({pct:5.1f}%)"
        )
        sys.stdout.flush()


def download_and_extract(subset: str, out_dir: str) -> None:
    if subset not in SUBSETS:
        raise SystemExit(f"Unknown subset '{subset}'. Choose from: {', '.join(SUBSETS)}")

    url = SUBSETS[subset]
    os.makedirs(out_dir, exist_ok=True)
    tar_path = os.path.join(out_dir, f"{subset}.tar.gz")

    if not os.path.exists(tar_path):
        print(f"Downloading {subset} from {url}")
        urllib.request.urlretrieve(url, tar_path, reporthook=_report)
        print()
    else:
        print(f"Archive already present: {tar_path}")

    print(f"Extracting to {out_dir} ...")
    with tarfile.open(tar_path, "r:gz") as tar:
        tar.extractall(out_dir)
    print(f"Done. Files extracted under {os.path.join(out_dir, 'LibriSpeech', subset)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download a LibriSpeech subset.")
    parser.add_argument(
        "--subset",
        required=True,
        choices=list(SUBSETS),
        help="LibriSpeech subset to download.",
    )
    parser.add_argument(
        "--out",
        default=".",
        help="Output directory (default: current working directory).",
    )
    args = parser.parse_args()
    download_and_extract(args.subset, args.out)


if __name__ == "__main__":
    main()
