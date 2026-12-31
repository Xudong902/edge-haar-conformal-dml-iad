import argparse
import csv
import hashlib
import os
import shutil
import zipfile
from datetime import datetime
from pathlib import Path

EXP_ROOT = Path(__file__).resolve().parent.parent
ARCHIVES_DIR = EXP_ROOT / "archives"
INDEX_CSV = ARCHIVES_DIR / "archives_index.csv"
SRC_DIR = EXP_ROOT / "src"

EXCLUDE_DIR_NAMES = {"__pycache__", ".git", ".pytest_cache", "data", "feature_cache"}
EXCLUDE_SUFFIXES = {".tmp", ".bak"}


def compute_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def should_skip(path: Path, max_file_mb: float) -> bool:
    if any(part in EXCLUDE_DIR_NAMES for part in path.parts):
        return True
    if path.suffix.lower() in EXCLUDE_SUFFIXES:
        return True
    if path.is_file() and path.stat().st_size > max_file_mb * 1024 * 1024:
        return True
    return False


def pack_experiment(run_dir: Path, note: str, max_file_mb: float = 100.0) -> Path:
    if not run_dir.exists():
        raise FileNotFoundError(f"Run directory does not exist: {run_dir}")

    ARCHIVES_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    zip_name = f"{run_dir.name}_{ts}.zip"
    zip_path = ARCHIVES_DIR / zip_name

    skipped = []
    file_count = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in sorted(run_dir.rglob("*")):
            if not p.is_file():
                continue
            if should_skip(p, max_file_mb):
                skipped.append(str(p.relative_to(run_dir)))
                continue
            arcname = Path(run_dir.name) / p.relative_to(run_dir)
            zf.write(p, arcname)
            file_count += 1

        if SRC_DIR.exists():
            for p in sorted(SRC_DIR.rglob("*")):
                if not p.is_file() or should_skip(p, max_file_mb):
                    continue
                arcname = Path("code_snapshot") / p.relative_to(SRC_DIR)
                zf.write(p, arcname)
                file_count += 1

    size_mb = zip_path.stat().st_size / (1024 * 1024)
    sha256 = compute_sha256(zip_path)

    write_header = not INDEX_CSV.exists()
    with INDEX_CSV.open("a", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["timestamp", "run_name", "zip_name", "size_mb", "files", "sha256", "note"])
        writer.writerow([ts, run_dir.name, zip_name, f"{size_mb:.2f}", file_count, sha256, note])

    print(f"Archived: {zip_path} ({size_mb:.2f} MB, {file_count} files)")
    if skipped:
        print(f"Skipped {len(skipped)} large/excluded files.")
    return zip_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Package an experiment run into ./archives")
    parser.add_argument("--exp", required=True, help="Path or folder name under ./runs/")
    parser.add_argument("--note", default="", help="Short note for archives_index.csv")
    parser.add_argument("--max-file-mb", type=float, default=100.0, help="Skip files larger than this MB limit")
    args = parser.parse_args()

    run_path = Path(args.exp)
    if not run_path.is_absolute():
        run_path = EXP_ROOT / "runs" / args.exp

    pack_experiment(run_path, args.note, args.max_file_mb)


if __name__ == "__main__":
    main()
