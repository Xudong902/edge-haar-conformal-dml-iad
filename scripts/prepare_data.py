import argparse
import sys
from pathlib import Path

EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_ROOT / "src"))

from datasets import MVTEC_CATEGORIES, load_kolektorsdd2, load_mvtec_category


def verify_datasets(data_root: Path) -> None:
    mvtec_dir = data_root / "mvtec_ad"
    ksdd2_dir = data_root / "kolektorsdd2"

    print(f"Checking data root: {data_root}")
    if mvtec_dir.exists():
        found = []
        for cat in MVTEC_CATEGORIES:
            try:
                sp = load_mvtec_category(mvtec_dir, cat)
                found.append(cat)
                print(
                    f"  [MVTec] {cat:12s} -> train={len(sp['train'])}, val={len(sp['val'])}, "
                    f"cal={len(sp['cal'])}, test={len(sp['test'])}"
                )
            except FileNotFoundError:
                print(f"  [MVTec] {cat:12s} -> MISSING")
        print(f"MVTec categories present: {len(found)}/15")
    else:
        print(f"[MISSING] MVTec AD not found at {mvtec_dir}")
        print("  Place extracted MVTec AD categories (bottle..zipper) under ./data/mvtec_ad/")

    if ksdd2_dir.exists():
        try:
            sp = load_kolektorsdd2(ksdd2_dir, strict_count_check=True)
            print(
                f"  [KSDD2] VERIFIED -> train={len(sp['train'])}, val={len(sp['val'])}, "
                f"cal={len(sp['cal'])}, test={len(sp['test'])}"
            )
        except Exception as exc:
            print(f"  [KSDD2] Warning: {exc}")
    else:
        print(f"[MISSING] KolektorSDD2 not found at {ksdd2_dir}")
        print("  Place extracted KolektorSDD2 (train/, test/) under ./data/kolektorsdd2/")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify local benchmark datasets under ./data")
    parser.add_argument("--data-root", type=Path, default=EXP_ROOT / "data")
    args = parser.parse_args()
    verify_datasets(args.data_root)


if __name__ == "__main__":
    main()
