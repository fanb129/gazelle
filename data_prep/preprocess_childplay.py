"""Prepare the downloaded ChildPlay test clips; no model or GPU is loaded."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cscwd_router.code.data_prep.childplay import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("/newhome/fb/dataset/ChildPlay"))
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    cache = args.cache_root or args.data_root / "processed/test_zero_shot_v1"
    result = prepare(args.data_root, cache, resume=args.resume, audit_only=args.audit_only)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
