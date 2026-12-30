"""JSONファイル(本のリスト)の並び順をランダムにシャッフルして上書きする。

    python shuffle_json.py "master_2go copy.json"
    python shuffle_json.py "master_2go copy.json" --seed 42   # 同じ順番を再現したいとき
元の順番はファイル名に .bak を付けて保存する(--no-backup で無効)。
"""
import argparse
import json
import random
import re
import shutil
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--no-backup", action="store_true")
    args = ap.parse_args()

    path = Path(args.file)
    text = path.read_text(encoding="utf-8")
    text = re.sub(r",(\s*[\]}])", lambda m: m.group(1), text)  # 末尾カンマを許容
    books = json.loads(text)
    random.Random(args.seed).shuffle(books)
    if not args.no_backup:
        shutil.copy(path, path.with_suffix(path.suffix + ".bak"))
    path.write_text(json.dumps(books, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(books)}件をシャッフルしました: {path}")


if __name__ == "__main__":
    main()
