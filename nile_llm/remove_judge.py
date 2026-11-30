# -*- coding: utf-8 -*-
"""
删除 jsonl 文件中每一行的 judge 字段。

用法:
  python remove_judge.py eval_xxx.jsonl
  python remove_judge.py "eval_*.jsonl"

原地修改，原文件备份为 <文件名>.bak（已有备份不会被覆盖）。
"""
import glob
import json
import os
import shutil
import sys


def remove_judge(path):
    rows, removed = [], 0
    # 先完整读取并解析，任何一行出错都不会改动原文件
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if "judge" in row:
                del row["judge"]
                removed += 1
            rows.append(row)

    if removed == 0:
        print(f"{path}: 没有 judge 字段，未修改")
        return

    bak = path + ".bak"
    if not os.path.exists(bak):
        shutil.copy2(path, bak)

    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)
    print(f"{path}: 共 {len(rows)} 条，删除了 {removed} 个 judge 字段")


def main():
    if len(sys.argv) < 2:
        sys.exit("用法: python remove_judge.py <文件或通配符> ...")
    files = sorted({f for pat in sys.argv[1:] for f in glob.glob(pat)})
    if not files:
        sys.exit("没有找到匹配的文件")
    for path in files:
        remove_judge(path)


if __name__ == "__main__":
    main()
