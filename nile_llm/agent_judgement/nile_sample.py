#!/usr/bin/env python3
"""
Step 1: 从系统输出中随机抽样 N 个"输出"作为 meta-evaluation 样本，并生成盲标注表。

样本单位 = 单个输出（一条意图 + 某个系统对它的 NILE 翻译）。
人工对每个输出打两个分：Fidelity（0-2）与 NoHallucination（0-2）→ N 个输出 × 2 个人工分数。

输入
  --system      重复使用：NAME=PATH，每个系统一个 jsonl，每行至少含 id / nl / gold / pred（字段名可改）
输出（在 --outdir 下）
  annotation_sheet.csv   盲标注表（人工填 fidelity / no_hallucination）
  sample_key.jsonl       完整信息（含系统名），judge 与分析脚本读取它
  retest_sheet.csv       重标表（--retest-n > 0 时生成；行序已重新打乱）

用法示例
  python nile_sample.py \
      --system zero_shot=out/preds_base0_llama3.1-8b_test_s42.jsonl \
      --system few_shot=out/preds_few_shot9_llama3.1-8b_test_s42.jsonl \
      --system icl=out/preds_icl9_llama3.1-8b_test_s42.jsonl \
      --system cl=out/preds_icl_cl9_llama3.1-8b_test_s42.jsonl \
      --system finetuned=out/preds_base0_llama31-nile-ft-q4_test_s42.jsonl \
      --n 50 --retest-n 20 --outdir results --seed 42
"""
import argparse
import collections
import csv
import json
import os
import random


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def read_ids(path):
    ids = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("{"):
                ids.add(str(json.loads(line)["id"]))
            else:
                ids.add(line)
    return ids


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", action="append", required=True, help="NAME=PATH，可重复")
    ap.add_argument("--group", action="append", default=[],
                    help="NAME=GROUP，可重复：给系统分组（如 zero_shot=prompted_llm, finetuned=finetuned），用于 LLM 偏好审计")
    ap.add_argument("--n", type=int, default=50, help="随机抽样数量")
    ap.add_argument("--exclude-ids", default=None, help="few-shot/ICL/CL 示例池的 id 列表，抽样时排除")
    ap.add_argument("--id-field", default="id")
    ap.add_argument("--intent-field", default="nl")
    ap.add_argument("--gold-field", default="gold")
    ap.add_argument("--out-field", default="pred")
    ap.add_argument("--syntax-field", default=None,
                    help="可选：系统输出文件里记录语法检查结果的字段（真/假）；指定后，语法未通过的输出不会被抽到")
    ap.add_argument("--retest-n", type=int, default=0)
    ap.add_argument("--hide-gold", action="store_true", help="标注表不显示 gold（judge 也要加 --no-gold）")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    os.makedirs(args.outdir, exist_ok=True)

    items = {}
    systems, syn_ok = {}, {}
    for spec in args.system:
        name, path = spec.split("=", 1)
        rows = read_jsonl(path)
        systems[name] = {}
        if args.syntax_field:
            syn_ok[name] = {}
        for r in rows:
            qid = str(r[args.id_field])
            systems[name][qid] = r[args.out_field]
            if args.syntax_field:
                syn_ok[name][qid] = bool(r.get(args.syntax_field))
            if qid not in items:
                items[qid] = {
                    "intent": r[args.intent_field],
                    "gold": r[args.gold_field],
                }

    names = list(systems)
    groups = dict(g.split("=", 1) for g in args.group)
    bad = set(groups) - set(names)
    if bad:
        raise SystemExit(f"--group 中的系统不存在: {bad}")
    excl = read_ids(args.exclude_ids) if args.exclude_ids else set()

    def allowed(s, qid):
        return qid in systems[s] and (not args.syntax_field or syn_ok[s].get(qid, False))

    eligible = []
    n_excl = n_none = 0
    for qid in items:
        if qid in excl:
            n_excl += 1
            continue
        if not any(allowed(s, qid) for s in names):
            n_none += 1
            continue
        eligible.append(qid)

    print(f"可用意图 {len(eligible)}（排除池 {n_excl}，无可用输出 {n_none}）")

    k = args.n
    if k > len(eligible):
        print(f"[警告] 请求抽样数 {k} > 可用数 {len(eligible)}，已截断为 {len(eligible)}")
        k = len(eligible)

    chosen = rng.sample(eligible, k)

    # 为每条意图选一个系统：贪心使各系统出场次数均衡，同次数时随机
    count = collections.Counter({s: 0 for s in names})
    rows = []
    for qid in chosen:
        cand = [s for s in names if allowed(s, qid)]
        rng.shuffle(cand)
        s = min(cand, key=lambda x: count[x])
        count[s] += 1
        r = items[qid]
        rows.append(dict(
            item_id=qid,
            intent=r["intent"],
            gold=r["gold"],
            system=s,
            group=groups.get(s, ""),
            output=systems[s][qid],
        ))

    print("各系统出场次数:", dict(count))

    with open(os.path.join(args.outdir, "sample_key.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    cols = ["item_id", "intent"] + ([] if args.hide_gold else ["gold"]) + [
        "output", "fidelity", "no_hallucination", "notes"]

    def write_sheet(path, sheet_rows):
        with open(path, "w", encoding="utf-8-sig", newline="") as f:  # utf-8-sig 便于 Excel 打开
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            for r in sheet_rows:
                w.writerow({**r, "fidelity": "", "no_hallucination": "", "notes": ""})

    write_sheet(os.path.join(args.outdir, "annotation_sheet.csv"), rows)
    if args.retest_n > 0:
        sub = rng.sample(rows, min(args.retest_n, len(rows)))
        write_sheet(os.path.join(args.outdir, "retest_sheet.csv"), sub)
        print(f"已生成重标表 {len(sub)} 行（建议间隔 7 天后再标）")
    print(f"完成：{len(rows)} 个输出（{2 * len(rows)} 个人工分数）→ {args.outdir}")


if __name__ == "__main__":
    main()