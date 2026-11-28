#!/usr/bin/env python3
"""
Step 3: judge 与人工标注的元评估（50 个输出，每个输出两个维度：Fidelity、NoHallucination）。

报告顺序
  1. 主结果（答辩委员会的要求）：同一批 50 个输出，人工 vs judge 有多少分歧
       - 逐维度的分歧率（带 Wilson 95% CI），以及"任一维度不同"的输出占比
       - 旁边是人工 test-retest 的参照；可选 --target-agreement 作为"是否扩大人工标注集"的判断辅助
  2. 各维度细节：agreement（全部 / 仅人工判有缺陷的输出）、Cohen's κ、加权 κ（QWK）、混淆矩阵、按类别与系统拆分
  3. 相关性（G-Eval）：Spearman / Pearson / Kendall τ-b（含平局率）、系统级均分
  4. LLM 偏好审计（G-Eval §4）：按系统组比较 judge 与人类均分
  5. judge 之间的配对比较（配对 bootstrap + McNemar）；人工 test-retest
  6. 分歧明细 disagreements_<judge>.csv

说明
  - 样本是单个输出，没有 A/B 配对，所以没有 MT-bench 论文里的 S1/S2（含/不含平局）。
    对应的两个口径是：agreement（全部输出）与 agreement（仅人工判有缺陷的输出），
    后者用来避免"大多数输出本来就满分"造成的虚高。这是对应关系的类比，不是论文原指标。
  - Kendall τ 在大量平局时会虚高（G-Eval 论文 Table 1 注释），主看 Spearman，不要与论文数值直接比较。

示例
  python analyze_agreement.py --sheet eval/main/annotation_sheet_filled.csv --key eval/main/sample_key.jsonl \
      --judge J2_agent=eval/main/judgment_agent_<MODEL>.jsonl --judge J1_llm=eval/main/judgment_llm_<MODEL>.jsonl \
      --retest eval/main/retest_sheet_filled.csv --target-agreement 0.7 --outdir eval/main/results
"""
import argparse
import collections
import csv
import itertools
import json
import os

import numpy as np
from scipy import stats

from nile_criteria import derive_overall

DIMS = ["fidelity", "hallucination"]
ALL = DIMS + ["combined"]
NAME = {"fidelity": "Fidelity", "hallucination": "NoHallucination", "combined": "综合分(Fid+NoHal)"}
COL = {"fidelity": "fidelity", "hallucination": "no_hallucination"}


# ---------------------------------------------------------------- 基础统计
def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def kappa3(h, j):
    n = len(h)
    if n == 0:
        return float("nan")
    conf = np.bincount(h * 3 + j, minlength=9).reshape(3, 3)
    po = np.trace(conf) / n
    pe = (conf.sum(1) * conf.sum(0)).sum() / n**2
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def qwk3(h, j):
    O = np.bincount(h * 3 + j, minlength=9).reshape(3, 3).astype(float)
    W = np.array([[(a - b) ** 2 for b in range(3)] for a in range(3)]) / 4.0
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return float(1 - (W * O).sum() / (W * E).sum()) if (W * E).sum() else float("nan")


def tie_frac(x):
    """随机取两个输出，分数相同的概率。"""
    x = np.asarray(x)
    n = len(x)
    if n < 2:
        return float("nan")
    _, c = np.unique(x, return_counts=True)
    return float((c * (c - 1) / 2).sum() / (n * (n - 1) / 2))


def corr(h, j):
    h, j = np.asarray(h, float), np.asarray(j, float)
    if len(h) < 3 or np.std(h) == 0 or np.std(j) == 0:
        return {"spearman": float("nan"), "pearson": float("nan"), "kendall_b": float("nan"),
                "tie_h": tie_frac(h), "tie_j": tie_frac(j)}
    return {"spearman": float(stats.spearmanr(h, j).statistic), "pearson": float(stats.pearsonr(h, j).statistic),
            "kendall_b": float(stats.kendalltau(h, j).statistic),  # scipy 默认即 τ-b
            "tie_h": tie_frac(h), "tie_j": tie_frac(j)}


def dim_stats(h, j):
    h, j = np.asarray(h), np.asarray(j)
    n = len(h)
    k = int((h != j).sum())
    dm = h < 2  # 人工判有缺陷的输出
    return {"n": n, "k_dis": k, "rate": k / n if n else float("nan"), "wilson": wilson(k, n),
            "off2": int((np.abs(h - j) >= 2).sum()), "higher": int((j > h).sum()), "lower": int((j < h).sum()),
            "n_def": int(dm.sum()), "k_def_agree": int((h[dm] == j[dm]).sum()),
            "kappa": kappa3(h, j), "qwk": qwk3(h, j), "within1": float((np.abs(h - j) <= 1).mean())}


# ---------------------------------------------------------------- 读取
def read_sheet(path, need_ids=None):
    rows = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            rows[r["item_id"]] = r
    if need_ids:
        miss = [i for i in need_ids if i in rows and any(rows[i][COL[d]].strip() == "" for d in DIMS)]
        if miss:
            raise SystemExit(f"以下 item 的 fidelity / no_hallucination 未填写: {miss[:10]}{' ...' if len(miss) > 10 else ''}")
    out = {}
    for i, r in rows.items():
        sc = {}
        for d in DIMS:
            v = r[COL[d]].strip()
            if v == "":
                break
            if int(v) not in (0, 1, 2):
                raise SystemExit(f"item {i} 的 {COL[d]} 不在 0/1/2: {v}")
            sc[d] = int(v)
        else:
            sc["combined"] = derive_overall(sc["fidelity"], sc["hallucination"])
            out[i] = sc
    return out


def read_judge(path):
    recs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    if not recs:
        raise SystemExit(f"{path} 为空")
    J = {"meta": {k: recs[0].get(k) for k in ("judge_type", "judge_model", "use_gold", "steps_source", "steps_frozen")},
         "scores": {}, "steps": float(np.mean([r.get("steps", 0) for r in recs])), "trace": {}}
    for r in recs:
        J["scores"][r["item_id"]] = {**r["scores"], "combined": r["combined"]}
        J["trace"][r["item_id"]] = r.get("trace")
    return J


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sheet", required=True, help="人工填好的 annotation_sheet_filled.csv")
    ap.add_argument("--key", required=True, help="sample_key.jsonl")
    ap.add_argument("--judge", action="append", required=True, help="NAME=judgment.jsonl，可重复；第一个视为主 judge")
    ap.add_argument("--retest", default=None, help="人工重标表（已填写）")
    ap.add_argument("--target-agreement", type=float, default=None,
                    help="可选：你预先设定的逐维度 agreement 目标；报告会判断 Wilson 下界是否达到")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    key = {}
    for l in open(args.key, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            key[r["item_id"]] = r
    human = read_sheet(args.sheet, list(key))
    judges = {}
    for spec in args.judge:
        name, path = spec.split("=", 1)
        judges[name] = read_judge(path)

    ids = set(human) & set(key)
    for name, J in judges.items():
        miss = ids - set(J["scores"])
        if miss:
            print(f"[警告] judge {name} 缺 {len(miss)} 个 item，已从所有分析中剔除")
        ids &= set(J["scores"])
    ids = sorted(ids)
    n = len(ids)
    if n == 0:
        raise SystemExit("没有公共 item")
    Hs = {d: np.array([human[i][d] for i in ids]) for d in ALL}
    Js = {nm: {d: np.array([J["scores"][i][d] for i in ids]) for d in ALL} for nm, J in judges.items()}
    syss = np.array([key[i]["system"] for i in ids])
    res = {"n_items": n, "judges": {}}
    main_name = list(judges)[0]

    # 人工 test-retest
    rt = None
    if args.retest:
        rr = read_sheet(args.retest)
        common = [i for i in rr if i in human]
        rt = {d: dim_stats(np.array([human[i][d] for i in common]), np.array([rr[i][d] for i in common])) for d in ALL}
        rt["n"] = len(common)
        rt["any"] = int(sum(any(human[i][d] != rr[i][d] for d in DIMS) for i in common))

    md = [f"# Judge 元评估报告\n\n- 样本数 N = **{n}** 个输出（{2 * n} 个人工分数：每个输出的 Fidelity 与 NoHallucination）",
          f"- 人工 Fidelity 分布: {dict(sorted(collections.Counter(Hs['fidelity'].tolist()).items()))}；"
          f"NoHallucination 分布: {dict(sorted(collections.Counter(Hs['hallucination'].tolist()).items()))}"]

    # ================= 1. 主结果 =================
    md.append("\n## 1. 主结果：人工 vs judge 的分歧率\n")
    md.append("同一批输出，人工先标、judge 后判。分歧 = 两者给出的分数不同。分歧率越低越好。\n")
    md.append("| judge | Fidelity 分歧 | NoHallucination 分歧 | 任一维度不同 | 综合分分歧 |\n|---|---|---|---|---|")
    for name in judges:
        st = {d: dim_stats(Hs[d], Js[name][d]) for d in ALL}
        any_k = int(sum(any(Hs[d][t] != Js[name][d][t] for d in DIMS) for t in range(n)))
        aw = wilson(any_k, n)
        res["judges"][name] = {"stats": st, "any_dim_disagree": {"k": any_k, "n": n, "rate": any_k / n, "wilson": aw}}
        cell = lambda s: f"**{s['rate']:.1%}**（{s['k_dis']}/{s['n']}，CI [{s['wilson'][0]:.0%}, {s['wilson'][1]:.0%}]）"
        md.append(f"| {name} | {cell(st['fidelity'])} | {cell(st['hallucination'])} | "
                  f"**{any_k / n:.1%}**（{any_k}/{n}，CI [{aw[0]:.0%}, {aw[1]:.0%}]） | {cell(st['combined'])} |")
    if rt:
        c = lambda d: f"{rt[d]['rate']:.1%}（{rt[d]['k_dis']}/{rt[d]['n']}）"
        md.append(f"| 人工 test-retest（{rt['n']} 个，参照） | {c('fidelity')} | {c('hallucination')} | "
                  f"{rt['any'] / rt['n']:.1%}（{rt['any']}/{rt['n']}） | {c('combined')} |")
    md.append("\n括号内为 k/n 与 Wilson 95% CI。人工 test-retest 是**同一个人**前后两次的分歧，用作参照，不等同于人–人一致率。")

    md.append("\n**分歧的方向与幅度**（judge 相对人工）\n")
    md.append("| judge | 维度 | judge 偏高 | judge 偏低 | 相差 2 分 |\n|---|---|---|---|---|")
    for name in judges:
        for d in DIMS:
            s = res["judges"][name]["stats"][d]
            md.append(f"| {name} | {NAME[d]} | {s['higher']} | {s['lower']} | {s['off2']} |")

    md.append("\n**是否值得扩大人工标注集（判断辅助，不是结论）**\n")
    for d in DIMS:
        s = res["judges"][main_name]["stats"][d]
        k_ag = s["n"] - s["k_dis"]
        lo = wilson(k_ag, s["n"])[0]
        line = f"- 主 judge `{main_name}`，{NAME[d]}：agreement = {k_ag / s['n']:.1%}，Wilson 下界 {lo:.1%}"
        if rt:
            line += f"；人工自身 test-retest agreement = {1 - rt[d]['rate']:.1%}"
        if args.target_agreement is not None:
            line += f"；预设目标 ≥ {args.target_agreement:.0%}：**{'达到' if lo >= args.target_agreement else '未达到'}**"
            res["judges"][main_name].setdefault("decision_aid", {})[d] = {"wilson_lower": lo, "target": args.target_agreement,
                                                                          "met": bool(lo >= args.target_agreement)}
        md.append(line)
    md.append("- 50 个输出的区间很宽，这个判断只用于决定是否投入更大的人工标注集；扩大后的人工集才应作为后续实验的统一参照。"
              "`--target-agreement` 请在看到结果之前预先设定。")

    # ================= 2. 各维度细节 =================
    md.append("\n## 2. 各维度细节\n")
    for name in judges:
        md.append(f"\n### {name}\n")
        md.append("| 维度 | agreement（全部） | agreement（仅人工<2，即人工判有缺陷） | 相差≤1 分 | κ | QWK |\n|---|---|---|---|---|---|")
        for d in ALL:
            s = res["judges"][name]["stats"][d]
            ag = f"{1 - s['rate']:.3f}（{s['n'] - s['k_dis']}/{s['n']}）"
            dfc = (f"{s['k_def_agree'] / s['n_def']:.3f}（{s['k_def_agree']}/{s['n_def']}）" if s["n_def"] else "—")
            md.append(f"| {NAME[d]} | {ag} | {dfc} | {s['within1']:.3f} | {s['kappa']:.3f} | {s['qwk']:.3f} |")
        md.append("\n“仅人工<2”剔除了人工判满分的输出：满分很多时，全部口径的 agreement 会因为“大家都给 2”而虚高。")
        for d in DIMS:
            conf = np.bincount(Hs[d] * 3 + Js[name][d], minlength=9).reshape(3, 3)
            md.append(f"\n**{NAME[d]} 混淆矩阵**（行=人工，列=judge）\n\n| 人工 \\ judge | 0 | 1 | 2 | 合计 |\n|---|---|---|---|---|")
            for r_ in range(3):
                md.append(f"| {r_} | {conf[r_, 0]} | {conf[r_, 1]} | {conf[r_, 2]} | {conf[r_].sum()} |")
            with open(os.path.join(args.outdir, f"confusion_{name}_{d}.csv"), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["human\\judge", 0, 1, 2])
                for r_ in range(3):
                    w.writerow([r_] + list(conf[r_]))
            res["judges"][name].setdefault("confusion", {})[d] = conf.tolist()
        if judges[name]["steps"] > 0:
            md.append(f"\n平均工具调用次数（agent judge，每个输出两个维度合计）: {judges[name]['steps']:.2f}")
        for title, arr in (("系统", syss),):
            md.append(f"\n**按{title}的 agreement**（仅描述，每格样本很小）\n\n| {title} | n | Fidelity | NoHallucination |\n|---|---|---|---|")
            for v in sorted(set(arr)):
                m = arr == v
                md.append(f"| {v} | {int(m.sum())} | {np.mean(Hs['fidelity'][m] == Js[name]['fidelity'][m]):.2f} | "
                          f"{np.mean(Hs['hallucination'][m] == Js[name]['hallucination'][m]):.2f} |")

    # ================= 3. 相关性 =================
    md.append("\n## 3. 相关性（G-Eval 口径）\n")
    md.append("样本级：50 个输出的人工分与 judge 分。Kendall τ 使用 τ-b。分数只有 0/1/2 三档，平局多，τ 偏乐观，请以 ρ 为主。\n")
    md.append("| judge | 维度 | Spearman ρ | Pearson r | Kendall τ-b | 人工平局率 | judge 平局率 |\n|---|---|---|---|---|---|---|")
    for name in judges:
        for d in ALL:
            c = corr(Hs[d], Js[name][d])
            res["judges"][name].setdefault("corr", {})[d] = c
            md.append(f"| {name} | {NAME[d]} | {c['spearman']:.3f} | {c['pearson']:.3f} | {c['kendall_b']:.3f} | "
                      f"{c['tie_h']:.2f} | {c['tie_j']:.2f} |")
    md.append("\n平局率 = 随机取两个输出分数相同的概率。")
    md.append("\n**系统级均分**（每个系统约 10 个输出，仅描述）\n")
    sysn = sorted(set(syss))
    md.append("| 系统 | 输出数 | 人工 Fid | 人工 NoHal | " + " | ".join(f"{nm} Fid | {nm} NoHal" for nm in judges) + " |\n|---|---|---|---|" + "---|---|" * len(judges))
    for s in sysn:
        m = syss == s
        md.append(f"| {s} | {int(m.sum())} | {Hs['fidelity'][m].mean():.2f} | {Hs['hallucination'][m].mean():.2f} | " +
                  " | ".join(f"{Js[nm]['fidelity'][m].mean():.2f} | {Js[nm]['hallucination'][m].mean():.2f}" for nm in judges) + " |")
    if len(sysn) >= 3:
        res["system_corr"] = {}
        for nm in judges:
            for d in DIMS:
                hm = [Hs[d][syss == s].mean() for s in sysn]
                jm = [Js[nm][d][syss == s].mean() for s in sysn]
                rho = float(stats.spearmanr(hm, jm).statistic)
                res["system_corr"][f"{nm}:{d}"] = rho
                md.append(f"\n{nm} · {NAME[d]}：系统级 Spearman = {rho:.3f}（{len(sysn)} 个系统）")

    # ================= 4. LLM 偏好审计 =================
    # md.append("\n## 4. LLM 生成文本偏好审计（G-Eval §4 的思路）\n")
    # grp = np.array([key[i].get("group", "") for i in ids])
    # if not set(grp) - {""}:
    #     md.append("sample_key 里没有系统分组（`nile_sample.py --group NAME=GROUP`），本节跳过。")
    # else:
    #     md.append("judge 均分 − 人工均分（>0 表示 judge 比人工更宽松）。\n")
    #     md.append("| judge | 组 | 输出数 | 维度 | 人工均分 | judge 均分 | 差值 |\n|---|---|---|---|---|---|---|")
    #     res["bias"] = {}
    #     for nm in judges:
    #         for g in sorted(set(grp)):
    #             m = grp == g
    #             for d in DIMS:
    #                 h, j = Hs[d][m].mean(), Js[nm][d][m].mean()
    #                 md.append(f"| {nm} | {g} | {int(m.sum())} | {NAME[d]} | {h:.2f} | {j:.2f} | {j - h:+.2f} |")
    #                 res["bias"].setdefault(nm, {}).setdefault(g, {})[d] = {"n": int(m.sum()), "human": float(h), "judge": float(j)}
    #     md.append("\n本实验每个输出单独打分，没有“人类偏好哪一边”的配对，所以不做论文 Figure 2 那种按人类偏好分层的比较，只比较各组的均分偏差。"
    #               "\n限制（来自原论文）：作者把这部分定位为初步分析，并指出另一个解释——人类标注本身噪声很大（该数据集标注者间 "
    #               "Krippendorff's α 仅 0.07）。你只有单人标注，同样无法区分 judge 偏好与标注噪声，请结合 test-retest 一致率措辞。")

    # ================= 5. judge 之间 / retest =================
    if len(judges) >= 2:
        md.append("\n## 5. Judge 之间的配对比较（同一批输出）\n")
        md.append("指标 = “与人工分数完全一致”的比例；差值 > 0 表示后者更接近人工。配对 bootstrap + McNemar 精确检验。\n")
        md.append("| 比较 | 维度 | 差值 | 95% bootstrap CI | CI 不含 0？ | 仅前者对 | 仅后者对 | McNemar p |\n|---|---|---|---|---|---|---|---|")
        res["paired"] = {}
        for n1, n2 in itertools.combinations(judges, 2):
            for d in DIMS + ["both"]:
                if d == "both":
                    e1 = (Hs["fidelity"] == Js[n1]["fidelity"]) & (Hs["hallucination"] == Js[n1]["hallucination"])
                    e2 = (Hs["fidelity"] == Js[n2]["fidelity"]) & (Hs["hallucination"] == Js[n2]["hallucination"])
                    label = "两维度都一致"
                else:
                    e1, e2, label = Hs[d] == Js[n1][d], Hs[d] == Js[n2][d], NAME[d]
                idx = rng.integers(0, n, (args.n_boot, n))
                diffs = e2[idx].mean(1) - e1[idx].mean(1)
                lo, hi = np.percentile(diffs, [2.5, 97.5])
                b, c = int((e1 & ~e2).sum()), int((~e1 & e2).sum())
                p = 1.0 if b + c == 0 else float(stats.binomtest(min(b, c), b + c, 0.5).pvalue)
                point = float(e2.mean() - e1.mean())
                md.append(f"| {n2} − {n1} | {label} | {point:+.3f} | [{lo:+.3f}, {hi:+.3f}] | "
                          f"{'是' if lo > 0 or hi < 0 else '否'} | {b} | {c} | {p:.3f} |")
                res["paired"][f"{n2}-{n1}:{d}"] = {"diff": point, "ci": [float(lo), float(hi)], "p": p}

    if rt:
        md.append(f"\n## 6. 人工 test-retest（{rt['n']} 个输出）\n")
        md.append("| 维度 | agreement | κ | QWK |\n|---|---|---|---|")
        for d in ALL:
            s = rt[d]
            md.append(f"| {NAME[d]} | {1 - s['rate']:.3f}（{s['n'] - s['k_dis']}/{s['n']}） | {s['kappa']:.3f} | {s['qwk']:.3f} |")
        md.append("\n这是单人标注者的内部一致性，用作 judge 的参照，**不等同于**论文中的人–人一致率。"
                  "样本很小且分数分布不均衡时 κ 不稳定（可能出现 agreement 很高而 κ 接近 0 或为负），请以 agreement 为主、κ 仅作参考。")
        res["test_retest"] = {d: rt[d] for d in ALL} | {"n": rt["n"], "any_dim_disagree": rt["any"]}

    # ================= 分歧明细 =================
    for name, J in judges.items():
        rows = []
        for t, i in enumerate(ids):
            dis = [d for d in DIMS if Hs[d][t] != Js[name][d][t]]
            if not dis:
                continue
            tr = J["trace"].get(i)
            rows.append({"item_id": i, "system": key[i]["system"],
                         "human_fidelity": Hs["fidelity"][t], "judge_fidelity": Js[name]["fidelity"][t],
                         "human_nohal": Hs["hallucination"][t], "judge_nohal": Js[name]["hallucination"][t],
                         "disagree_dims": "+".join(dis), "intent": key[i]["intent"], "gold": key[i]["gold"],
                         "output": key[i]["output"],
                         "agent_tool_obs": json.dumps(tr, ensure_ascii=False) if tr else ""})
        rows.sort(key=lambda r: (-len(r["disagree_dims"].split("+")), r["item_id"]))
        with open(os.path.join(args.outdir, f"disagreements_{name}.csv"), "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["item_id"])
            w.writeheader()
            w.writerows(rows)
    md.append("\n分歧明细已写入 `disagreements_<judge>.csv`（含意图、gold、输出和 agent 的工具观察，两个维度都不同的排在前面），"
              "建议逐条人工复核分歧原因。")

    with open(os.path.join(args.outdir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2, default=float)
    with open(os.path.join(args.outdir, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\n已写入 {args.outdir}/report.md、results.json、confusion_*.csv、disagreements_*.csv")


if __name__ == "__main__":
    main()
