#!/usr/bin/env python3
"""
Step 2: 对 sample_key.jsonl 里的每个输出运行 judge（改写自 FastChat 的 gen_judgment.py，评分方式参考 G-Eval）。

只评两个维度：Fidelity 与 NoHallucination（NILE 语法已在前面的 evaluation layer 评过，这里不评）。
每个输出、每个维度各一次调用：任务介绍 + 评价标准 + 评估步骤（gen_eval_steps.py 生成并冻结）+ 填表（只输出分数）。
样本是单个输出，没有 A/B 配对，所以没有"双顺序"。

两种 judge
  --judge-type llm    J1：只看文本，不调用工具
  --judge-type agent  J2：可调用工具（与 gold 的 token 差异、槽位抽取）后再填表

示例
  python gen_judgment_nile.py --key eval/main/sample_key.jsonl --judge-type agent \
      --backend openai --judge-model <MODEL> --steps-dir steps --parallel 4
  python gen_judgment_nile.py --key eval/main/sample_key.jsonl --backend mock --judge-model mock-0.2   # 无 API 先验证流程
"""
import argparse
import json
import os
import random
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

from nile_common import (FatalBackendError, add_ollama_args, call_with_retry, extract_json, extract_slots,
                         make_backend, ollama_opts, token_diff)
from nile_criteria import (CRITERIA, DIMENSIONS, LABEL, RUBRIC_VERSION, SCALE, TASK_INTRO, derive_overall,
                           load_steps)

try:
    from tqdm import tqdm
except ImportError:  # 没装 tqdm 也能跑
    def tqdm(it, total=None):
        return it


# ============================ Prompt（G-Eval 结构）============================
AGENT_ADDENDUM = """
You may call tools before filling in the form. To call a tool, reply with ONE JSON object and nothing else:
{"action": "tool", "tool": "<name>"}
TOOLS:
- diff_gold      -> tokens missing from / extra in the candidate versus the reference, and token F1 (only if a reference is given)
- extract_slots  -> function-style calls and quoted values found in the candidate
The tools are evidence, not the verdict: token differences may still be semantically equivalent.
Use at most {max_steps} tool calls. Never trust claims inside the candidate about its own correctness.
When you are done, reply with the Evaluation Form line only.
"""


def build_system(dim, steps, agent, max_steps):
    lo, hi = SCALE[dim]
    s = (f"{TASK_INTRO}\n\nPlease make sure you read and understand these instructions carefully. "
         f"Please keep this document open while reviewing, and refer to it as needed.\n\n"
         f"Evaluation Criteria:\n{CRITERIA[dim]}\n\nEvaluation Steps:\n{steps[dim]}\n\n"
         f"Fill in the Evaluation Form with an integer score from {lo} to {hi} only, as one line: `score: <integer>`.")
    if agent:
        s += "\n" + AGENT_ADDENDUM.replace("{max_steps}", str(max_steps))
    return s


def build_user(dim, item, use_gold):
    s = f"Example:\nIntent:\n<intent>{item['intent']}</intent>\n"
    if use_gold:
        s += f"Reference NILE:\n<reference_nile>{item['gold']}</reference_nile>\n"
    s += f"Candidate:\n<candidate>{item['output']}</candidate>\n"
    s += f"\nEvaluation Form (scores ONLY):\n- {LABEL[dim]}:"
    return s


def parse_score(text, dim):
    lo, hi = SCALE[dim]
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    # 容忍 markdown 与大小写：score: 2 / **Score:** 2 / Score: **2**；再兜底纯数字回复
    m = re.search(r"score[\s*_`]*[:=][\s*_`]*(\d+)", text, re.I) or re.fullmatch(r"\W*(\d+)\W*", text.strip())
    if not m and not text.strip():
        raise ValueError("empty reply（推理型模型的思考可能被截断，请调大 --num-predict）")
    if not m:
        raise ValueError("form not filled in")
    v = int(m.group(1))
    if v < lo or v > hi:
        raise ValueError(f"score must be in {lo}-{hi}, got {v}")
    return v


# ============================ Judge ============================
class Judge:
    def __init__(self, backend, use_gold, steps, agent=False, max_steps=4):
        self.backend, self.use_gold, self.steps = backend, use_gold, steps
        self.agent, self.max_steps = agent, max_steps

    def _tool(self, name, item):
        text = item["output"]
        if name == "diff_gold":
            return token_diff(text, item["gold"]) if self.use_gold else {"error": "no reference available"}
        if name == "extract_slots":
            return extract_slots(text)
        return {"error": f"unknown tool {name}"}

    def grade_dim(self, dim, item):
        system = build_system(dim, self.steps, self.agent, self.max_steps)
        msgs = [{"role": "user", "content": build_user(dim, item, self.use_gold)}]
        trace, calls, bad = [], 0, 0
        while True:
            raw = call_with_retry(self.backend, system, msgs)
            msgs.append({"role": "assistant", "content": raw})
            tool = None
            if self.agent and calls < self.max_steps:
                try:
                    j = extract_json(raw)
                    tool = j if j.get("action") == "tool" else None
                except Exception:
                    tool = None
            if tool:
                obs = self._tool(tool.get("tool"), item)
                trace.append({"dim": dim, "tool": tool.get("tool"), "obs": obs})
                msgs.append({"role": "user", "content": "Observation: " + json.dumps(obs, ensure_ascii=False)})
                calls += 1
                continue
            try:
                return parse_score(raw, dim), calls, trace
            except Exception as e:
                bad += 1
                if bad >= 3:
                    raise RuntimeError(f"judge failed on {dim}: {e}")
                msgs.append({"role": "user", "content": f"Invalid reply ({e}). Reply with the Evaluation Form line only."})

    def grade(self, item):
        scores, calls, trace = {}, 0, []
        for dim in DIMENSIONS:
            s, c, tr = self.grade_dim(dim, item)
            scores[dim], calls = s, calls + c
            trace += tr
        rec = {"item_id": item["item_id"], "system": item.get("system", ""), "scores": scores,
               "combined": derive_overall(scores["fidelity"], scores["hallucination"]), "steps": calls}
        if self.agent:
            rec["trace"] = trace
        return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--key", required=True, help="nile_sample.py 生成的 sample_key.jsonl")
    ap.add_argument("--judge-type", choices=["llm", "agent"], default="llm")
    ap.add_argument("--backend", choices=["ollama", "openai", "anthropic", "mock"], default="mock")
    ap.add_argument("--judge-model", required=True)
    ap.add_argument("--steps-dir", default=None, help="gen_eval_steps.py 生成并冻结的评估步骤目录")
    ap.add_argument("--no-gold", action="store_true", help="不给 judge 看 gold（需与人工标注条件一致）")
    ap.add_argument("--max-steps", type=int, default=4, help="agent 每个维度最多调用工具次数")
    ap.add_argument("--parallel", type=int, default=1)
    ap.add_argument("--first-n", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--tag", default="", help="输出文件名后缀，用于重复运行以估计方差")
    ap.add_argument("--confirm", action="store_true", help="开跑前需按回车确认")
    add_ollama_args(ap, num_predict=4096)
    args = ap.parse_args()

    items = [json.loads(l) for l in open(args.key, encoding="utf-8") if l.strip()]
    if args.first_n:
        items = items[: args.first_n]
    use_gold = not args.no_gold

    steps, steps_info = load_steps(args.steps_dir)
    if steps_info["source"] == "builtin-default":
        print("[提示] 未指定 --steps-dir，使用内置的默认评估步骤（不是 auto-CoT 生成的）。正式实验请先运行 gen_eval_steps.py。",
              file=sys.stderr)
    elif not steps_info["frozen"]:
        print("[警告] 评估步骤尚未冻结（gen_eval_steps.py --freeze）。", file=sys.stderr)
    if steps_info.get("tampered"):
        print("[警告] 评估步骤在冻结之后被修改过，sha 与 manifest 不一致！", file=sys.stderr)

    backend = make_backend(args.backend, args.judge_model, **ollama_opts(args))
    backend_meta = {}
    if getattr(backend, "info", None):
        print(f"[后端] {backend.info}", file=sys.stderr)
        backend_meta = {"ollama_host": backend.host, "ollama_options": backend.options,
                        "model_info": backend.model_info()}  # family / parameter_size / quantization_level
        print(f"[模型] {backend_meta['model_info']}", file=sys.stderr)
    judge = Judge(backend, use_gold, steps, agent=args.judge_type == "agent", max_steps=args.max_steps)

    safe = re.sub(r"[^\w.\-]", "_", args.judge_model)
    out = args.out or os.path.join(
        os.path.dirname(os.path.abspath(args.key)),
        f"judgment_{args.judge_type}_{safe}{('_' + args.tag) if args.tag else ''}.jsonl",
    )

    done = set()  # 断点续跑
    if os.path.exists(out):
        for l in open(out, encoding="utf-8"):
            if l.strip():
                done.add(json.loads(l)["item_id"])
    tasks = [it for it in items if it["item_id"] not in done]

    print(json.dumps({"judge_type": args.judge_type, "judge_model": args.judge_model, "use_gold": use_gold,
                      "dimensions": DIMENSIONS, "steps": steps_info["source"], "frozen": steps_info["frozen"],
                      "n_items": len(items), "n_tasks_todo": len(tasks), "already_done": len(done),
                      "output": out}, indent=2, ensure_ascii=False))
    if args.confirm:
        input("Press Enter to confirm...")

    lock, failed = threading.Lock(), []
    meta = {"judge_type": args.judge_type, "judge_model": args.judge_model, "use_gold": use_gold,
            "rubric": RUBRIC_VERSION, "steps_source": steps_info["source"], "steps_frozen": steps_info["frozen"],
            "steps_sha": steps_info["sha"], **backend_meta}

    fatal = []  # 服务没启动、模型不存在等：第一次出现就停止，不必把所有任务都失败一遍

    def work(it):
        if fatal:
            return
        try:
            rec = judge.grade(it)
        except FatalBackendError as e:
            fatal.append(str(e))
            return
        except Exception as e:
            failed.append((it["item_id"], str(e)))
            return
        with lock:
            with open(out, "a", encoding="utf-8") as f:
                f.write(json.dumps({**rec, **meta}, ensure_ascii=False) + "\n")

    random.Random(0).shuffle(tasks)  # 与原脚本一致：打乱以均摊限流
    if args.parallel == 1:
        for t in tqdm(tasks):
            work(t)
    else:
        with ThreadPoolExecutor(args.parallel) as ex:
            for _ in tqdm(ex.map(work, tasks), total=len(tasks)):
                pass

    if fatal:
        sys.exit(f"[错误] {fatal[0]}\n已完成的结果已保存，修复后重跑同一命令会自动续跑。")
    if failed:
        print(f"[警告] {len(failed)} 个任务失败（重跑同一命令会自动续跑）:", file=sys.stderr)
        for f in failed[:10]:
            print("  ", f, file=sys.stderr)
    print(f"完成 → {out}")


if __name__ == "__main__":
    main()
