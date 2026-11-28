#!/usr/bin/env python3
"""
G-Eval 的 Auto-CoT：把"任务介绍 + 评价标准"交给 LLM，让它为每个维度生成评估步骤。

流程（只在 pilot 阶段做一次）
  1. 生成：  python gen_eval_steps.py --backend openai --judge-model <MODEL> --outdir steps
  2. 人工审校 steps/*.txt（可以改，但改完要重新冻结）
  3. 冻结：  python gen_eval_steps.py --freeze steps
     （记录每个文件的 sha256 到 manifest.json；之后 gen_judgment_nile.py --steps-dir steps 会检查是否被改动）
正式数据上不要重新生成步骤。
"""
import argparse
import datetime
import hashlib
import json
import os

from nile_common import add_ollama_args, call_with_retry, make_backend, ollama_opts
from nile_criteria import CRITERIA, DIMENSIONS, RUBRIC_VERSION, SCALE, TASK_INTRO


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def read_steps(d):
    return {dim: open(os.path.join(d, f"{dim}.txt"), encoding="utf-8").read().strip() for dim in DIMENSIONS}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["ollama", "openai", "anthropic", "mock"], default="mock")
    ap.add_argument("--judge-model", default="mock-0")
    ap.add_argument("--outdir", default="steps")
    ap.add_argument("--freeze", default=None, help="冻结已审校的步骤目录")
    add_ollama_args(ap, num_predict=1024)  # 步骤文字比评分回复长
    args = ap.parse_args()

    if args.freeze:
        steps = read_steps(args.freeze)
        mp = os.path.join(args.freeze, "manifest.json")
        man = json.load(open(mp, encoding="utf-8")) if os.path.exists(mp) else {}
        man.update({"frozen": True, "frozen_at": datetime.datetime.now().isoformat(timespec="seconds"),
                    "sha": {d: sha(steps[d]) for d in DIMENSIONS}, "rubric": RUBRIC_VERSION})
        json.dump(man, open(mp, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        print("已冻结:", man["sha"])
        return

    backend = make_backend(args.backend, args.judge_model, **ollama_opts(args))
    backend_meta = {}
    if getattr(backend, "info", None):
        print(f"[后端] {backend.info}")
        backend_meta = {"ollama_host": backend.host, "ollama_options": backend.options,
                        "model_info": backend.model_info()}
        print(f"[模型] {backend_meta['model_info']}")
    os.makedirs(args.outdir, exist_ok=True)
    for dim in DIMENSIONS:
        lo, hi = SCALE[dim]
        prompt = (
            f"{TASK_INTRO}\n\nPlease make sure you read and understand these instructions carefully.\n\n"
            f"Dimension: {dim}\n\nEvaluation Criteria:\n{CRITERIA[dim]}\n\n"
            f"Write the detailed Evaluation Steps for this metric as a short numbered list (3-5 steps). "
            f"The last step must say to assign the score on the {lo}-{hi} scale according to the Evaluation Criteria. "
            f"Do not include any score or example.\n\nEvaluation Steps:"
        )
        text = call_with_retry(backend, "You write evaluation instructions.", [{"role": "user", "content": prompt}])
        with open(os.path.join(args.outdir, f"{dim}.txt"), "w", encoding="utf-8") as f:
            f.write(text.strip() + "\n")
        print(f"--- {dim} ---\n{text.strip()}\n")
    json.dump({"model": args.judge_model, "frozen": False, "rubric": RUBRIC_VERSION,
               "generated_at": datetime.datetime.now().isoformat(timespec="seconds"), **backend_meta},
              open(os.path.join(args.outdir, "manifest.json"), "w", encoding="utf-8"), indent=2)
    print(f"已写入 {args.outdir}/。请审校后运行: python gen_eval_steps.py --freeze {args.outdir}")


if __name__ == "__main__":
    main()