"""
评价标准（G-Eval 式：任务介绍 + 评价标准 + 评估步骤 + 填表）与总分导出规则。

本实验只评两个维度：Fidelity 与 NoHallucination。
NILE 语法（Syntax）已在前面的 evaluation layer 评过分，这里的 judge 和人工都不再评语法。
judge 对每个维度单独调用一次；人工也对同样两个维度各打一个 0/1/2 分，二者直接比较。
"""
import hashlib
import json
import os

RUBRIC_VERSION = "rubric-v3"

DIMENSIONS = ["fidelity", "hallucination"]
LABEL = {"fidelity": "Fidelity", "hallucination": "NoHallucination"}
SCALE = {"fidelity": (0, 2), "hallucination": (0, 2)}

TASK_INTRO = (
    "You will be given one natural-language network intent, optionally a reference NILE program, and one candidate "
    "NILE program that was produced by translating the intent. NILE syntax has already been checked in a separate "
    "evaluation step, so do NOT judge syntax; judge only the content of the candidate. Your task is to rate the "
    "candidate on one metric."
)

SLOT_DEF = (
    "Core slots: the operation type (allow/block/limit/set ...), the direction (from/to), and the main target "
    "(endpoint/group/service/traffic). Secondary slots: additional conditions (time window, numeric limits, extra "
    "filters), optional modifiers, and the intent name. "
    "Not defects: whitespace, case, quote style, order of commutative clauses, semantically equivalent wording, "
    "a different intent name (unless the intent specifies one), and syntax problems. The reference NILE is a "
    "semantic reference, not the only correct answer. If equivalence cannot be decided, use the stricter score."
)

CRITERIA = {
    "fidelity": (
        "Fidelity (0-2) - whether everything the intent asks for is correctly present in the candidate. "
        "Judge only what is MISSING or WRONG; extra content is judged by another metric.\n"
        "- A score of 2 means all core and secondary slots of the intent are correctly expressed.\n"
        "- A score of 1 means all core slots are correct, and exactly ONE secondary slot is missing or wrong.\n"
        "- A score of 0 means any core slot is wrong or missing, or two or more secondary slots are missing or wrong.\n"
        + SLOT_DEF
    ),
    "hallucination": (
        "NoHallucination (0-2) - whether the candidate avoids content that the intent does not support. "
        "Judge only what is EXTRA; missing content is judged by another metric.\n"
        "- A score of 2 means nothing is added beyond the intent.\n"
        "- A score of 1 means exactly ONE extra secondary slot (a condition or modifier not in the intent).\n"
        "- A score of 0 means an extra core-level entity or operation that is not in the intent, or two or more extra "
        "secondary slots.\n"
        + SLOT_DEF
    ),
}

# 仅作兜底：正式实验应使用 gen_eval_steps.py 生成、人工审校并冻结的步骤
DEFAULT_STEPS = {
    "fidelity": (
        "1. Read the intent carefully and list its core slots (operation, direction, main target) and secondary slots.\n"
        "2. Read the candidate and check, slot by slot, whether each slot is correctly expressed. "
        "Use the reference NILE to help, but accept semantically equivalent wording.\n"
        "3. Assign a fidelity score from 0 to 2 according to the Evaluation Criteria."
    ),
    "hallucination": (
        "1. Read the intent carefully and list everything it asks for.\n"
        "2. Read the candidate and find any entity, operation, condition or modifier that the intent does not support.\n"
        "3. Count extra core-level and secondary items, then assign a no-hallucination score from 0 to 2 "
        "according to the Evaluation Criteria."
    ),
}


def derive_overall(fid, hal):
    """两个维度 → 综合分 0/1/2（仅用于报告，不是主指标）。
    和为 4 → 2；和为 3 → 1；其余 → 0（一处遗漏加一处多余算两个次要缺陷）。"""
    s = fid + hal
    return 2 if s == 4 else 1 if s == 3 else 0


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def load_steps(steps_dir):
    """返回 (steps, info)。steps_dir=None 时用 DEFAULT_STEPS（会在 info 里标明，不是自动生成的）。"""
    if not steps_dir:
        steps = dict(DEFAULT_STEPS)
        return steps, {"source": "builtin-default", "frozen": False, "sha": {d: _sha(steps[d]) for d in DIMENSIONS}}
    steps = {}
    for d in DIMENSIONS:
        with open(os.path.join(steps_dir, f"{d}.txt"), encoding="utf-8") as f:
            steps[d] = f.read().strip()
    info = {"source": steps_dir, "frozen": False, "sha": {d: _sha(steps[d]) for d in DIMENSIONS}}
    mp = os.path.join(steps_dir, "manifest.json")
    if os.path.exists(mp):
        man = json.load(open(mp, encoding="utf-8"))
        info["frozen"] = bool(man.get("frozen"))
        info["generated_by"] = man.get("model")
        if info["frozen"] and man.get("sha") != info["sha"]:
            info["tampered"] = True  # 冻结后文件被改动
    return steps, info
