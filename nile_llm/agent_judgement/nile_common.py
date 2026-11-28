"""共享工具：LLM 后端（含离线 mock）、重试、token 差异、槽位抽取。"""
import collections
import hashlib
import json
import random
import re
import time

from nile_criteria import DEFAULT_STEPS, DIMENSIONS, LABEL, SCALE

# ============================ 文本工具 ============================
TOKEN_RE = re.compile(r"""'[^']*'|"[^"]*"|[A-Za-z_][\w\-\.]*|\d+(?:\.\d+)?|[()=,:<>]""")


def tokens(text):
    return [t.lower().replace("'", '"') for t in TOKEN_RE.findall(text or "")]


def token_diff(out, gold):
    o, g = collections.Counter(tokens(out)), collections.Counter(tokens(gold))
    common = sum((o & g).values())
    p = common / max(sum(o.values()), 1)
    r = common / max(sum(g.values()), 1)
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {
        "missing_from_output": sorted((g - o).elements()),
        "extra_in_output": sorted((o - g).elements()),
        "token_f1": round(f1, 3),
    }


def extract_slots(text):
    calls = re.findall(r"([A-Za-z_]\w*)\s*\(\s*(['\"])(.*?)\2\s*\)", text or "")
    return {
        "calls": [{"func": c[0], "arg": c[2]} for c in calls],
        "quoted_values": re.findall(r"""['"]([^'"]*)['"]""", text or ""),
        "n_tokens": len(tokens(text)),
    }


def extract_json(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        raise ValueError("no JSON found")
    return json.loads(m.group(0))


# ============================ 后端 ============================
class Backend:
    def complete(self, system, messages):
        raise NotImplementedError


class OpenAIBackend(Backend):
    def __init__(self, model):
        from openai import OpenAI  # 需要 pip install openai，并设置 OPENAI_API_KEY
        self.client, self.model = OpenAI(), model

    def complete(self, system, messages):
        r = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}] + messages,
            temperature=0,
        )
        return r.choices[0].message.content


class FatalBackendError(Exception):
    """重试也没用的错误（服务没启动、模型没拉取等），call_with_retry 会直接抛出。"""


def strip_think(text):
    """去掉推理型模型（qwen3、deepseek-r1 等）输出的 <think>...</think> 块。"""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    return re.sub(r"<think>.*\Z", "", text, flags=re.S).strip()  # 未闭合：思考被 num_predict 截断


class OllamaBackend(Backend):
    """本地 Ollama。调用方式与 nile_llm.py 的 llm_chat / model_info 一致：
         requests.post(f"{HOST}/api/chat", json={model, messages, stream: False, options: {...}})
    HOST 取环境变量 OLLAMA_HOST，缺省 http://localhost:11434（没写 http 会自动补上），不需要在命令行指定地址。
    options：temperature=0，seed / num_ctx / num_predict / num_thread 可由命令行参数调整（见 add_ollama_args）。
    model 写成 ollama list 里看到的名字，例如 llama3.1:8b。依赖：pip install requests。
    """

    TIMEOUT = 1800  # 与 nile_llm.py 相同

    def __init__(self, model, num_ctx=4096, num_predict=256, num_thread=8, seed=42, think=None):
        import os
        import requests
        self._requests = requests
        host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        if not host.startswith("http"):
            host = "http://" + host
        self.host = host.rstrip("/")
        self.model = model
        self.think = think  # None=模型默认；False=关闭思考（qwen3 等）；True=开启
        self.options = {"temperature": 0, "seed": seed, "num_predict": num_predict, "num_ctx": num_ctx}
        if num_thread:  # CPU 线程数；全部层都在 GPU 上时影响很小。传 0 则不设置
            self.options["num_thread"] = num_thread
        self.info = f"Ollama /api/chat @ {self.host}  options={self.options}  think={self.think}"

    def complete(self, system, messages):
        requests = self._requests
        try:
            payload = {"model": self.model, "messages": [{"role": "system", "content": system}] + messages,
                       "stream": False, "options": self.options}
            if self.think is not None:
                payload["think"] = self.think
            r = requests.post(f"{self.host}/api/chat", timeout=self.TIMEOUT, json=payload)
        except requests.exceptions.ConnectionError as e:
            raise FatalBackendError(f"连不上 Ollama（{self.host}）：{str(e)[:200]}。请确认 `ollama serve` 正在运行，"
                                    f"或设置环境变量 OLLAMA_HOST。")
        if r.status_code >= 400:
            try:  # 把 Ollama 返回的真正原因带出来，而不只是状态码
                detail = r.json().get("error", r.text)
            except Exception:
                detail = r.text
            if r.status_code == 404:
                raise FatalBackendError(f"Ollama 找不到模型 {self.model!r}，请先运行 `ollama pull {self.model}`。（{str(detail)[:200]}）")
            # 其他错误（如 500）：交给 call_with_retry 重试；重试仍失败时，这条信息会作为最终错误显示
            raise RuntimeError(f"Ollama HTTP {r.status_code}（模型 {self.model}）：{str(detail)[:500]}")
        result = r.json()
        if "error" in result:
            raise FatalBackendError(f"Ollama 返回错误: {result['error']}")
        return strip_think(result["message"]["content"])

    def model_info(self):
        """记录 ollama 报告的参数量/量化等级（与 nile_llm.py 的 model_info 相同，论文里要写明量化方式）。"""
        try:
            r = self._requests.post(f"{self.host}/api/show", json={"model": self.model, "name": self.model}, timeout=60)
            r.raise_for_status()
            d = r.json().get("details", {})
            return {k: d.get(k) for k in ("family", "parameter_size", "quantization_level")}
        except Exception as e:
            return {"error": str(e)[:200]}


def add_ollama_args(ap, num_predict=256):
    """给脚本加上 Ollama 的可选参数（仅 --backend ollama 时生效）。"""
    g = ap.add_argument_group("Ollama（仅 --backend ollama；地址取环境变量 OLLAMA_HOST，缺省本机）")
    g.add_argument("--num-ctx", type=int, default=4096, help="上下文窗口（token 数）")
    g.add_argument("--num-predict", type=int, default=num_predict,
                   help="最多生成的 token 数。评分回复很短；推理型模型（带 <think>）需要调大，否则思考被截断")
    g.add_argument("--num-thread", type=int, default=8, help="CPU 线程数，0 表示不设置")
    g.add_argument("--seed", type=int, default=42, help="采样种子（temperature 固定为 0）")
    g.add_argument("--think", choices=["default", "off", "on"], default="default",
                   help="思考模型（qwen3 等）：off 关闭思考，避免思考吃光 --num-predict；需要较新的 Ollama")


def ollama_opts(args):
    return {"num_ctx": args.num_ctx, "num_predict": args.num_predict, "num_thread": args.num_thread, "seed": args.seed,
            "think": {"default": None, "off": False, "on": True}[args.think]}


class AnthropicBackend(Backend):
    def __init__(self, model):
        import anthropic  # 需要 pip install anthropic，并设置 ANTHROPIC_API_KEY
        self.client, self.model = anthropic.Anthropic(), model

    def complete(self, system, messages):
        r = self.client.messages.create(
            model=self.model, max_tokens=1024, temperature=0, system=system, messages=messages
        )
        return "".join(b.text for b in r.content if getattr(b, "type", "") == "text")


class MockBackend(Backend):
    """离线测试用：按与 gold 的 token 缺失率/多余率打分并加噪声。模型名形如 mock-0.2（0.2 为噪声率）。"""

    def __init__(self, model):
        m = re.search(r"mock-([0-9.]+)", model)
        self.noise = float(m.group(1)) if m else 0.2

    @staticmethod
    def _tag(text, tag):
        m = re.search(rf"<{tag}>(.*?)</{tag}>", text, re.S)
        return m.group(1).strip() if m else None

    def _dim_score(self, dim, out, gold, rnd):
        lo, hi = SCALE[dim]
        if gold is None:
            s = 2 if out else 0
        else:
            d = token_diff(out, gold)
            if dim == "fidelity":
                frac = len(d["missing_from_output"]) / max(len(tokens(gold)), 1)
            else:
                frac = len(d["extra_in_output"]) / max(len(tokens(out)), 1)
            s = 2 if frac <= 0.03 else 1 if frac <= 0.25 else 0
        if rnd.random() < self.noise:
            s = max(lo, min(hi, s + rnd.choice([-1, 1])))
        return s

    def complete(self, system, messages):
        first = messages[0]["content"]
        if "Evaluation Form" not in first:  # 生成评估步骤的请求
            dim = re.search(r"Dimension:\s*(\w+)", first).group(1)
            return DEFAULT_STEPS[dim]
        form = first.split("Evaluation Form")[-1]
        dim = next(d for d in DIMENSIONS if LABEL[d] in form)
        if "TOOLS" in system and not any(m["content"].startswith("Observation:") for m in messages):
            return json.dumps({"action": "tool", "tool": "diff_gold"})
        rnd = random.Random(int(hashlib.md5((first + dim).encode()).hexdigest()[:8], 16))
        gold, cand = self._tag(first, "reference_nile"), self._tag(first, "candidate")
        return f"score: {self._dim_score(dim, cand, gold, rnd)}"


def make_backend(name, model, **ollama_kw):
    if name == "ollama":
        return OllamaBackend(model, **ollama_kw)
    return {"openai": OpenAIBackend, "anthropic": AnthropicBackend, "mock": MockBackend}[name](model)


def call_with_retry(backend, system, messages, tries=5):
    for k in range(tries):
        try:
            return backend.complete(system, messages)
        except FatalBackendError:
            raise
        except Exception:  # 限流、网络抖动
            if k == tries - 1:
                raise
            time.sleep(2 ** k + random.random())


if __name__ == "__main__":
    # 连通性自检：python nile_common.py --model llama3.1:8b
    # 不依赖评估流程，只发一次最小请求，打印 Ollama 的完整回复或错误原因。
    import argparse
    ap = argparse.ArgumentParser(description="Ollama 连通性自检")
    ap.add_argument("--model", required=True)
    add_ollama_args(ap, num_predict=64)
    a = ap.parse_args()
    b = OllamaBackend(a.model, num_ctx=a.num_ctx, num_predict=a.num_predict, num_thread=a.num_thread, seed=a.seed,
                      think={'default': None, 'off': False, 'on': True}[a.think])
    print("[后端]", b.info)
    print("[模型]", b.model_info())
    try:
        print("[回复]", repr(b.complete("You are a helpful assistant.", [{"role": "user", "content": "Reply with: ok"}])))
    except Exception as e:
        print("[失败]", e)
        raise SystemExit(1)