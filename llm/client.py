"""LLMClient：本地 Ollama 与云端 OpenAI 兼容接口（DeepSeek、SiliconFlow）的统一封装。

每次调用都追加一行到 llm_calls.jsonl（8.3），用于复现和核对费用。
"""
from __future__ import annotations

import http.client
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

import config

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


class LLMError(RuntimeError):
    pass


class LLMClient:
    def __init__(self, model: str = config.AGENT_MODEL, provider: str = "ollama",
                 log_path: str | Path | None = None, think: bool = False):
        """provider 为 "ollama" 或 config.API_PROVIDERS 中的名称；think=False 关闭思考模式。"""
        if provider != "ollama" and provider not in config.API_PROVIDERS:
            raise ValueError(f"未知的 provider：{provider}")
        self.model = model
        self.provider = provider
        self.think = think
        self.log_path = Path(log_path) if log_path else None
        self._usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "seconds": 0.0}
        self._retries = {"retries": 0, "rate_limited": 0, "network": 0}     # 最近一次调用的重试情况，写进日志

    @property
    def name(self) -> str:
        return f"{self.provider}:{self.model}"

    def chat(self, messages: list[dict], temperature: float = config.TEMPERATURE,
             max_tokens: int = config.MAX_TOKENS, tag: str = "") -> str:
        """tag 只写进日志，标记调用用途，如 solve、reflect、summarize。"""
        start = time.perf_counter()
        if self.provider == "ollama":
            text, pt, ct = self._ollama(messages, temperature, max_tokens)
        else:
            text, pt, ct = self._openai_compatible(messages, temperature, max_tokens)
        elapsed = time.perf_counter() - start
        text = _THINK_RE.sub("", text).strip()

        self._usage["calls"] += 1
        self._usage["prompt_tokens"] += pt
        self._usage["completion_tokens"] += ct
        self._usage["seconds"] += elapsed
        self._log({"ts": time.time(), "model": self.name, "tag": tag, "messages": messages,
                   "output": text, "prompt_tokens": pt, "completion_tokens": ct,
                   "ms": round(elapsed * 1000), **self._retries})
        return text

    def usage(self) -> dict:
        return dict(self._usage)

    # ---------- 后端 ----------

    def _ollama(self, messages, temperature, max_tokens) -> tuple[str, int, int]:
        body = {
            "model": self.model, "messages": messages, "stream": False, "think": self.think,
            "options": {"temperature": temperature, "num_predict": max_tokens, "seed": config.SEED},
        }
        data = self._post(f"{config.OLLAMA_URL}/api/chat", body, headers={},
                          timeout=config.LLM_TIMEOUT_S)
        return (data["message"]["content"], data.get("prompt_eval_count", 0),
                data.get("eval_count", 0))

    def _openai_compatible(self, messages, temperature, max_tokens) -> tuple[str, int, int]:
        base_url, key_env = config.API_PROVIDERS[self.provider]
        key = os.environ.get(key_env)
        if not key:
            raise LLMError(f"未设置环境变量 {key_env}")
        body = {"model": self.model, "messages": messages, "temperature": temperature,
                "max_tokens": max_tokens, "stream": False}
        if self.provider == "siliconflow":
            body["enable_thinking"] = self.think     # Qwen3 系列的混合思考模型默认会思考
        data = self._post(f"{base_url}/chat/completions", body,
                          headers={"Authorization": f"Bearer {key}"})
        usage = data.get("usage") or {}
        return (data["choices"][0]["message"]["content"] or "", usage.get("prompt_tokens", 0),
                usage.get("completion_tokens", 0))

    def _post(self, url: str, body: dict, headers: dict,
              timeout: float | None = None) -> dict:
        """云端请求偶尔会在服务端卡住几十秒，超时短一些、立刻重发，比干等快得多。"""
        if timeout is None:
            timeout = config.LLM_API_TIMEOUT_S
        req = urllib.request.Request(
            url, data=json.dumps(body).encode("utf-8"), method="POST",
            headers={"Content-Type": "application/json", **headers})
        failures = rate_limited = network = 0
        while True:
            self._retries = {"retries": failures, "rate_limited": rate_limited, "network": network}
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", errors="replace")
                if e.code == 429:
                    # 限速：多并发时常见，等久一点再试，只会变慢，不丢这一局
                    rate_limited += 1
                    if rate_limited > config.LLM_RATE_LIMIT_RETRIES:
                        raise LLMError(f"{url} 持续限速（429）：{detail}") from e
                    time.sleep(min(config.LLM_RATE_LIMIT_MAX_WAIT_S, 2 ** rate_limited))
                    continue
                failures += 1
                if e.code < 500 or failures >= config.LLM_RETRIES:
                    raise LLMError(f"{url} 返回 {e.code}：{detail}") from e
            except (OSError, http.client.HTTPException) as e:
                if isinstance(e, TimeoutError) or "timed out" in str(e):
                    # 请求在服务端卡住：立刻重发
                    failures += 1
                    if failures >= config.LLM_RETRIES:
                        raise LLMError(f"无法连接 {url}：{e!r}") from e
                    continue
                # 连接被断开、SSL EOF 等（包括 urlopen 不会包装的 RemoteDisconnected）：偶尔一次立刻重发；
                # 连续出现多半是网络中断，单独计数、逐步等到 LLM_NETWORK_MAX_WAIT_S，撑过几分钟的断网
                network += 1
                if network > config.LLM_NETWORK_RETRIES:
                    raise LLMError(f"无法连接 {url}：{e!r}") from e
                if network > 1:
                    time.sleep(min(config.LLM_NETWORK_MAX_WAIT_S, 2 ** (network - 1)))
                continue
            time.sleep(2 ** failures)

    def _log(self, record: dict) -> None:
        if self.log_path is None:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
