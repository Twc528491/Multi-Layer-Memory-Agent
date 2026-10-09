"""测试用的假数据和假 LLM，不需要下载数据集、不需要 Ollama。"""
from __future__ import annotations

from envs.gsm8k_env import GSM8KEnv

TRAIN = [
    {"question": "Tom has 3 apples and buys 4 more. How many apples does he have?",
     "answer": "3+4=<<3+4=7>>7\n#### 7"},
    {"question": "A shirt costs $20 and is sold at a 25% discount. What is the price?",
     "answer": "20*0.25=<<20*0.25=5>>5 off\n20-5=<<20-5=15>>15\n#### 15"},
    {"question": "A car drives at 60 mph for 2 hours. What distance does it travel?",
     "answer": "60*2=<<60*2=120>>120\n#### 120"},
    {"question": "Sara earns $1,200 per month. How much does she earn in 2 months?",
     "answer": "1200*2=<<1200*2=2400>>2400\n#### 2,400"},
    {"question": "A rectangle is 3 by 5. What is its area?",
     "answer": "3*5=<<3*5=15>>15\n#### 15"},
]
TEST = [
    {"question": "Ann has 2 pens and gets 5 more. How many pens does she have?",
     "answer": "2+5=<<2+5=7>>7\n#### 7"},
    {"question": "A shirt costs $20 and is sold at a 25% discount. What is the price?",   # 与训练集重复
     "answer": "#### 15"},
    {"question": "Ben reads 10 pages a day. How many pages in 3 days?",
     "answer": "10*3=<<10*3=30>>30\n#### 30"},
]


def make_env() -> GSM8KEnv:
    return GSM8KEnv({"train": [dict(r) for r in TRAIN], "test": [dict(r) for r in TEST]})


class FakeLLM:
    """按顺序返回预设的回复；回复用完后重复最后一条。记录收到的全部消息。"""

    def __init__(self, replies: list[str]):
        self.replies = list(replies)
        self.calls: list[tuple[str, list[dict]]] = []

    def chat(self, messages, temperature=0, max_tokens=512, tag=""):
        self.calls.append((tag, messages))
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]

    def usage(self) -> dict:
        return {"calls": len(self.calls), "prompt_tokens": 10 * len(self.calls),
                "completion_tokens": 5 * len(self.calls), "seconds": 0.0}
