"""全部常量（三人共用）。数值都是架构文档中的初始值，调参只改这里。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

SEED = 0

# ---------- 模型（2.3） ----------
OLLAMA_URL = "http://localhost:11434"
AGENT_MODEL = "qwen3.5:4b"            # 由第 1 周试跑决定
STRONG_MODEL = "deepseek-v4-flash"    # 消融对照、上限参照
# 云端服务商：名称 -> (OpenAI 兼容接口地址, 存放 API key 的环境变量名)
API_PROVIDERS = {
    "deepseek": ("https://api.deepseek.com/v1", "DEEPSEEK_API_KEY"),
    "siliconflow": ("https://api.siliconflow.cn/v1", "SILICONFLOW_API_KEY"),
}
TEMPERATURE = 0
MAX_TOKENS = 512
LLM_TIMEOUT_S = 300                # 本地 Ollama：第一次加载模型可能很慢
LLM_API_TIMEOUT_S = 60             # 云端接口：正常几秒返回，超时就重发
LLM_RETRIES = 4
LLM_RATE_LIMIT_RETRIES = 8      # 429 单独计数，等待 2、4、8…秒，最长 LLM_RATE_LIMIT_MAX_WAIT_S
LLM_RATE_LIMIT_MAX_WAIT_S = 30
LLM_NETWORK_RETRIES = 12         # 连接断开 / SSL EOF 单独计数，等待 2、4、8…秒，最长 LLM_NETWORK_MAX_WAIT_S，合计约 4 分钟
LLM_NETWORK_MAX_WAIT_S = 30
EMBED_MODEL = "Qwen/Qwen3-Embedding-8B"
EMBED_DIM = 4096

# ---------- 工作栈（4.2） ----------
GSM8K_MAX_ATTEMPTS = 3
ALFWORLD_MAX_STEPS = 50

# ---------- MemoryEntry（4.1） ----------
RELEVANCE_INIT = 1.0
RELEVANCE_HIT_SUCCESS = 0.1
RELEVANCE_HIT_FAIL = -0.05
RELEVANCE_DECAY = 0.95

# ---------- 图（4.4） ----------
SIMILAR_EDGE_THRESHOLD = 0.8
SIMILAR_EDGE_MAX = 3
FIXED_BY_MAX = 3

# ---------- 巩固（4.7） ----------
CONSOLIDATE_EVERY = 50
MERGE_THRESHOLD = 0.97
SUMMARIZE_MAX_CATEGORIES = 5
SUMMARIZE_MIN_NEW = 3
VALIDATE_MAX_TASKS = 5
PRUNE_KEEP_RATIO = 0.8
MEMORY_CAPACITY = 3000
RULE_MIN_RELEVANCE = 0.3
IMPORTANCE_OUTCOME_BIAS = 0.2
PRUNE_MIN_EXPERIENCES = 30
FAILURE_OUTCOME_WEIGHT = 0.3

# ---------- 检索与提示词（5.3） ----------
RETRIEVE_K = 3                 # 由 P1 确定
PROMPT_MAX_RULES = 2
PROMPT_MAX_EXPERIENCES = 3
PROMPT_MAX_TOKENS = 4000
ALFWORLD_HISTORY_STEPS = 15
ALFWORLD_MAX_TRAJECTORIES = 2
ALFWORLD_RETRIEVE_K = 6         # 多取几条，从中挑出成功轨迹和失败反思
ALFWORLD_ACT_MAX_TOKENS = 192   # 每一步的输出：一句 Think 加一行 Action；太小会在写出 Action 前被截断
ALFWORLD_MIN_DEMO_OUTCOME = 0.70   # 优先只展示 <=30 步的高效成功轨迹；无高效轨迹时才退回 1 条慢速成功轨迹

# ---------- 数据规模与评测（2.1、2.2、8.2） ----------
GSM8K_STREAM_SIZE = 1000
GSM8K_TEST_SIZE = 200
GSM8K_EVAL_EVERY = 200
ALFWORLD_STREAM_SIZE = 200
ALFWORLD_EVAL_EVERY = 50

# ---------- 消融开关（8.1） ----------
USE_RULES = True
USE_REFLECTION = True
USE_GRAPH_HOP = True
USE_TRIE = True
WORKING_MEMORY = ""            # ALFWorld 工作记忆："" 不用，"alfworld" 位置表，"generic" 通用版；确认后再定默认值

# ---------- LSH 向量索引开关（Extra 1） ----------
USE_LSH = False                # 默认关闭以保持向后兼容；开启后用 CosineLSH 替代暴力 CosineKNN
LSH_NUM_TABLES = 16            # 哈希表数量 L
LSH_HASH_BITS = 10             # 每张表超平面位数 b（每表 2^b = 1024 桶）
LSH_MULTI_PROBE = True         # 开启最小间隔 1-bit multi-probe 提升召回率
