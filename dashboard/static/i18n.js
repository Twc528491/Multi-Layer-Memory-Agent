/* Bilingual (Chinese / English) i18n Module for Memory Agent Observatory */

window.I18N = (() => {
  const STORAGE_KEY = "obs_lang";
  let currentLang = localStorage.getItem(STORAGE_KEY) || "zh";
  if (currentLang !== "zh" && currentLang !== "en") currentLang = "zh";

  const DICT = {
    zh: {
      brand_title: "记忆智能体观测台",
      brand_sub: "图记忆 · 巩固与回放门禁 · 多智能体消融分析",
      run_label: "实验",
      auto_15s: "15秒自动刷新",
      refresh: "刷新",
      tab_perf: "性能与消融",
      tab_graph: "记忆图谱浏览器",
      tab_consolidation: "巩固与门禁成本",
      tab_replay: "同题轨迹回放",
      tab_extensions: "扩展专页 (LSH / 多Agent)",

      status_completed: "已完成",
      status_running: "运行中",
      status_partial: "部分数据",

      // Tab 1
      perf_succ_title: "测试成功率 (95% 置信区间)",
      perf_succ_sub: "各消融配置在测试集上的通过率及 Wald 95% CI 误差棒",
      perf_eff_title: "效率与行为指标",
      perf_eff_sub: "平均步数、测试 Token 消耗与无效/重复动作率对比",
      eff_steps: "步数",
      eff_tokens: "Token",
      eff_rates: "无效 / 重复率",
      perf_matrix_title: "6 类任务家族通过矩阵",
      perf_matrix_sub: "ALFWorld 六类任务的通过数与记忆覆盖率",
      perf_fail_title: "结果归因分布",
      perf_fail_sub: "成功与各类失败原因占比（100% 堆叠）",
      perf_stream_title: "训练流学习曲线",
      perf_stream_sub: "累计成功率与最近 5 局滑动成功率（含巩固检查点）",
      perf_gsm_title: "GSM8K 跨环境学习曲线",
      perf_gsm_sub: "本地 0.8B / 2B 模型在不同检查点 (0 → 30 → 60) 表现",
      perf_cross_title: "跨实验横向对比",
      perf_cross_hint: "（点击展开或切换实验）",
      perf_cross_badge: "全部实验",

      kpi_best_succ: "最高成功率 ({cfg})",
      kpi_avg_steps: "平均步数（全部测试题）",
      kpi_test_tokens: "测试总 Token",
      kpi_coverage: "记忆覆盖与进度",
      kpi_vs: "对比 {cfg}",
      kpi_ok_steps: "成功均步 {steps}",
      kpi_test_eps: "{done}/{target} 测试局",

      // Tab 2 Graph
      graph_view: "视角",
      preset_core: "核心子图",
      preset_rules: "规则与修复链",
      preset_locations: "空间位置关系",
      preset_full: "完整全图",
      trie_placeholder: "Trie 前缀搜索：ca, fr, clean...",
      filters_open: "筛选 ▾",
      filters_close: "筛选 ▴",
      edge_types: "边类型",
      node_kinds: "节点类型",
      min_weight: "最小关系权重",
      legend_succ_exp: "成功经验",
      legend_fail_exp: "失败经验",
      legend_rule: "规则",
      legend_concept: "概念",
      legend_hint: "拖拽节点 · 滚轮缩放 · 点击查看详情 · Esc 重置",
      btn_fit: "自适应",
      btn_tidy: "重排",
      btn_labels: "标签",
      graph_stats: "显示 {visN}/{totN} 节点 · {visE}/{totE} 边 ({preset})",
      inspector_placeholder: "点击图谱节点或使用 Trie 搜索查看详情。",
      inspector_overview: "图谱概览",
      inspector_nodes: "节点数",
      inspector_edges: "边数",
      inspector_source: "来源",
      inspector_rules: "已采纳规则 ({n})",
      inspector_fixes: "失败 → 修复链 ({n})",
      inspector_relations: "高频空间关系 (found_at)",
      inspector_back: "← 返回概览",
      inspector_reflection: "失败反思：",
      inspector_traj: "存储动作轨迹 ({n} 步)",
      inspector_neighbors: "图邻域连接 ({n})",

      // Tab 3 Consolidation & Stage Costs
      stage_title: "四阶段全生命周期成本拆解",
      stage_sub: "训练流 vs 巩固总结 vs 巩固回放门禁 vs 在线测试",
      stage_tokens_btn: "Token 开销",
      stage_ms_btn: "时间耗时",
      amort_title: "离线巩固成本 vs 在线测试摊销收益",
      amort_sub: "对比 no_demo 基线的单题节省与回本测试题数",
      cons_dyn_title: "巩固动力学与规模演化",
      cons_dyn_sub: "各轮巩固前后条目数、合并、门禁通过/拦截与剪枝",
      imp_title: "重要性评分与堆剪枝审计",
      simulate_prune: "模拟剪枝",
      keep_ratio: "保留比例",
      val_title: "回放门禁规则验证审计",
      val_sub: "每条候选规则均在来源错题上对比有/无规则回放后才决定准入",
      filter_all: "全部",
      filter_passed: "已通过",
      filter_rejected: "被拦截",
      strong_title: "强模型 vs 弱模型巩固对比",
      strong_sub: "相同回放门禁下弱总结器与强总结器对比",

      stage_train: "训练流 (Train)",
      stage_summarize: "巩固: 规则总结",
      stage_validate: "巩固: 回放门禁",
      stage_test: "测试评估 (Test)",
      amort_saved_tok: "单题节省 Token",
      amort_saved_steps: "单题节省步数",
      amort_offline_cost: "离线巩固总开销",
      amort_breakeven: "回本测试题数",
      amort_note: "回放门禁采用单线程验证，是离线耗时大头；多 Agent 并行（specialized_agent_{0..2}）可分片加速巩固阶段。",
      passed_gate: "门禁通过",
      rejected_gate: "门禁拦截",

      // Tab 4 Replay
      replay_ep: "测试 / 训练题",
      replay_left: "左侧配置",
      replay_right: "右侧配置",
      replay_prompt_title: "第 1 步注入的记忆提示词",
      replay_prompt_sub: "从模型请求日志中提取的规则、相似历史轨迹与图位置提示",
      btn_collapse: "收起",
      btn_expand: "展开",
      btn_prev: "◀ 上一步",
      btn_play: "▶ 播放",
      btn_pause: "⏸ 暂停",
      btn_next: "下一步 ▶",
      btn_end: "末尾 ⏭",
      sync_scroll: "同步滚动",
      step_word: "第",
      mem_injected: "已注入记忆",
      mem_zero: "无记忆基线",
      rules_learned: "已习得规则 ({n})",
      graph_hints: "图位置提示 ({n})",
      similar_tasks: "相似历史任务 ({n})",

      // Tab 5 Extensions
      ext_lsh_btn: "Extra 1 · CosineLSH 近似检索",
      ext_ma_btn: "Extra 2 · 多 Agent 共享与共识",
      lsh_scale_title: "规模扩展延迟：CosineKNN vs CosineLSH",
      lsh_scale_sub: "N=1k..20k (dim=4096, k=6) 平均查询延迟、加速比与 Recall@6",
      lsh_tradeoff_title: "加速比 vs Recall@6 权衡散点图",
      lsh_tradeoff_sub: "表数 (T)、哈希位数 (B) 与多探针 (Multi-Probe) 参数扫描 (N=10k)",
      lsh_tradeoff_x: "相对暴力 KNN 加速比 (N=10,000, dim=4096)",
      lsh_real_title: "真实 4096 维 ALFWorld 向量评估",
      lsh_e2e_title: "端到端 ALFWorld LSH 实测验证",
      lsh_e2e_sub: "no_demo vs full_memory (暴力KNN) vs full_lsh (LSH)",
      ma_ab_title: "场景 A & B：并行共享覆盖率与抗投毒测试",
      ma_ab_sub: "正常分工命中率提升 & 3 诚实 vs 1 故障投毒抗攻击对比",
      ma_c_title: "场景 C：多数派误导下的多轮实证翻盘曲线",
      ma_c_sub: "3 误导者 (胜率 0.25) vs 1 正确少数派 (胜率 0.90)，第 0..12 轮真理率演化",
      ma_alf_title: "真实多 Agent ALFWorld 实验",
      ma_alf_sub: "8 组臂对比（单 Agent vs 均衡/专精分片 + VC / CRDT / 实证共识）",
    },

    en: {
      brand_title: "Memory Agent Observatory",
      brand_sub: "Graph Memory · Consolidation & Replay Gate",
      run_label: "Run",
      auto_15s: "Auto 15s",
      refresh: "Refresh",
      tab_perf: "Performance & Ablation",
      tab_graph: "Memory Graph Explorer",
      tab_consolidation: "Consolidation & Gating",
      tab_replay: "Episode Replay",
      tab_extensions: "Extensions",

      status_completed: "COMPLETED",
      status_running: "RUNNING",
      status_partial: "PARTIAL",

      perf_succ_title: "Success Rate (95% CI)",
      perf_succ_sub: "Test pass rate across configurations",
      perf_eff_title: "Efficiency & Error Rates",
      perf_eff_sub: "Steps, tokens, and invalid/repeat rates",
      eff_steps: "Steps",
      eff_tokens: "Tokens",
      eff_rates: "Invalid / Repeat",
      perf_matrix_title: "Task-Type Matrix",
      perf_matrix_sub: "Pass counts across 6 ALFWorld task families",
      perf_fail_title: "Outcome Attribution",
      perf_fail_sub: "Success vs failure mode distribution",
      perf_stream_title: "Stream Learning Trajectory",
      perf_stream_sub: "Cumulative & rolling-5 rate with consolidation checkpoints",
      perf_gsm_title: "GSM8K Cross-Env Curves",
      perf_gsm_sub: "Local 0.8B / 2B checkpoints (0 → 30 → 60)",
      perf_cross_title: "Cross-Experiment Comparison",
      perf_cross_hint: "(click to expand or switch runs)",
      perf_cross_badge: "All Runs",

      kpi_best_succ: "Best Success Rate ({cfg})",
      kpi_avg_steps: "Avg Steps (All Test Tasks)",
      kpi_test_tokens: "Total Test Tokens",
      kpi_coverage: "Memory Coverage & Progress",
      kpi_vs: "vs {cfg}",
      kpi_ok_steps: "ok {steps}",
      kpi_test_eps: "{done}/{target} test episodes",

      graph_view: "View",
      preset_core: "Core",
      preset_rules: "Rules & Fixes",
      preset_locations: "Locations",
      preset_full: "Full",
      trie_placeholder: "Trie prefix: ca, fr, clean...",
      filters_open: "Filters ▾",
      filters_close: "Filters ▴",
      edge_types: "Edge Types",
      node_kinds: "Node Kinds",
      min_weight: "Min Relation Weight",
      legend_succ_exp: "Success Exp",
      legend_fail_exp: "Fail Exp",
      legend_rule: "Rule",
      legend_concept: "Concept",
      legend_hint: "Drag · Scroll zoom · Click node to inspect · Esc reset",
      btn_fit: "Fit",
      btn_tidy: "Tidy",
      btn_labels: "Labels",
      graph_stats: "Showing {visN}/{totN} nodes · {visE}/{totE} edges ({preset})",
      inspector_placeholder: "Select a node or search via Trie to inspect details.",
      inspector_overview: "Graph Overview",
      inspector_nodes: "Nodes",
      inspector_edges: "Edges",
      inspector_source: "Source",
      inspector_rules: "Admitted Rules ({n})",
      inspector_fixes: "Failure → Fix Links ({n})",
      inspector_relations: "Top Spatial Relations (found_at)",
      inspector_back: "← Overview",
      inspector_reflection: "Reflection:",
      inspector_traj: "Stored Trajectory ({n} actions)",
      inspector_neighbors: "Graph Neighbors ({n})",

      stage_title: "4-Stage Lifecycle Cost Breakdown",
      stage_sub: "Train vs Consolidate (Summarize + Validate Gate) vs Test",
      stage_tokens_btn: "Tokens",
      stage_ms_btn: "Wall-Clock",
      amort_title: "Offline Consolidation vs Online Savings",
      amort_sub: "One-time consolidation amortization against no_demo baseline",
      cons_dyn_title: "Consolidation Dynamics",
      cons_dyn_sub: "Memory size transitions, merges, gate decisions, and pruning",
      imp_title: "Importance Score & Pruning",
      simulate_prune: "Simulate Prune",
      keep_ratio: "Keep",
      val_title: "Replay-Gated Rule Validation",
      val_sub: "Candidate rules replayed on source tasks before admission",
      filter_all: "All",
      filter_passed: "Passed",
      filter_rejected: "Rejected",
      strong_title: "Strong vs Weak Consolidator Comparison",
      strong_sub: "Weak summarizer vs Strong summarizer under identical replay gate",

      stage_train: "Train (Stream)",
      stage_summarize: "Consolidate: Summarize",
      stage_validate: "Consolidate: Validate Gate",
      stage_test: "Test (Eval)",
      amort_saved_tok: "Tokens Saved / Test Task",
      amort_saved_steps: "Steps Saved / Task",
      amort_offline_cost: "Offline Consolidation Cost",
      amort_breakeven: "Break-Even Test Horizon",
      amort_note: "Replay validation runs single-threaded offline and accounts for the largest wall-clock slice; parallel multi-agent workers (specialized_agent_{0..2}) shard and accelerate this phase.",
      passed_gate: "PASSED GATE",
      rejected_gate: "REJECTED BY GATE",

      replay_ep: "Episode",
      replay_left: "Left",
      replay_right: "Right",
      replay_prompt_title: "Step-1 Injected Memory Prompts",
      replay_prompt_sub: "Rules, similar trajectories, and spatial hints extracted from logs",
      btn_collapse: "Collapse",
      btn_expand: "Expand",
      btn_prev: "◀ Prev",
      btn_play: "▶ Play",
      btn_pause: "⏸ Pause",
      btn_next: "Next ▶",
      btn_end: "End ⏭",
      sync_scroll: "Sync Scroll",
      step_word: "Step",
      mem_injected: "Memory Injected",
      mem_zero: "Zero Memory",
      rules_learned: "Rules Learned ({n})",
      graph_hints: "Graph Hints ({n})",
      similar_tasks: "Similar Past Tasks ({n})",

      ext_lsh_btn: "Extra 1 · CosineLSH Retrieval",
      ext_ma_btn: "Extra 2 · Multi-Agent Sharing & Consensus",
      lsh_scale_title: "Scale Latency: CosineKNN vs CosineLSH",
      lsh_scale_sub: "Mean query latency (ms), speedup, and Recall@6 across N=1k..20k (dim=4096)",
      lsh_tradeoff_title: "Speedup vs Recall@6 Tradeoff",
      lsh_tradeoff_sub: "Parameter sweep over tables (T), hash bits (B), and multi-probe (N=10k)",
      lsh_tradeoff_x: "Speedup vs Brute-Force KNN (N=10,000, dim=4096)",
      lsh_real_title: "Real 4096-d ALFWorld Embeddings Eval",
      lsh_e2e_title: "End-to-End ALFWorld LSH Verification",
      lsh_e2e_sub: "no_demo vs full_memory (KNN) vs full_lsh (LSH)",
      ma_ab_title: "Scenarios A & B: Parallel Sharing & Noise Resistance",
      ma_ab_sub: "Coverage/Hit-rate gain & 3-honest vs 1-faulty resistance",
      ma_c_title: "Scenario C: Majority-Wrong Recovery Curve",
      ma_c_sub: "3 misled (p=0.25) vs 1 correct minority (p=0.90) over rounds 0..12",
      ma_alf_title: "Real Multi-Agent ALFWorld Experiments",
      ma_alf_sub: "8-arm comparison (single vs balanced/specialized multi-agent with VC / CRDT / Empirical)",
    },
  };

  function getLang() {
    return currentLang;
  }

  function setLang(lang) {
    if (lang !== "zh" && lang !== "en") return;
    currentLang = lang;
    localStorage.setItem(STORAGE_KEY, lang);
    document.documentElement.setAttribute("lang", lang === "zh" ? "zh-CN" : "en");
    applyStaticTranslations();
  }

  function t(key, params = {}) {
    const table = DICT[currentLang] || DICT.en;
    let str = table[key] ?? DICT.en[key] ?? key;
    for (const [k, v] of Object.entries(params)) {
      str = str.replaceAll(`{${k}}`, String(v));
    }
    return str;
  }

  function applyStaticTranslations() {
    document.querySelectorAll("[data-i18n]").forEach((el) => {
      const key = el.getAttribute("data-i18n");
      if (key) el.textContent = t(key);
    });
    document.querySelectorAll("[data-i18n-placeholder]").forEach((el) => {
      const key = el.getAttribute("data-i18n-placeholder");
      if (key) el.setAttribute("placeholder", t(key));
    });
    document.querySelectorAll("#langSwitch .seg-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.lang === currentLang);
    });
  }

  return { getLang, setLang, t, applyStaticTranslations };
})();
