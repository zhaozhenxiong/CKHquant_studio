# ICT 事件集成进「结构与量价」计划（2026-10-20）

来源：https://github.com/carreypro/ict-trading-model （MIT）。实现时参考其
`ict_scan.py` 规则实现、`ict-model.md` 概念定义、`output-contract.md` 输出契约（本地参考副本不随发行公开）。

## 目标

把 ICT（Inner Circle Trader）流动性/结构事件作为**第三个原生证据族**并入「结构与量价」方法
（现有两族：structure 结构、wyckoff 量价），同步更新所有展示与消费「结构与量价」的地方。
ICT 标签是价格行为假设，不构成机构行为证明或收益承诺（沿用来源仓库的风险声明）。

## 因果性适配（关键）

原扫描器 `ict_scan.py` 对整段数组做一次扫描，`build_candidate` 使用未来 K 线
（lookahead、retest 前向扫描）。KHQuant 原生证据要求**逐日因果、首次可见即不可变**，
因此只移植其规则与阈值，改写为逐日状态机：

- 摆动点（swing）：宽度 2，于枢轴右侧第 2 根 K 线收盘才确认可见；
- 严格 FVG：第三根 K 线收盘确认；
- 流动性清扫（sweep）：当根 K 线收盘确认（下穿前低收回=多方 SSL sweep；镜像为空方）；
- 位移+FVG 匹配、MSS 收盘突破、回撤/失效/目标先于回撤（no-trade）：
  各自在发生的当日转化为事件，状态机沿 bar 推进；
- 参数默认值与来源一致：swing_width=2、sweep_lookback=80、setup_lookahead=12、
  atr_period=14、body×1.5、range×1.0 ATR、净 R:R≥2；
- 日线 A 股无盘内时段：不采用纽约时段窗口，会话字段固定 `daily`；
- 输入不合格（来源/成交量/日历缺口）当日事件 input_eligible=false 并失效活跃支撑，
  与 structure/wyckoff 两族一致。

事件类型：`ict_sweep`（候选，待确认）、`ict_setup`（confirmed/no-trade 时确认）、
`ict_setup_invalidated`（多方失效→SELL，空方失效→BUY，镜像结构失效规则）。

## 改动面

### 后端

1. `services/czsc_ict_events.py`（新增，含 MIT 归属）：逐日 ICT 状态机，
   输出 facts/evaluations/daily_events，形状对齐 `_structure_evidence`/`_wyckoff_evidence`；
   `ICT_SCHEMA_HASH` 参与语义哈希。
2. `services/czsc_native_evidence.py`：`NATIVE_SEMANTICS` 增加 `event_ict` 段
   （规则、阈值、因果契约）→ schema_hash 自动失效旧缓存；`build_native_evidence`
   调用 `_ict_evidence`，输出增加 `ict_events`，`events` 合并三族，
   `evaluations` 行增加 `ict` 键，frame 增加 `native_ict_*` 列。
3. `services/czsc_native_cache.py`：`_OUTPUT_KEYS` 与 `_inspect_blobs` 增加 `ict_events`。
4. `services/board_native_summary.py`：`sources` 增加 `ict`，`_evaluation` 汇总第三族，
   `NATIVE_CODE_FILES` 增加新文件。
5. `services/reference_runtime.py` / `services/czsc_trend_runtime.py`：
   `_source_reference_events` 来源集合加 `ict`（成为来源 B/S 参考点）；
   source_label 加 `ICT`；agents 循环加 `ict`；顶层带出 `ict_events`；
   `_runtime_identity` 文件清单加 `services/czsc_ict_events.py`。
6. `services/czsc_market_history.py`：`raw_events` 合并 `ict_events`（市场历史事件流）。

### 看板/API

7. `web_dashboard/chart_evidence_trend.py`：`ict_events` 可见性裁剪、参考价补齐、
   agents 循环与统计加 `ict`；`out["ict_events"]` 与 wyckoff 对齐。

### 前端

8. `web_dashboard/static/js/ict_markers.js`（新增）：仿 `wyckoff_markers.js` 的周期
   投影/分组/确认计数，形状用 diamond 区分。
9. `index.html`：图层加 `layer-ict`（ICT 流动性事件）；引入 `ict_markers.js`。
10. `workbench.js`：renderAnalysis 构建 ICT 标记并并入 markerGroups；popup 分组 kind
    加 `ict`；`readableEvent` 来源/类型字典加 ICT；图层切换列表加 `ict`；
    图例/语义说明文案同步（结构与量价=结构+量价+ICT 三族）。
11. `chart_evidence.js`：弹窗条目渲染 ICT 证据（清扫/位移/FVG/MSS/R:R/失效）。
12. 验证器与安装探针：`validate_czsc_workbench.py` literal ids 自动覆盖；
    `verify_views_installation.py` 层级探针补 `layer-ict`。

### 测试与审计

13. 新增 `tests/test_czsc_ict_events.py`（状态机单测：移植 `test_ict_scan.py` 场景 +
    因果性：未来数据不可见、首次可见不可变、输入缺口失效）。
14. 更新原生证据/缓存/看板/参考运行时的既有测试契约（三族）。
15. 前端 `tests/test_ict_markers_ui.py`（图层开关、投影、弹窗）。
16. 全量测试 + `validate_czsc_workbench` 通过后，按项目规则追加
    `knowledge_base/04_AI_Changes/2026/10/` 审计记录（独立于 Phase A 记录）。

## 明确不做

- 不引入纽约时段/盘内会话规则（日线无对应概念）；
- 不改变结构/量价两族既有事件与分数；
- 不给 ICT 事件独立方向权重进参考目标计算（与 wyckoff 一样仅作来源参考点与证据）；
- 不回填历史：缓存经 schema_hash 自然失效后按新契约重算。
