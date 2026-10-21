# 页面精简 · 独立回测页 · 预测页 Web 训练改造计划（2026-10-20）

## 目标

1. **结构分析页**：固定使用默认「结构与量价」方法；剔除其他分析内容（Kronos、均线 MLP、同输入 L2、历史参考模型对照）与「已有回测成交（B/S）」部分；**不保留任何方法选项框**。
2. **全市场选股页**：同样固定「结构与量价」，剔除其余方法及相关参数控件；**不保留选项框**。
3. **方法回测**：从全市场选股页的 Tab 中迁出，单独建立「方法回测」页面（新路由 `#backtest` + 顶部导航）。
4. **预测与模型页**：增加 Web 训练模型入口；**默认 `auto_replace=True`**，新模型通过研究验收（效果高于当前）即自动替换生效参考模型。
5. 所有修改追加 AI 审计记录，并验证适用输入（项目约定）。

---

## 一、结构分析页（`#analysis`）精简

位置：[index.html](../web_dashboard/static/index.html) `view-analysis`（第 43–74 行）、[workbench.js](../web_dashboard/static/js/workbench.js)。

### 删除项（不保留选项框）

| 控件 | id / 位置 | 说明 |
|---|---|---|
| 分析内容下拉 | `#analysis-mode`（第 49 行 `.analysis-method-device`） | 整个下拉移除，方法固定 `structure`；`methodDefinitions` 在前端不再渲染选项 |
| 预测与评分参数 | `#analysis-method-options`（第 50 行） | 评分候选、历史窗口、预测交易日、采样路径、种子、预算、预测上限整块移除 |
| 模型方案 / 使用方式 / 模型选择 / 研究模型 / 检查点 | `#analysis-model-family`、`#analysis-usage-mode`、`#analysis-model-policy`、`#analysis-model`、`#analysis-checkpoint`（第 49 行） | 随预测方法一并移除 |
| 计算设备下拉 | `#analysis-device` | 结构与量价纯 CPU，无需设备选择，移除 |
| 已有回测 B/S 视图 | `#analysis-chart-content` 的 `account` 选项 + `#analysis-account-view` 整块（第 56 行：回测图 `#analysis-account-chart`、成交明细 `#analysis-account-trades`、`#analysis-account-result`、`#analysis-account-strategy`） | 图表内容固定为「行情与预测」→ 进一步简化为仅行情+结构；回测成交由新回测页承担 |
| 「用此股票回测」按钮 | `#open-account-analysis` | 不删除功能，改为跳转新回测页 `#backtest` 并带入当前股票 |
| 所选方法 B/S 图层 | `#method-layer-control`、`#layer-method` 及事件筛选 `#event-method-option` | 随方法体系移除；保留来源 B/S（结构方法自身产物） |
| 「定位方法 S」按钮 | `#chart-locate-method-s` | 随方法 B/S 移除 |

### 保留项

- 股票 / 起止日期 / 当前参考仓位 /「分析结构」「回到最新」「查看此股票预测」按钮；
- K 线周期切换、结构图层（均线、布林、筹码、分型、笔、中枢、背驰、威科夫、成交量）、来源 B/S、目标变化 B/S（属当前模型方案产出，先保留，见「待确认」）；
- 事件与依据面板、历史参考记录、仓位与风险参考卡。

### 前端逻辑调整（workbench.js）

- `selectedMethod('analysis')` 固定返回 `structure`；`updateResearchControls`、`refreshMethodModels`、`refreshResearch` 对 analysis 前缀不再触发。
- 分析请求不再携带预测/评分参数；后端 API 保持兼容（历史保存结果仍只读展示，`analysis-archive-note` 逻辑保留），新建计算仅 `structure`。

## 二、全市场选股页（`#scan`）精简

位置：`view-scan`（第 75–123 行）。

### 删除项

- `#scan-mode` 选股/回测方法下拉（第 79 行）→ 固定「结构与量价」，可替换为静态说明文本或不显示；
- `#scan-form` 内：`#scan-model-family`、`#scan-usage-mode`、`#scan-model-policy`、`#scan-model`、`#scan-checkpoint`、`#scan-device`、`#scan-method-options`（第 80 行）；
- 研究工具条 `#research-toolbar`（去训练模型 / 调整默认参数，第 96 行）及 `#scan-research-target-help`、`#scan-research-result` 中仅服务 research 方法的内容；
- 方法评估区块 `#scan-method-result`、`#scan-method-summary`、`#scan-compute-plan` 中预测预算描述。

### 保留项

- 历史起点 / 行情截止、完成后联动板块计算 `#scan-link-boards`、保存结果切换、候选清单与筛选、市场状态、原始结果明细、板块 Top30 Tab。

### 前端逻辑调整

- `selectedMethod('scan')` 固定 `structure`；`chooseScanMethod`、`adoptScanContext` 等暴露给外部的接口保留但只接受 `structure`（历史看板跳转兼容）。

## 三、新建「方法回测」页（`#backtest`）

### 结构

- `index.html` 导航在「全市场选股」与「我的关注」之间新增 `<a href="#backtest" data-route="backtest">方法回测</a>`；
- 新增 `<section id="view-backtest" class="view">`，整体迁入现 `scan-backtest-panel`（第 107–112 行）内容：
  - `market-backtest-intro` 介绍区；
  - `#market-backtest-form`（回测股票 1–10 只、起止日期、优先查看方法、配置回测按钮、打开模拟账户链接）；
  - `#market-backtest-state`、`#market-backtest-results`（已保存回测账户）。
- 扫描页 Tab 条移除 `#scan-backtest-tab`（第 77 行），扫描页只剩「全市场回测」「板块 Top30」两个 Tab；页标题视情况从「全市场回测与选股」改回「全市场选股」。

### 逻辑调整

- `workbench.js` `parseRoute()` 合法视图列表加入 `backtest`（第 208 行）；`route()` 中 backtest 路由激活时刷新已保存回测账户列表；
- [market_workspace.js](../web_dashboard/static/js/market_workspace.js)：backtest 面板初始化与 Tab 切换逻辑改为独立路由激活；`[board_panel.js](../web_dashboard/static/js/board_panel.js)` 中对 `scan-backtest` 的引用同步更新；
- 「用此股票回测」（分析页）与「将所选带入回测」（关注页，`#watchlist-backtest-selected`）统一跳转 `#backtest` 并预填股票池；
- `market_workspace.css`、`layout.css` 中 backtest 相关样式随节点迁移，无需重写。

## 四、预测与模型页（`#simulation`）增加 Web 训练

位置：`view-simulation`（第 142–149 行）、[light_research.js](../web_dashboard/static/js/light_research.js)、[training.js](../web_dashboard/static/js/training.js)。

### 现状

- 页内已有「均线模型与轻量评分」训练（`#light-train`，股票池 ≤20 只的评分候选训练）；
- 完整模型训练在独立 `#training` 页，后端参数 `auto_replace` 默认已为 `True`（[model_training_center.py:130](../services/model_training_center.py)），通过研究验收即自动替换生效参考模型。

### 改造

1. 在预测与模型页新增「模型训练」卡片（复用 training.js 的渲染能力）：
   - 「检查训练计划 / 开始完整训练」按钮，参数全部取 `#parameters` 保存的个人默认；
   - 训练与复核任务摘要（进行中状态、进度）；
   - 当前生效参考模型 + 最近自动替换事件（`/api/training/status`、`/api/training/selection-events`）。
2. **自动替换默认开启且不提供关闭项**：Web 提交训练时固定 `auto_replace=True`；验收未通过（效果不高于当前）时保留现模型并展示阻断原因。
3. `#training` 独立页保留为「训练详情与历史」，预测页卡片提供跳转链接；后续如确认冗余再退役（不在本次范围）。

## 五、实施顺序

1. 新建 `#backtest` 页与路由，迁移回测面板 → 验证回测入口全链路；
2. 结构分析页精简（固定 structure、删回测成交视图）；
3. 全市场选股页精简（固定 structure）；
4. 预测与模型页训练卡片 + auto_replace 默认替换展示；
5. 更新测试、追加 AI 审计。

## 六、测试与审计

- 更新受影响 UI 测试：
  - [test_market_workspace_ui.py](../tests/test_market_workspace_ui.py)（scan-backtest Tab 断言 → 改为 backtest 路由）；
  - [test_reference_bs_position_ui.py](../tests/test_reference_bs_position_ui.py)（方法下拉断言 → 固定 structure）；
  - [test_current_training_ui.py](../tests/test_current_training_ui.py)（训练页断言，预测页训练卡片新增断言）；
  - [test_watchlist_accounts_ui.py](../tests/test_watchlist_accounts_ui.py)（带入回测跳转目标）。
- 新增：预测页训练卡片渲染与 `auto_replace` 固定提交的测试。
- 按项目约定在 `knowledge_base/04_AI_Changes/2026/10/` 追加 AI 审计记录（变更说明 + 适用输入验证）。
- 人工验证清单：五个导航页可打开；分析与扫描页无方法选项框；回测页可配置并读取已保存账户；预测页可发起训练且完成后生效模型按验收结果自动替换或保留。

## 七、已确认决策（2026-10-20 用户确认）

1. **目标变化 B/S 图层**（`#layer-signals`）与「参考买卖点与每股仓位」产出**保留**在结构分析图上；
2. 扫描页标题由「全市场回测与选股」**改回「全市场选股」**；
3. 历史保存的 Kronos/MLP 方法结果**保留只读浏览**，保存结果列表**默认只保留最近 7 天**（更早的结果不出现在「切换保存结果」列表，可经既有清理流程处理）。
