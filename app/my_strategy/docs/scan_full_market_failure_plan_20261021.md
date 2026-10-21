# 全市场选股失败根因与修复计划（2026-10-21）

## 一、失败现象与根因（已用落库证据证实）

**现象**：2026-10-21 18:13 的全市场扫描（job `2f1b6a50a87e454fbeb90c089d9ad5df`，run `20261021-181355-...-trend-consensus-scan-...`）处理到 49/5226 时已有 **48 只失败**，用户取消。而 10-20 用 308 只显式股票池、截止 2026-10-19 的扫描 308/308 成功。

**根因链**（每一环都有落库证据）：

1. 本地原始库全市场行情只完整到 **2026-10-19（5212 只）**；10-20、10-21 两个交易日各只有 **1 只**股票有数据：
   - `stock_daily_normalized` 按日统计：10-21→1 只，10-20→1 只，10-19→5212 只。
   - 原因：今天 17:04 的"行情更新"任务 spec 为 `symbols=["000001.SZ"]`，是**单股更新**，不是全市场更新。
2. 这只 000001.SZ 把库里 `MAX(date)` 抬到了 2026-10-21。扫描目标日由 [czsc_adapter.py:176](my_strategy/adapters/czsc_adapter.py#L176) 的 `latest_market_date(end)` 决定，其实现是 `SELECT MAX(date) ... WHERE date <= end`——**对覆盖度完全盲**：任何一只股票有更新日期，全市场扫描目标日就被抬到那一天。
3. 扫描 worker [trend_strategy.py:220](my_strategy/web_dashboard/trend_strategy.py#L220) 对每只股票硬性要求"最后观测日 == 目标日"，于是 5225 只全部抛错。取消前落库的逐股失败记录原文：
   - `ValueError: 行情缺少扫描日 2026-10-21，标的最后日期为 2026-10-19`（000002.SZ 等，共 1440 条事实行）
4. 组合方法扫描路径 [analysis_methods.py:247](my_strategy/services/analysis_methods.py#L247) 的 `target_date()` 用同一个 `latest_market_date`，有同样盲点。
5. 同类盲点还存在于 [board_fluent.py:50](my_strategy/services/board_fluent.py#L50) `latest_qualified_price_date()`（对每股 MAX(date) 再取 max），影响板块联动日期判定。

**一句话**：不是扫描器坏了，是"单股更新把扫描目标日抬到全市场没有数据的日期"，每只股票各失败一次，看起来就是"全市场选股一直失败"。

## 二、立即恢复（不改代码，今天就能用）

- **方案 A（立即可用）**：扫描页"行情截止"改为 **2026-10-19**（最后完整覆盖日），全市场扫描立即正常。
- **方案 B（要最新日）**：数据与任务页运行全市场行情更新（**股票池留空**），补齐 10-20/10-21 两个交易日（只是 2 天增量，远快于全量历史同步），完成后再用默认截止日扫描。注意：更新日志里出现过 `WinError 10057` 网络错误与"服务器无应答"（metadata 刷新失败），若全量更新失败先看网络/数据源状态。

## 三、代码修复（防止"单股更新劫持全市场目标日"复发）

### 1. 新增覆盖感知的目标日函数（核心修复）

在 `my_strategy/adapters/czsc_adapter.py` 的 `latest_market_date` 旁新增：

```python
def covered_market_date(end=None, *, db_path=None, lookback=15, min_coverage=0.9):
    """返回最近 <=end 的"覆盖完整"行情日及覆盖信息。

    查最近 lookback 个日期的 COUNT(DISTINCT stock)（走 idx_norm_date_stock，实测 ~0.01s），
    取计数 >= min_coverage × 窗口最大计数 的最新日期。
    返回 {"date", "symbols", "reference_symbols", "requested_end"} 或 None。
    """
```

- 今天的场景：窗口最大 5216（10-16），0.9×=4694 → 10-21(1)、10-20(1) 跳过 → 命中 **10-19(5212)**。✓
- 正常已更新场景：最新日 5212 ≥ 4694 → 仍选最新日，行为不变。✓
- 更新进行到一半（当日 3000 只）：回退到上一完整日，避免扫半成品。✓
- 首次建库只有部分股票：窗口最大=当日计数，自洽。✓

### 2. 两条扫描路径改用覆盖感知目标日

- [trend_strategy.py:343](my_strategy/web_dashboard/trend_strategy.py#L343)：`target = latest_market_date(end)` → `covered_market_date(end)`。
  - `data_range` 已有 `requested_end` 字段；当 target 被压到请求日之前时，结果增加 `coverage` 信息（目标日覆盖只数/窗口参考只数）与 `coverage_note`（如"请求的截止日 2026-10-21 全市场仅 1 只覆盖，已使用最后完整覆盖日 2026-10-19；补齐行情后可扫描最新日"）。
  - `_batch` 里的 `vintage_end = latest_market_date()`（trend_strategy.py:255）是因果读取边界，**保持真 MAX 不动**。
  - 逐股 `last_observed != target` 校验保留：目标日完整后，失败的就是真停牌股，符合"保留全部缺失原因"。
- [analysis_methods.py:247](my_strategy/services/analysis_methods.py#L247) `target_date()`：同样改用 `covered_market_date`，再与核验日历求交（现有逻辑不变）。

### 3. 覆盖状态可见（UI/状态）

- `data_status()`（czsc_adapter.py:187）的 `compute()` 里顺带算 `covered_end` / `covered_end_symbols`（同一查询，走 `read_status` 缓存）。
- 扫描页头部 `#market-load-state`：当 `MAX(date)` 日的只数 << 总只数时提示"本地行情最后完整覆盖日 2026-10-19（5212 只）；最新日 2026-10-21 仅 1 只，默认将按 10-19 计算"，让用户在点"更新方法结果"之前就明白。

### 4. 可选硬化（第二步，单独验证）

- `board_fluent.latest_qualified_price_date()` 同样的 MAX 盲点：单股新日期会让板块联动把 10-21 当"最新合格日"。当前 `_chain_board_features` 对不匹配会安全跳过（记 reason），不会做错事，故列为可选；若改，需过 `test_scan_board_linkage.py`、`test_board_*` 系列。

### 5. 不做的事

- 不改 `latest_market_date` 本体语义：它在 `light_daily`、`light_research`、日历重建脚本等处作"数据 vintange/最大观测"用途，语义正确，改它爆炸半径太大。
- 不改单股更新入口：关注池/持仓补数据是合法用途。
- 不放宽逐股"必须有目标日行情"的校验，避免把缺数据静默吞成"excluded"。

## 四、涉及文件

| 文件 | 改动 |
|---|---|
| `my_strategy/adapters/czsc_adapter.py` | 新增 `covered_market_date()`；`data_status` 增 covered_end 字段 |
| `my_strategy/web_dashboard/trend_strategy.py` | scan_trend_consensus 用覆盖感知目标日 + 结果记录覆盖提示 |
| `my_strategy/services/analysis_methods.py` | target_date 用覆盖感知目标日 |
| `my_strategy/web_dashboard/static/js/workbench.js` | 扫描页头部覆盖提示 |
| `my_strategy/tests/test_scan_target_coverage.py`（新） | 单股抬日期场景的回归测试 |
| `my_strategy/tests/` 现有 scan/daily 测试 | 跑通回归 |

## 五、验证

1. 新增单测：临时库造"10-19 全量 + 10-21 仅 1 只"，断言 `covered_market_date('2026-10-21')` 返回 10-19；断言扫描结果 `data_range.end == 2026-10-19` 且含 coverage_note；正常全量库行为不变。
2. 跑现有套件：`pytest my_strategy/tests -k "scan or daily_update or board"` 及全量 pytest（按记忆：全套应过）。
3. 实跑端到端：改完先在当前真实库上把扫描截止日留空/10-21 提交，确认任务不再逐股失败、按 10-19 出结果；再跑全市场更新补齐后用 10-21 扫描确认恢复。
4. 按 AGENTS.md 要求用 `ai_change_logger.py start/finish` 追加事实与验证记录。

## 六、实施记录（2026-10-21，审计 20261021-203228-30819eae）

已全部实施并验证：

- `czsc_adapter.covered_market_date()`：覆盖感知选日（窗口 15 日、阈值 0.9×窗口最大计数）；覆盖查询不可用时回退旧 MAX 语义，不拖垮扫描。
- `data_status` 新增 `covered_end` / `covered_end_symbols` / `coverage_clamped`。
- `scan_trend_consensus`（trend）与 `target_date`（组合方法）两条扫描路径均改用覆盖感知目标日；结果新增 `data_coverage`，压线时附 `coverage_note`。
- `board_fluent.latest_qualified_price_date` 同步硬化（核验来源 + 沪深计算范围 GLOB），板块联动日期与扫描目标日重新一致。**阈值定为 0.5 而非 0.9**：板块流水线对目标日单股缺价有明确的 graceful 语义（记 `unavailable` + reason，照常发布），0.9 会把合法的 6/7 覆盖日误判回退（`test_board_native_bulk` 证实）；扫描路径逐股硬校验，保持 0.9。
- 扫描页头部 `#market-load-state` 在检测到压线时显示完整覆盖日提示。
- 回归测试 `test_scan_target_coverage.py` 10 项新增；`test_scan_progress.py`、`test_czsc_market_history.py` 两处 mock 签名适配新调用。

验证结果：

- 真实库：`covered_market_date('2026-10-21')` → 2026-10-19（clamped，请求日仅 1 只）；`latest_qualified_price_date` → 2026-10-19。
- 端到端：对缺 10-21 数据的两只股票提交 end=2026-10-21 扫描 → 成功，data_end=2026-10-19，coverage_note 明确提示；000016.SZ 因 9 月起停牌仍按逐股校验失败（保留缺失原因，符合预期）。
- 页面：`/api/data/status` 返回新字段，扫描页头部显示覆盖提示，控制台无错误。
- 全套 pytest：首轮 3577 过、1 失败（`test_board_native_bulk[target_day_price_missing]`，0.9 阈值误伤板块 graceful 缺价语义）→ 板块阈值降为 0.5 后该测试与板块相关 150 项全过；全套件复审重跑附于审计记录。
