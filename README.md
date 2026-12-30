# KHQuant Studio v3.0

面向 A 股研究的本地工作台。选定一个交易日，可以沿着策略权益、当日选股、持仓变化和个股评分复核一次决策。V3 支持 14 条策略和三档交易成本，回放与模拟账户分开记录。

[下载 v3.0](https://github.com/zhaozhenxiong/CKHquant_studio/releases/tag/v3.0) · [安装与数据接入](studio/INSTALL_NATIVE.md) · [版本变化](studio/RELEASE_NOTES.md) · [验证记录](studio/RELEASE_VALIDATION.md)

## 先看只读演示

下载 **KHQuant-3.0.0.zip** 并解压，或在 Git 仓库中进入 `studio/`。

在包含 `pyproject.toml` 的目录用 PowerShell 执行。请使用独立的 Python 3.12 环境，首次安装需要联网下载 PyTorch 等依赖。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
.\.venv\Scripts\khquant-studio.exe demo
```

打开 [策略复盘](http://127.0.0.1:8126/#recap)。在权益图中选择一天，查看当日排名与仓位，再点击股票查看评分、排名、因子贡献和 K 线。按 Ctrl+C 退出。

演示在本机临时生成 8 只虚构证券和 112 个模拟交易日。演示中的 V3-14 权重、评分、基准与盈亏均为界面示例。演示不训练模型、不调度更新、不连接个人账户。

## 使用研究环境

发行包包含研究引擎、前端、运行配置与测试。真实研究需自备有权使用的行情、完整交易日历和对应研究输入。完整 V3 页面由有效的本地 V3 注册状态与日结快照启用。只导入日线时，工作台使用兼容入口。请先按安装指南用副本在只读模式核对版本和数据。

- **策略复盘**可比较独立模拟权益、沪深 300、超额收益与回撤，逐日查看成交、费用、持仓和收益归因。
- **每日选股**按当日评分展示综合排名、专家分、风险限制和假设调仓。最新日可切换到当前模拟持仓进行试算。正式模拟计划保留原调仓节奏。
- **个股分析**联动全池及行业排名、KNN、多模态、RAG、动态权重、因子贡献、评分动量和名次变化。
- **事后验证**单独检查 1、5、10、20 个交易日的分组毛收益和专家表现。未成熟窗口留空。

[浏览 v3.0 源码](studio/) · [上一版 v2.0.0](https://github.com/zhaozhenxiong/CKHquant_studio/releases/tag/v2.0.0) · [1.x 发布页](https://github.com/zhaozhenxiong/CKHquant_studio/releases/tag/v1.1.0)

仓库根目录的安装器及 `app/` 适用于 1.x。安装 v3.0 请进入 `studio/` 或使用独立发行包。各版请分开安装、分开保存数据。

---

## 以下为旧版 v1.1.0 使用说明

# KHQuant · 结构、预测与持仓研究

**v1.1.0** 提供结构与量价分析、本地 Kronos 预测、均线 MLP 与同输入 L2 对照、有界全市场扫描和独立持仓模拟。源码和发行资产见 [CKHquant_studio](https://github.com/zhaozhenxiong/CKHquant_studio)。公开包不含行情、模型权重、个人账户或私有审计。

结构分析与全市场扫描共用五个选项：结构与量价、结构与量价 + Kronos、结构与量价 + Kronos + 均线模型 MLP、结构与量价 + Kronos + 同输入 L2，以及明确标识的历史参考模型。组合分析直接展示已保存预测的核验历史与未来路径；主图方法 B/S 只表示截止日有效方向，历史来源 B/S 是独立图层。来源、预测与评分证据分别展示；Kronos 上涨采样比例不是校准概率。扫描保留失败、不可用和预算延后的股票，显式续批只处理未完成项。

“我的关注 → 模拟账户”集中运行回测、保存与每日续算、费用后账户对照；“预测与模型”保留预测和学习。预测、回测、学习的股票池和参数各自独立，带入股票只填写草稿。账户用 Broker/Ledger 记录模拟成交：收盘决策在下一核验开盘执行，保留整手、T+1、费用、拒单和待退出。来源点和模型方向都不是已成交或目标仓位。历史候选研究、影子研究续算与已获资格的纸上账户分别标识，训练完成或软件升级不授予独立前瞻资格。

本版为「结构与量价」并入 ICT 事件证据族，方法回测独立成页，预测页新增 Web 训练入口；修复单股更新抬高全市场扫描目标日导致的整池失败，扫描自动落到最近完整覆盖日并明示；保留 v1.0.4 的布局修复与既有计算、存储和平台兼容修复。详见 [v1.1.0 发行说明](RELEASE_NOTES.md)。

## 安装和启动

使用原生 Python 3.12。取得 `KHQuant-1.1.0.zip` 后，按随附 `SHA256SUMS.txt` 核验并解压。升级保留自己的 `.env` 和业务数据。本版最终安装验证的状态见 [发行验证](RELEASE_VALIDATION.md)。

Windows x64：

```powershell
py -3.12 install.py --device auto
.\khquant-native.bat dashboard
```

Apple Silicon Mac / Linux x64：

```bash
python3.12 install.py --device auto
./khquant-native.sh dashboard
```

浏览器打开 <http://127.0.0.1:8124>。安装器核验冻结 CZSC 原生 wheel 的平台和 SHA。Kronos 需要自己的本地模型、配置和 tokenizer；缺失项在状态页明确报告，不自动下载权重。详见 [安装说明](INSTALL_NATIVE.md)。

## 日常使用

1. 更新自己的沪深行情与核验交易日历。新更新、搜索、分析和扫描排除北交所。
2. 在结构页选股、日期与方法；查看同次预测图和截止日方法方向。30/60/完整历史只改变图表显示，不改变模型输入或重新预测。
3. 在“预测与模型”训练有界均线 MLP 候选；在“我的关注 → 模拟账户”明确选择股票与参数后提交回测。最多选择 10 只股票，旧模型和已保存账户保留原身份。
4. 全市场扫描按预算执行，检查完整人口及缺失原因后显式续批。板块方法统计明确选择相同方法、日期的保存扫描，按沪深 A 股成员汇总方向与有效预测；原结构/资金统计独立显示。没有匹配结果时显示未生成，导航不提交计算。
5. 在数据与任务页筛选、折叠或删除终态记录；回收产物先预览精确清单。已经启用的账户随每日更新核验续算，日更不训练、不自动恢复取消任务。

```bash
khquant doctor --check-write --strict --json
khquant update-data --mode local --stocks 600519.SH
khquant light-research status
khquant light-research score --symbols 002436.SZ,600519.SH --end 2025-12-31 --model-type mlp --variant A --feature-profile ma_trend_v1 --device cpu
khquant scan --stocks 002436.SZ,600519.SH --analysis-method structure_kronos --end 2026-01-30 --max-predictions 2 --budget-seconds 300 --device cpu
```

示例股票和日期仅说明参数格式。实际子命令以 `khquant --help` 为准；CLI 新请求的历史兼容默认值不等于网页选择，组合方法应显式传入 `--analysis-method`。均线版本 `ma_trend_v1` 有 20 项特征，配对 L2 使用相同预处理；`mixed_v1` 保留 A/B 旧输入。页面操作见 [关注与账户](app/my_strategy/docs/watchlist_accounts_and_prediction_chart.md)、[方法图与板块统计](app/my_strategy/docs/method_prediction_and_board_views.md)。详见 [方法与任务维护](app/my_strategy/docs/ma_methods_and_task_maintenance_20261015.md) 和 [参数口径](app/PARAMETERS.md)。

## 结果、性能与留存

本版减少缓存全目录巡视、写锁、重复编码和任务列表解码，采用有界 CPU 来源准备、单实例预测及服务端分页。来源复用和增量追加仍核验完整身份；历史修订、代码或数据变化会失效。预算停止新增计算，必要的退出、核验与保存可能超出时间上限。小样本性能结果不能作为全市场完成时间或整体磁盘节省承诺。

历史数据完整性、未复权价格及未知的 Kronos 预训练范围限制研究解释；独立前瞻资格不足保持待定。旧账户的历史结果可以查看，继续计算仍核验其冻结版本，不自动改写旧身份。

默认预览留存 7 天，可清理缓存配额 8 GiB；保存账户、必要模型与引用受保护。原始行情不按缓存期限删除，北交所历史数据退出使用单独离线维护流程。迁移见 [RUNBOOK.md](RUNBOOK.md)，变更见 [发行说明](RELEASE_NOTES.md)。
