# KHQuant Studio v3.0

面向 A 股研究的本地工作台。选定一个交易日，可以沿着策略权益、当日选股、持仓变化和个股评分复核一次决策。V3 支持 14 条策略和三档交易成本，回放与模拟账户分开记录。

[下载 v3.0](https://github.com/zhaozhenxiong/CKHquant_studio/releases/tag/v3.0) · [安装与数据接入](INSTALL_NATIVE.md) · [版本变化](RELEASE_NOTES.md) · [验证记录](RELEASE_VALIDATION.md)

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

## 版本与许可

[上一版 v2.0.0](https://github.com/zhaozhenxiong/CKHquant_studio/releases/tag/v2.0.0) 保留在对应标签。仓库根目录安装器和 `app/` 继续用于 1.x。各版会导入同名的 `my_strategy`，请分开安装和保存数据。发行包不含个人账户、行情库、模型权重、生产注册表或历史运行产物。

[MIT 许可](LICENSE)。第三方声明随包提供，包括 TradingView Lightweight Charts 的 LICENSE 和 NOTICE，以及 KCPredict 图表适配声明，见 `my_strategy/research_workbench/web/` 和 `vendor/` 子目录。
