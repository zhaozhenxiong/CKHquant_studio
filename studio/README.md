# KHQuant Studio 2.0.0

本地 A 股研究工作台。可以检查行情与选股来源，研究 KNN、多模态与 RAG 的组合，比较四批轮动和调仓容差，并在回测页面查看策略净值、持仓和逐笔成交。

## 从解压目录快速启动

在包含 `pyproject.toml` 的目录打开 Windows PowerShell，使用独立的 Python 3.12 环境。首次安装需要联网下载依赖。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
.\.venv\Scripts\khquant-studio.exe demo
```

访问 [本机演示](http://127.0.0.1:8126/)，按 Ctrl+C 退出。只读演示使用合成行情、模拟日历和空模型库。需要模型或真实市场资料的页面会提示缺少输入。演示不执行数据更新、训练、交易或回测。

## 使用自己的行情

请先阅读 [安装与数据接入](INSTALL_NATIVE.md)。使用独立的数据目录，先以 `khquant-studio serve --no-scheduler` 只读检查。常规服务在 127.0.0.1 的 8124 端口运行，允许按配置调度行情和训练任务。

GitHub 仓库根目录原有的安装器和 `app/` 面向 1.x。请在 `studio/` 中安装 2.0.0，两者使用不同的虚拟环境。当前发行版不包含私有数据、模型和账户，也不导入旧版本的生产登记。

[发布说明](RELEASE_NOTES.md) · [验证记录](RELEASE_VALIDATION.md) · [MIT 许可](LICENSE) · [GitHub Release](https://github.com/zhaozhenxiong/CKHquant_studio/releases/tag/v2.0.0)

第三方声明随包提供，包括 TradingView Lightweight Charts 的 LICENSE 和 NOTICE，以及 KCPredict 图表适配声明，位于 `my_strategy/research_workbench/web/` 及其 `vendor/` 子目录。
