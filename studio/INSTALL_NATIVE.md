# KHQuant Studio 2.0.0 安装与数据接入

发行验证环境为 Windows x64 和 CPython 3.12。以下命令在 PowerShell 中运行。源码 ZIP 解压后的顶层目录、Git 仓库的 `studio/` 目录或下载 wheel 的目录均可作为起点。请在本地短路径下新建工作目录，避免 Windows 路径过长。旧版也导入 `my_strategy`，请为两版使用独立虚拟环境和数据目录。

## 1. 安装

安装前可以将下载文件的 SHA-256 与同一 Release 的 `SHA256SUMS.txt` 对照。首次安装需要网络以获取 Python 依赖。

```powershell
Get-FileHash .\khquant_studio-2.0.0-py3-none-any.whl -Algorithm SHA256
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install .\khquant_studio-2.0.0-py3-none-any.whl
.\.venv\Scripts\khquant-studio.exe --version
```

如果使用解压源码，将上面的 wheel 安装命令替换为 `.\.venv\Scripts\python.exe -m pip install .`。在源码目录中运行 `pip install ".[data,train,test]"` 可另外安装数据源、模型和测试依赖。训练依赖包括较大的 PyTorch 包，请按设备选择适用版本。源码中保留的 `my_strategy/requirements*.txt` 是实验环境依赖清单，基础安装使用 `pyproject.toml`。

## 2. 只读演示

```powershell
.\.venv\Scripts\khquant-studio.exe demo
```

浏览器访问 [127.0.0.1:8126](http://127.0.0.1:8126/)。端口冲突时可加 `--port 18126`。演示使用临时目录和 8 组合成日线，代码只作界面示例，工作日序列未扣除法定休市日。演示不加载已有行情和模型，不启动更新与训练调度。Ctrl+C 正常退出会清理临时目录。

## 3. 接入自己的数据

请选择有权使用的行情和交易日历。默认家目录为用户主目录下的 `.khquant-studio`。建议用全新目录或数据副本，首先只读检查。在同一个 PowerShell 窗口设置环境变量。

```powershell
$env:KHQUANT_STUDIO_HOME = Join-Path $HOME ".khquant-studio"
$env:KHQUANT_DATA_ROOT = Join-Path $env:KHQUANT_STUDIO_HOME "data"
$env:KHQUANT_RAW_DB = Join-Path $env:KHQUANT_DATA_ROOT "raw/khquant_raw.db"
$env:KHQUANT_CALENDAR = Join-Path $env:KHQUANT_DATA_ROOT "raw/calendar.csv"
```

- 行情仓需符合 `my_strategy/storage/warehouse_schema.py`，至少有非空的 `securities` 和 `stock_daily_normalized`。不能直接使用 1.x 生产库。使用兼容的独立仓库副本时跳过导入步骤。
- 日历为 UTF-8 CSV，表头为 `date,is_trading_day`。逐个自然日列出 YYYY-MM-DD 日期，交易日标记 1，休市日标记 0。请使用核实过的沪深交易日历，覆盖行情区间及未来调度所需日期。已核验的专用纸面日历存在时工作台会优先使用该日历。
- 运行产物默认位于家目录的 `artifacts/runs/`，可通过 `KHQUANT_ARTIFACT_ROOT` 指定独立的产物根目录。注册表在 `data/processed/model_registry/` 下。请勿把数据、账户或模型加入 Git。

### 可选的首次日线导入

可在 `$env:KHQUANT_DATA_ROOT/raw/stock_daily/` 放置每股一份 Parquet。文件名格式为 `600001.SH.parquet`，每行的 `code` 与文件名主体一致。提供 `date,code,open,high,low,close,volume,amount,turnover,pct_chg,trade_open,trade_high,trade_low,trade_close,source,updated_at`。区分用于特征的价格和用于模拟成交的原始交易价格。缺失真实成交价不能当作可成交。

导入器会重建目标表，**只向不存在的新库导入**。先试读并确认文件数、行数、重复记录和异常，发现问题先修正输入。

```powershell
.\.venv\Scripts\python.exe -m my_strategy.scripts.build_khquant_warehouse --target raw --db "$env:KHQUANT_RAW_DB" --dry-run
```

确认试读通过后执行一次。

```powershell
if (Test-Path -LiteralPath $env:KHQUANT_RAW_DB) { throw "请为导入指定全新的数据库路径" }
.\.venv\Scripts\python.exe -m my_strategy.scripts.build_khquant_warehouse --target raw --db "$env:KHQUANT_RAW_DB"
```

## 4. 启动工作台

```powershell
.\.venv\Scripts\khquant-studio.exe serve --no-scheduler
```

访问 [127.0.0.1:8124](http://127.0.0.1:8124/) 查看数据覆盖和缺项，或打开 [/api/health/ready](http://127.0.0.1:8124/api/health/ready) 核对日期与状态。端口已被占用时可加 `--port 18124` 只读检查。仅在确认环境、数据源及调度配置后，退出预览并运行 `khquant-studio serve`。8124 的常规模式允许写入和调度，其他端口只读。请勿将本地服务暴露到公网。

日线导入仅建立基础行情仓。全量训练和历史回放还需匹配的时点名录、复权数据、成交参考、基准、非交易证据、研究快照和相应评分归档。案例检索需要本地索引。缺少输入时以工作台预检为准。旧的封存实验以通用别名保留接口，公开包无法还原私有模型、自动选择历史冠军或复现其收益。
