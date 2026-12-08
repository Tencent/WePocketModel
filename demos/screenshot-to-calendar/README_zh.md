# Screenshot2Calendar

[English](README.md)

用本地 WePocketModel 识别活动截图，直接预填可编辑的日程，再导出 .ics 日历文件或 JSON。识别出的时间可以直接修改，无需重复填写，也没有额外的确认勾选步骤。

Demo 复用仓库 Transformers 推理能力，提供中文网页、月历和当天日程列表。日程由 Python 内置 SQLite 保存，独立运行，无需校园系统、数据库服务、地图服务或云端模型 API。

[查看案例可视化](#案例可视化)

## 安装

在**仓库根目录**创建并激活 Python 3.12 环境。Windows 保存日历需 Python 3.12.4 或更新版本，以便限制新建数据目录的访问权限。

```bash
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows Git Bash 改用
# source .venv/Scripts/activate
# Windows PowerShell 改用
# .venv\Scripts\Activate.ps1
```

按[推理指南](../../inference/README.md)选择相应的 PyTorch，以下两种安装方式选一种。

```bash
# CPU
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cpu
# NVIDIA GPU 改用
# python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
```

安装公共依赖并下载完整权重。

```bash
python -m pip install -r demos/screenshot-to-calendar/requirements.txt
hf download tencent/WePocketModel1.0-2B --revision 68d8975772f76ea053ce9f696e47b185d51936b4 --local-dir checkpoints/WePocketModel1.0-2B
```

首次下载依赖和权重需要联网，准备完成后运行不依赖外部服务。

## 启动

CPU 和 CUDA 验证时均使用顺序加载，启动前设置环境变量。

```bash
# Linux / macOS / Git Bash
export HF_DEACTIVATE_ASYNC_LOAD=1
# PowerShell 改用
# $env:HF_DEACTIVATE_ASYNC_LOAD = '1'
```

CPU：

```bash
python demos/screenshot-to-calendar/app.py --model checkpoints/WePocketModel1.0-2B --device cpu --threads 8
```

已验证的 RTX 4050 Laptop GPU、6 GB 配置：

```bash
python demos/screenshot-to-calendar/app.py --model checkpoints/WePocketModel1.0-2B --device cuda:0 --min-free-gib 4.7 --threads 8
```

终端显示 Ready 后打开 **http://127.0.0.1:8094**。页面会标明 CPU 或 GPU，按 Ctrl+C 停止。

官方运行时的默认 CUDA 门槛是权重大小加 2 GiB，此模型约为 6.16 GiB，高于这张卡的 6 GiB 总容量。本 Demo 显式使用的 4.7 GiB 门槛已在下述示例上验证；它只调整加载前检查，不会降低实际显存消耗，也不能保证所有输入都能运行。请保留足够显存，CPU 仍是默认设备。繁忙机器加载时还可能耗尽系统内存。

## 本地日历与保存

首页为月历和选中日期的日程列表。点击日期数字或格子空白处，直接打开预填当天日期的新增窗口，同时切换当天列表；取消不会保存。键盘方向键切换日期，Enter 或空格新建。点击已有日程可以编辑、删除或下载已保存版本的 .ics。识别页的“保存到日历”会保存当前表单；再次点击会更新同一条日程。选择另一张图片或重新识别后会建立新的保存记录。导出仍可单独使用。

SQLite 与网页共用一个 Python 进程，不需要额外数据库服务。刷新页面、关闭浏览器和重启服务不会清空日程。

当前查看日期会保留在网址和浏览器的视图偏好中，刷新或重新打开时恢复原来的月份与当天列表；点击“今天”可返回当日。网址中的明确日期优先。浏览器禁用本地存储时仍可通过网址恢复视图。这里只保存视图偏好，实际日程始终从 SQLite 读取。

默认文件为：

- Windows：`%LOCALAPPDATA%/WePM/Screenshot2Calendar/calendar.sqlite3`
- macOS：`~/Library/Application Support/WePM/Screenshot2Calendar/calendar.sqlite3`
- Linux：`${XDG_DATA_HOME:-~/.local/share}/wepm-screenshot-calendar/calendar.sqlite3`

`--data-dir /path/to/private-folder` 可指定本应用专用的私有目录，不能使用符号链接或 Windows 目录联接。新建目录权限为 0700，POSIX 数据库权限为 0600；Windows 允许当前用户、SYSTEM 和管理员。已有目录或文件权限过宽时会拒绝启动，原权限不会被修改。终端会显示实际文件路径；数据库不由网页公开，也不应提交到 Git。

基本保护包括仅监听 127.0.0.1、校验 Host/Origin、同源页面取得的随机会话令牌、写请求自定义头、输入长度与日期校验、参数化 SQL，以及页面安全策略。其他网页不能直接读写日历；这不是多用户登录系统，也不防御同一系统账户下的恶意程序或管理员。数据是**本地明文**，不是加密数据库。只保存主动点击保存的日程字段，不保存图片或模型原文。删除没有回收站；请用“备份 JSON”导出全部日程和备注并妥善保管。首版不提供备份导入。

重复创建同一请求不会生成副本；编辑和删除校验版本，旧页面不会覆盖新修改。冲突时保留当前输入，请重新打开最新日程后核对。网络中断后重试创建可恢复同一条记录；如重试内容已改变，冲突会要求重新核对。遇到其他应用数据库或较新数据库版本时会拒绝启动并保留原文件。

月历支持 0002–9998 年，按当前浏览器时区显示有钟点的日程，编辑框保留原有固定 UTC 偏移。全天结束日期包含当天；有钟点日程在结束瞬间不再计入下一天。单次月历查询最多显示 1000 项并提示超限，完整备份最多包含本应用允许保存的 10000 项。首版没有周时间轴、循环规则或跨设备同步。

只查看和编辑已保存日历时，无需加载模型、占用显存或安装 PyTorch。Python 环境只需额外安装 Pillow：

```bash
python -m pip install Pillow==12.3.0
python demos/screenshot-to-calendar/app.py --calendar-only
```

纯日历和模型模式默认使用同一个数据目录。端口已被占用时，请先停止旧服务，或通过 `--port` 更换端口。

## 识别与导出

- **选择或拖入图片**：支持 PNG、JPEG、WebP，单张不超过 8 MiB、3000 万像素，点击“识别截图”。
- **粘贴截图**：使用系统截图工具后按 Ctrl+V，或点击“粘贴截图”，会自动开始识别。按钮可能需要剪贴板权限；表单内普通文字粘贴仍可使用。
- **直接截取窗口或屏幕**：点击“截图识别”，由浏览器弹出来源选择器。选定后截取一帧，立即停止所有共享轨道并识别，不请求音频。取消选择会保留原有草稿。不支持时可用系统截图后粘贴。
- **直接修改并下载**：识别值直接填入表单，包括跨日、午夜区间。按需修改后下载，无需额外勾选。缺失或冲突项会提示处理，报名时间单独保留。
- **只有日期的通知**：自动按全天日程填入，不补猜钟点。表单和 JSON 的结束日期包含当天，.ics 会转换为次日结束的标准表示。单个日期按一天显示。可关闭“全天”增加钟点；已经识别出的钟点在切换回非全天时保留。
- **核对原图和原文**：可放大原图，展开活动、报名时间和模型原文。活动开放区间较长时，可直接缩短为自己准备参加的时段。

当整个区间出现在开始、结束或活动时间字段中，例如 2026年11月11日14:00 至 11月11日17:30，会拆成两个可编辑的起止值。省略的结束年份或日期只从明确的时间上下文补全，不取标题年份或今天日期；明确写出的结束年份优先。跨年含义仍不明确时保留已知开始值，结束值等待处理。原始字段保持不变，方便对照。

JSON 含 title、location、start、end、all_day、utc_offset、notes、confirmed。有钟点的起止值带固定 UTC 偏移；全天值为日期，utc_offset 为 null。点击下载即执行导出，API 中的 confirmed 记录这次操作。Demo 不直接修改日历账户。

## 案例可视化

以下截图于 2026-12-08 使用本地 WePocketModel1.0-2B 和 RTX 4050 Laptop GPU 真实推理后截取。输入均为 [samples/](samples/) 中的自制虚构通知，输出字段已与 [manifest.json](samples/manifest.json) 核对，未手工改写。截图使用独立的临时 SQLite 数据库，只包含本次演示日程；素材说明见[图片来源记录](docs/images/README.md)。这些个例不代表总体准确率。

### 1. 精确时段直接预填

[讲座通知输入](samples/lecture.png)：活动时间直接填为 **2027-01-09 14:00–16:00**，可以继续修改、保存或导出；**2027-01-08 18:00** 的报名截止时间单独保留，不作为活动时间。

![左侧为讲座通知，右侧为识别出的名称、地点和可直接修改的起止时间](docs/images/case-lecture.png)

### 2. 只有日期时使用全天日程

[日期通知输入](samples/date-only.png)：**2027-04-09 至 2027-04-11（含当天）** 直接填入全天日程，不补猜钟点。

![只有日期的通知被识别为4月9日至4月11日的全天日程](docs/images/case-date-only.png)

### 3. 信息不全时保留已知字段

[信息不全输入](samples/incomplete.png)：原图只有“3月6日 下午”，未提供年份及明确起止时间。名称和地点保留，原文证据可查看，时间框保持空白；补全必填项前不能保存或导出。

![信息不全的通知保留名称、地点及原文，时间框为空，保存与导出按钮禁用](docs/images/case-incomplete.png)

### 4. 保存后刷新仍能查看日程

将案例 2 的全天结果保存后刷新页面，月视图的 **4 月 9、10、11 日** 均显示“社区开放日”，右侧当天列表展示同一条已保存日程。

![刷新后的4月月历和当天列表显示已保存的社区开放日日程](docs/images/calendar-saved.png)

## 示例与真实结果

[samples/](samples/) 提供五张自制虚构通知、生成源代码和人工预期。上述截图展示公开样例的运行结果；私人输入、个人日程数据库和原始验证日志不随仓库提交。

验证环境为 Windows 11、Intel i7-14650HX、32 GB 内存、RTX 4050 Laptop GPU 6 GB、Python 3.12.4、PyTorch 2.10.0+cu128、Transformers 5.3.0、8 个 CPU 线程和上述固定版本 2B 权重。真实 HTTP 验证五张图片均符合预期：

- date-only.png 约 2.2 秒，日期直接填入全天日程，不补猜钟点。
- abbreviated-range.png 为结束年份省略的区间，预期填入 2026-11-11 14:00 和 17:30。
- lecture.png 约 3.9 秒，填入明确时段，单独保留报名截止。
- window.png 约 4.7 秒，跨日和午夜起止时间直接保留，支持修改。
- incomplete.png 约 2.0 秒，保留名称和地点，缺失年份和钟点不猜测。

这是一次小规模验证中模型驻留后的请求耗时。另一次独立探测中首个讲座样例执行约 9.3 秒，原有三张样例的 PyTorch 峰值分配约 4.30 GiB、保留约 4.42 GiB，不含驱动、桌面和其他应用。先前 CPU 基线对原有三张图片约为 28、33、21 秒。小样例不能代表总体准确率或性能保证。

## 验证

```bash
cd demos/screenshot-to-calendar
python -m unittest discover -s tests -v
```

单元、HTTP、SQLite 和配置测试不加载模型。HTTP 测试注入识别函数，用于验证传输和导出；日期测试覆盖部分信息、冲突、跨日午夜预填、省略区间、明确年份优先和全天语义。新增保存测试覆盖重启、并发修改、重复请求、不兼容数据库保留及 Windows 访问权限。浏览器也回放了实际报告的“区间放在开始时间”输出。

纯日期与日历排序检查需要 Node.js 18 或更新版本，无需 npm 安装：

```bash
node --test tests/test_calendar_model.mjs
```

可选浏览器验证需另外安装 Playwright 和 Chromium：

```bash
python -m pip install playwright
python -m playwright install chromium
python tests/browser_calendar.py
python tests/browser_calendar_state.py
```

第一个脚本使用可控识别输出和真实 HTTP/SQLite，检查新增、修改、两页面冲突、识别后保存与更新、备份、导出、删除、服务重启及桌面/移动布局。第二个专门复现跨月日程刷新、重新打开、网址日期、禁用本地存储及服务重启后的日期与数据恢复。它们不代表模型准确率验证。`--browser PATH` 可指定已有 Chromium；第一个脚本的 `--artifacts PATH` 可指定截图目录（默认系统临时目录）。

启动真实服务后，从仓库根目录执行：

```bash
python demos/screenshot-to-calendar/tests/real_model_smoke.py --output results/screenshot-calendar-check.json
```

脚本记录模型原文、草稿、与人工预期的精确比较、原始日期和耗时，任何不匹配会返回非零状态。生成记录存放在 Demo 目录之外。

浏览器检查覆盖拖入图片、粘贴、直接编辑时间、真实 HTTP 导出与独立日历解析、桌面与移动布局、截图轨道释放和取消截图。自动截图测试使用可控视频流，真实系统选择器需要用户亲自选择。另有浏览器接入真实 GPU 模型的完整流程验证，所用私人截图不随仓库分发。

如需重新生成示例，提供自己有权使用的中文字体，仓库不分发字体文件：

```bash
python demos/screenshot-to-calendar/samples/generate_samples.py --font /path/to/chinese-font.ttf
```

## 限制与授权

模型可能漏读、误读或补充信息，下载前仍需核对原图。相对日期、缺失年份、未支持的格式需要修改。固定 UTC 偏移不自动计算夏令时，请填写活动当天适用的偏移。本示例一次导出一个事件，不支持循环日程。

服务只监听 127.0.0.1，一次处理一个模型请求。未保存的识别草稿仅留在页面中；服务端不保存图片、模型原文或导出文件。主动保存的日程写入本机 SQLite。网页最多等待五分钟，关闭页面不会取消底层模型计算。截图和剪贴板功能受浏览器支持与权限限制。

原创 Demo 代码和虚构通知按仓库 [LICENSE](../../LICENSE) 分发，不包含私人截图、第三方照片、权重、密钥或机器专属路径。
