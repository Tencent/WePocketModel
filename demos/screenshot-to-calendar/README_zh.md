# Screenshot2Calendar

[English](README.md)

使用本地 WePocketModel，把活动截图转换成可核对、可修改的日程草稿，再导出 .ics 日历文件或 JSON。

适合讲座通知、活动海报、预约截图等场景。Demo 直接复用仓库的 Transformers 推理能力，模型启动后驻留内存，提供简单的中文网页。独立运行，无需校园系统、数据库、地图服务或云端模型 API。

## 安装和运行

在**仓库根目录**执行，建议 Python 3.12。CPU 环境先按[推理指南](../../inference/README.md)安装对应的 PyTorch。

```bash
python -m venv .venv
# Linux / macOS 激活环境
source .venv/bin/activate
# Windows Git Bash 改用
# source .venv/Scripts/activate
# Windows PowerShell 改用
# .venv\Scripts\Activate.ps1

python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r demos/screenshot-to-calendar/requirements.txt

hf download tencent/WePocketModel1.0-2B --revision 68d8975772f76ea053ce9f696e47b185d51936b4 --local-dir checkpoints/WePocketModel1.0-2B

# 验证时使用顺序加载权重，Bash 设置方式
export HF_DEACTIVATE_ASYNC_LOAD=1
# Windows PowerShell 改用
# $env:HF_DEACTIVATE_ASYNC_LOAD = '1'
python demos/screenshot-to-calendar/app.py --model checkpoints/WePocketModel1.0-2B --device cpu --threads 8
```

终端显示 Ready 后打开 **http://127.0.0.1:8094**。按 Ctrl+C 停止。首次下载权重需要访问 Hugging Face，依赖和完整本地权重准备好后，运行无需外部网络服务。CPU 加载模型需要充足的可用系统内存，内存开销高于磁盘权重大小。

使用 CUDA 时，先按推理指南安装相应 PyTorch，再将设备改为 --device cuda:0。可传入兼容的完整本地 Transformers 权重目录；具体已验证环境见下方记录。

## 使用流程

1. 上传 PNG、JPEG、WebP，或选择页面内的三个示例。
2. 点击“识别截图”，等待本地模型返回。原图始终可见，点击可以放大。
3. 核对并修改名称、地点、实际参加时间。展开时间原文和识别原文，对照图片逐项检查。
4. 确认活动当天的固定 UTC 时区偏移，中国标准时间为 +08:00。
5. 勾选确认，再下载日历或导出 JSON。修改字段、选择新图片会撤销之前的确认。

图片中的跨多天开放区间不会直接占满个人日历。日期缺失、格式不完整、午夜、跨日或证据冲突时，实际参加的开始和结束时间留空，等待人工填写。报名时间单独保留，绝不作为活动起止时间使用。人工确认后可填写跨日的实际参加时段。

JSON 字段包含 title、location、start、end、utc_offset、notes、confirmed。start 和 end 带明确时区偏移，方便日程或地图应用继续处理。下载文件后由用户自行导入日历，Demo 不直接修改日历账户。

## 示例素材

[samples/](samples/) 内三张图片均为自制虚构通知。[manifest.json](samples/manifest.json) 提供人工编写的原文与预期字段。

- lecture.png 为明确讲座时段，2027 年 1 月 9 日 14:00–16:00，报名截止更早。预期建议参加时段，单独展示报名截止。
- window.png 为 2 月 1–10 日的活动区间，起止均为午夜，报名在 1 月。预期参加时段留空。
- incomplete.png 只有 3 月 6 日下午，没有年份或具体钟点。预期参加时段留空，要求补充。

这些是预期行为，不能用来宣称模型整体准确率。真实模型结果见验证记录。

如需重新生成图片，提供自己有权使用的中文 TrueType 字体。仓库不分发字体文件。

```bash
python demos/screenshot-to-calendar/samples/generate_samples.py --font /path/to/chinese-font.ttf
```

## 验证

2026-12-06 的本地程序验证环境为 Windows 11、Intel Core i7-14650HX、32 GB 内存、Python 3.12.4、Pillow 12.3.0。24 项 Demo 单元/HTTP 测试及原有 4 项推理契约测试通过。Chromium 桌面和 390 像素移动布局检查覆盖失败重试、撤销确认、活动区间与下载；界面验证使用确定性识别函数。下载的日历另用 icalendar 7.3.2 解析通过，该工具仅用于验证，无需安装即可运行 Demo。

通过真实 HTTP 服务验证了固定版本 2B 权重，环境为 PyTorch 2.10.0 CPU、Transformers 5.3.0、8 个 CPU 线程，设置 HF_DEACTIVATE_ASYNC_LOAD=1。三张示例各自的五个草稿字段均与人工预期一致；活动区间示例另外核对了原始起止时间，确保没有因参加时段留空而遗漏原文。

- lecture.png 耗时 28.4 秒，名称、地点、参加时段及独立的报名截止均符合预期。
- window.png 耗时 32.8 秒，活动和报名区间符合预期，实际参加时段留空。
- incomplete.png 耗时 20.6 秒，名称和地点符合预期，没有补猜年份或参加时段。

耗时为模型驻留后的 HTTP 请求总耗时，不含加载。三张自制图片仅用于复现，不能代表整体 OCR 准确率或性能。自由描述式提示词在同样图片上曾漏字段，正式提示词明确要求五个标签。解析兼容标签和值分行、分号分隔字段，并始终保留模型原文。

另用一张本地活动截图，通过 Chromium 与真实驻留模型验证了完整流程，未模拟 OCR 或 API：保留原始区间，实际参加时段留空，人工填入测试时段后导出日历并独立解析。这张私人输入及生成产物不随仓库分发，公开复现使用上述虚构示例。

较繁忙环境曾在权重转换时出现 Windows 原生访问冲突，一次监测中可用提交内存接近耗尽。释放内存并使用顺序加载后成功启动，启动前约有 14.4 GiB 可用物理内存。这是本次实测环境，不构成最低内存保证；请留出足够内存并查看终端诊断信息。

轻量测试无需下载或加载模型。

```bash
cd demos/screenshot-to-calendar
python -m unittest discover -s tests -v
```

HTTP 测试注入确定性识别函数，用于验证文件校验、失败恢复、并发拒绝和导出。解析与日历测试覆盖冲突、缺失日期、时区转换、中文折行与字符转义。这些测试不代表模型识别效果。

启动正常服务后，可从仓库根目录执行真实模型验证。

```bash
python demos/screenshot-to-calendar/tests/real_model_smoke.py --output results/screenshot-calendar-check.json
```

脚本通过真实 HTTP 接口发送三个示例，记录模型原文、解析字段、与人工预期的逐字段精确比较及耗时。活动区间还会与清单中的 expected_source 核对原始日期，避免因参加时段为空而掩盖原文漏读。任何字段不匹配都会返回非零状态。请查看实际记录判断问题，避免将程序解析测试当作模型准确率。生成结果放在 Demo 目录之外，不随贡献提交。

## 已知限制和本地运行行为

- 模型可能漏读、误读或补充图中不存在的内容。展示的原文同样来自模型，导出前必须对照图片核对。
- 自动时间建议支持带完整年份的数字日期或中文年月日，加明确的时分秒，以及明确标注的同日时间范围。相对日期、缺失年份、文字钟点、多场活动等需要人工处理。
- 使用固定 UTC 偏移，不自动解析 IANA 时区或计算夏令时。请填写活动当天适用的偏移。
- 一次导出一个有起止时间的日程，结束必须晚于开始。循环日程、全天事件未纳入本示例。
- 单图不超过 8 MiB、3000 万像素。上传仅在内存处理，服务端不保存图片、草稿或导出文件。
- 服务只监听 127.0.0.1，一次处理一个模型请求；忙碌时会提示稍后重试。当前为本地演示服务。
- 网页最多等待五分钟。关闭网页或放弃请求不会取消底层模型计算，模型可能仍需运行至结束。
- 加载和推理错误会在终端显示。繁忙机器若加载失败，应释放足够内存后重试；CPU FP32 模型及加载过程的内存开销高于 BF16 权重文件大小。

## 代码与授权

app.py 提供本地服务与模型适配，extraction.py 解析草稿，calendar_export.py 校验确认信息并导出日历，web/ 提供静态网页，samples/ 提供示例与生成源代码，tests/ 提供轻量测试和可选真实模型验证。

原创代码和虚构示例按仓库 [LICENSE](../../LICENSE) 分发。不包含私人截图、第三方摄影作品、模型权重、密钥或机器专属路径。示例生成器仅使用外部字体渲染，仓库不包含字体资源。
