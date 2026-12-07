# 拼到哪了？ · Build Bookmark

选一本说明书，用半成品的正面照找回拼装进度。首页可以切换五个作品，每个作品都有独立的步骤卡、两张工作台样例和上传入口。匹配成功后，页面展示下一步的说明书原图和指令。

同一个 WePM 实例用 512 维图像嵌入检索所选说明书的步骤卡。候选包括最接近的三页以及第一名的前后页。结构化决策头对照照片和各候选页的部件描述，选择当前步骤或“无法匹配”。上传的图像只在本机内存中处理。

## 拼装案例

左列是送入 WePM-2B 的样例插画，中列是模型实际选中的说明书页，右列是用户随后看到的指令。

| 工作台输入 | WePM 匹配的步骤 | 接下来怎么拼 |
|---|---|---|
| **蒸汽机车 · 样例 A**<br><img src="assets/locomotive/workbench-a.jpg" width="180" alt="工作台上的机车已有轮组和锅炉，右端还没有驾驶室"> | **第 2 页 · 锅炉**<br><img src="assets/locomotive/step-2.png" width="180" alt="第 2 页的机车只有轮组和锅炉"> | **第 3 页 · 安装驾驶室**<br><img src="assets/locomotive/step-3.png" width="180" alt="红色驾驶室装在锅炉右端，蓝窗朝外"> |
| **机器人面具 · 样例 B**<br><img src="assets/robot/workbench-b.jpg" width="180" alt="面具上已有双眼、齿形嘴、头饰和两侧耳罩"> | **第 4 页 · 头饰和耳罩**<br><img src="assets/robot/step-4.png" width="180" alt="第 4 页的完整机器人面具"> | **已完成。** 第 4 页是最后一页，界面在这里结束拼装。 |
| **双帆船 · 样例 A**<br><img src="assets/sailboat/workbench-a.jpg" width="180" alt="实际已完成第 3 页，桅杆左侧有一面金黄色帆"> | **误判为第 2 页 · 桅杆**<br><img src="assets/sailboat/step-2.png" width="180" alt="模型选中的第 2 页只有桅杆，漏掉了输入中的左帆"> | **重复提示安装左帆。** 对照左图，金黄色帆已经装好。点击“我已经装好左帆了”确认第 3 页后，界面才会提示安装右帆。 |

## 运行

从仓库根目录执行。使用 Python 3.12，在独立环境中安装官方 Transformers CPU 运行时和 Flask。

```sh
python -m pip install -r inference/requirements.txt "Flask>=3,<4"
hf download tencent/WePocketModel1.0-2B --revision 68d8975772f76ea053ce9f696e47b185d51936b4 --local-dir checkpoints/local-2b
python demos/build-bookmark/bookmark.py --model checkpoints/local-2b
```

打开 <http://127.0.0.1:8789>。首次点击“找回步骤”时加载权重，每本说明书初次使用时计算其卡片的嵌入，同一服务进程内复用。首次安装和下载需要联网，使用本地权重运行时可以离线。

用于 CPU 实测的等值 FP32 副本可通过仓库提供的转换脚本准备，额外占用约 9 GB 磁盘空间：

```sh
python demos/embedding-dimensions/prepare_cpu.py --source checkpoints/local-2b --target checkpoints/local-2b-fp32 --verification checkpoints/build-bookmark-cpu-check.json
python demos/build-bookmark/bookmark.py --model checkpoints/local-2b-fp32
```

## 试一下

| 作品 | 页数 | 样例 A 的正确步骤 | 样例 B 的正确步骤 |
|---|---:|---|---|
| 纸片小屋 | 5 | 3 · 前门 | 5 · 烟囱 |
| 双帆船 | 4 | 3 · 左帆 | 4 · 右帆 |
| 蒸汽机车 | 4 | 2 · 锅炉 | 3 · 驾驶室 |
| 机器人面具 | 4 | 2 · 双眼 | 4 · 头饰和耳罩 |
| 向日葵 | 3 | 2 · 花瓣 | 3 · 花心 |

样例图改变了背景、摆放位置与角度。上传自己的照片时，请先选择对应作品。候选页会随结果一起显示，便于对照原图。

## 本机验证

Windows、Intel Core i5-9300H、16 GB 内存、Python 3.12、PyTorch 2.10.0 CPU、Transformers 5.3.0、Flask 3.1.3，使用上述 2B 权重的等值 FP32 副本。通过网页服务的真实推理结果如下。

| 输入 | 正确页 | 模型选择 |
|---|---:|---|
| 样例 A，已装蓝门 | 3 | 第 3 页，提示安装双窗 |
| 样例 B，已装烟囱 | 5 | 第 4 页，漏认烟囱。第 5 页已进入候选 |
| 额外的屋顶插画，旋转 −11° | 2 | 第 2 页，提示安装蓝门 |
| 纯色空白图 | 无 | 无法匹配 |

新增四本说明书的八张样例均通过同一网页接口运行。表中数字为“正确页 → 模型选择页”。

| 作品 | 样例 A | 样例 B |
|---|---|---|
| 双帆船 | 3 → 2，模型漏认左帆 | 4 → 4 |
| 蒸汽机车 | 2 → 2 | 3 → 3 |
| 机器人面具 | 2 → 2 | 4 → 4 |
| 向日葵 | 2 → 2 | 3 → 3 |

如果画面中的部件已经装好，可点击“我已经装好……了”翻到对应页。界面会标明该步由用户确认。以上验证使用程序绘制的插画，实物拍摄效果待验证。

## 素材

小屋的五张步骤卡、两张工作台样例及绘图源代码为本 demo 原创，按上游仓库的 Apache-2.0 许可提供。运行 `python demos/build-bookmark/make_cards.py` 可重新生成小屋插画。

其他四个作品由 Twemoji v14.0.2 图稿改编。Copyright 2019 Twitter, Inc and other contributors。原图及衍生卡片、样例依 CC BY 4.0 提供。改编包括按部件拆分拼装步骤、分步栅格化、变换摆放角度和背景。原图及许可全文位于 `artwork/`。安装可选绘图依赖 `PyMuPDF` 后运行 `python demos/build-bookmark/make_collages.py` 可离线重新生成这些图片。使用 demo 无需该依赖。[双帆船](https://github.com/twitter/twemoji/blob/v14.0.2/assets/svg/26f5.svg) · [蒸汽机车](https://github.com/twitter/twemoji/blob/v14.0.2/assets/svg/1f682.svg) · [机器人](https://github.com/twitter/twemoji/blob/v14.0.2/assets/svg/1f916.svg) · [向日葵](https://github.com/twitter/twemoji/blob/v14.0.2/assets/svg/1f33b.svg) · [图稿许可](https://creativecommons.org/licenses/by/4.0/)
