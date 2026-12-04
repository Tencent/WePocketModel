# 分享你的 WePM Demo

[English](README.md)

欢迎分享基于 WePocketModel 的社区 Demo，展示检索、生成、决策或多种能力协同的实际用法。社区 Demo 放在 `demo/`，现有可运行示例仍位于 [`examples/`](../examples/README.md)。

## 提交流程

1. **Fork [Tencent/WePocketModel](https://github.com/Tencent/WePocketModel)。** 从 `main` 创建分支，把完成的 Demo 放在 `demo/<demo-name>/`，并推送到自己的 fork。
2. **到上游仓库[提交 Issue](https://github.com/Tencent/WePocketModel/issues/new)。** 标题以 `[DEMO]` 开头，例如 `[DEMO] 使用 WePM 检索本地截图`。附上 fork 中对应提交下的 Demo 链接，并按下方要求提供信息。此时先不要提 PR。
3. **等待维护者在 Issue 中确认。** 维护者可能会请你调整范围或补充复现信息。确认后可以提 PR，但不代表一定合并。
4. **从 fork 向上游 `main` 提 PR。** 在描述中关联获确认的 Issue（如 `Closes #123`），说明改动和测试方式。请只提交与 Demo 相关的改动；符合项目范围并通过审查后，可合并到主分支。

## Demo 规范

- **场景明确：** 说明要解决的问题，以及 WePM 在其中的作用。目录名用小写字母和连字符，例如 `demo/screenshot-search/`。
- **可复现：** 在 Demo 的 `README.md` 中写明安装与运行命令、使用的 WePM 权重和运行时、依赖、已验证的系统和硬件，并给出小型样例输入及预期输出。若依赖外部服务或网络，也请注明。
- **轻量且独立：** 将 Demo 代码、配置和小型样例放在自己的目录内。不提交模型权重、大型媒体、生成产物或机器专属路径；大文件及演示视频请提供链接。
- **可公开分享：** 确认素材有权按与仓库[许可证](../LICENSE)兼容的条款分发，标明第三方素材来源及许可证。不提交密钥、个人信息或非公开材料。

## `[DEMO]` Issue 规范

每个 Demo 开一个 Issue，正文可用中文或英文，至少包含：

- **使用场景：** Demo 做什么，使用了 WePM 的哪些能力？
- **Demo 链接：** 指向 fork 中特定提交下 `demo/<demo-name>/` 的永久链接。
- **运行环境和步骤：** 权重版本、运行时、已验证的系统和硬件、安装与运行步骤、外部依赖；详情可链接到 Demo README。
- **演示结果：** 给出样例输入和预期输出，或附上展示运行结果的截图、短视频；如有已知限制，请注明。
- **授权说明：** 确认代码和素材可以公开分享，并列明第三方许可证。
