# Share Your WePM Demo

[中文](README_zh.md)

Built an on-device tool with WePM? Share a small, runnable demo that shows how WePM handles retrieval, generation, decision-making, or a workflow that combines them. Community demos go in `demos/`; the existing runnable examples remain in [`examples/`](../examples/README.md).

## How to contribute

1. **Fork [Tencent/WePocketModel](https://github.com/Tencent/WePocketModel).** Create a branch from `main`, add your demo under `demos/<demo-name>/`, and push it to your fork so reviewers can try it.
2. **Open an [issue](https://github.com/Tencent/WePocketModel/issues/new) in the upstream repository.** Start its title with `[DEMO]`, e.g. `[DEMO] Search local screenshots with WePM`. Link directly to the completed demo at a specific commit in your fork, and include the information listed below. Please don't open a PR yet.
3. **Wait for a maintainer to confirm in the issue.** We may ask for changes to the scope or reproduction steps. Once a maintainer confirms, you can open a PR.
4. **Open a PR from your fork to upstream `main`.** Link the approved issue in the description (e.g. `Closes #123`), summarize what changed, and report how you tested it. Keep the PR focused on your demo. Demos that fit the project and pass review may be merged into `main`.

## Demo requirements

- **Focused:** Show a concrete use case and explain what WePM does in it. Use a short lowercase, hyphenated folder name, such as `demos/screenshot-search/`.
- **Reproducible:** Include a `README.md` with setup and run commands, the WePM checkpoint and runtime used, dependencies, tested OS/hardware, and a small sample input with expected output. State any external services or network requirements.
- **Visual results:** Include screenshots, a GIF, or a short video in the demo `README.md` that shows the demo actually running. Demos with clear visual results are easier to review and more likely to be merged.
- **Small and self-contained:** Keep demo-specific code, configuration, and small samples inside its folder. Do not commit model weights, large media, generated artifacts, or machine-specific paths. Link to large downloads and walkthrough videos instead.
- **Safe to share:** Use assets you have permission to redistribute under terms compatible with the repository's [license](../LICENSE). Credit third-party assets and list their licenses. Do not include secrets, personal data, or proprietary material.

## What to include in a `[DEMO]` issue

Open **one issue per demo**. The description can be in English or Chinese.

- **Use case:** What does the demo do? Which WePM capabilities does it use?
- **Demo link:** A permalink to `demos/<demo-name>/` at a specific commit in your fork.
- **Environment and steps:** Checkpoint, runtime, tested OS/hardware, setup and run steps, and any external dependencies. Link to the demo README for details.
- **Result:** Paste a sample input and expected output, or attach a screenshot or short video that shows the working demo. Note any known limitations.
- **Licensing:** Confirm you have permission to share the code and assets, and list any third-party licenses.
