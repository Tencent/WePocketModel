"""把 WePM MLX 模型下载到本地数据目录。"""

from __future__ import annotations

import threading
import traceback

import config
from store import set_progress

_dl_thread: threading.Thread | None = None


class _TqdmToProgress:
    """极简 tqdm 兼容类，把单文件下载进度写入 progress.json。"""

    def __init__(self, **kwargs):
        self._total = kwargs.get("total") or None
        self._done = 0

    def update(self, n=1):
        self._done += int(n)
        set_progress(model={"done_bytes": self._done, "total_bytes": self._total})

    def close(self):
        pass

    def refresh(self):
        pass

    def set_description(self, desc):
        pass


def is_downloaded() -> bool:
    if not config.MODEL_DIR.is_dir():
        return False
    if not (config.RUNTIME_DIR / "wepm_mlx").is_dir():
        return False
    idx_file = config.MODEL_DIR / "model.safetensors.index.json"
    if not idx_file.is_file():
        return False
    try:
        import json

        data = json.loads(idx_file.read_text(encoding="utf-8"))
        shards = {config.MODEL_DIR / name for name in data.get("weight_map", {}).values()}
        return bool(shards) and all(p.is_file() for p in shards)
    except (OSError, ValueError):
        return False


def start_download() -> bool:
    global _dl_thread
    if is_downloaded():
        return False
    if _dl_thread and _dl_thread.is_alive():
        return False

    def run():
        try:
            from huggingface_hub import HfApi, hf_hub_download

            set_progress(
                job="model_download", running=True, stage="downloading",
                total=0, done=0, current="", error=None, percent=0.0,
                message="正在获取模型文件列表…",
            )
            files = sorted(HfApi().list_repo_files(config.MODEL_REPO))
            for i, name in enumerate(files):
                set_progress(
                    done=i, total=len(files), current=name,
                    message=f"下载 {i + 1}/{len(files)}：{name}",
                    percent=round(i / len(files), 4),
                )
                hf_hub_download(
                    repo_id=config.MODEL_REPO, filename=name,
                    local_dir=str(config.MODEL_DIR), tqdm_class=_TqdmToProgress,
                )
            set_progress(
                running=False, stage="done", total=len(files), done=len(files),
                percent=1.0, message="模型下载完成",
            )
        except Exception as e:
            traceback.print_exc()
            set_progress(running=False, stage="error", error=f"{type(e).__name__}: {e}")

    _dl_thread = threading.Thread(target=run, name="model-download", daemon=True)
    _dl_thread.start()
    return True
