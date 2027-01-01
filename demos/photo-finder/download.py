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
        self._done = int(kwargs.get("initial") or 0)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def update(self, n=1):
        self._done += int(n)
        set_progress(model={"done_bytes": self._done, "total_bytes": self._total})

    def close(self):
        pass

    def refresh(self):
        pass

    def set_description(self, desc):
        pass

    def set_postfix_str(self, s, refresh=True):
        pass

    def set_postfix(self, *args, **kwargs):
        pass


def is_downloaded() -> bool:
    """检查当前规格的模型是否已下载完整。"""
    return config.is_size_downloaded(config.current_model_size())


def is_size_downloaded(size: str) -> bool:
    """检查指定规格的模型是否已下载完整（用于切换前判断）。"""
    return config.is_size_downloaded(size)


def start_download() -> bool:
    global _dl_thread
    if is_downloaded():
        return False
    if _dl_thread and _dl_thread.is_alive():
        return False

    def run():
        try:
            from huggingface_hub import HfApi, hf_hub_download

            repo = config.current_model_repo()
            model_dir = config.current_model_dir()
            set_progress(
                job="model_download", running=True, stage="downloading",
                total=0, done=0, current="", error=None, percent=0.0,
                message="正在获取模型文件列表…",
            )
            files = sorted(HfApi().list_repo_files(repo))
            for i, name in enumerate(files):
                set_progress(
                    done=i, total=len(files), current=name,
                    message=f"下载 {i + 1}/{len(files)}：{name}",
                    percent=round(i / len(files), 4),
                )
                hf_hub_download(
                    repo_id=repo, filename=name,
                    local_dir=str(model_dir), tqdm_class=_TqdmToProgress,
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
