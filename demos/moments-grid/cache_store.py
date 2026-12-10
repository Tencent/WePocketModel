"""Two-level inference cache and temporary session storage with TTL cleanup."""

from __future__ import annotations

import atexit
import hashlib
import json
import os
import shutil
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from media import NormalizedImage, normalize_image

ALLOWED_ASSET_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


class CacheStore:
    """In-memory + optional disk JSON cache keyed by model fingerprint and content."""

    def __init__(self, cache_dir: Path | None = None, *, enabled: bool = True) -> None:
        self.enabled = enabled
        self.cache_dir = cache_dir
        self._lock = threading.Lock()
        self._mem: dict[str, Any] = {}
        if self.enabled and self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _key_hash(namespace: str, parts: tuple[str, ...]) -> str:
        payload = json.dumps([namespace, *parts], ensure_ascii=False, separators=(",", ":"))
        return f"{namespace}_{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:32]}"

    def _get(self, key: str) -> Any | None:
        if not self.enabled:
            return None
        with self._lock:
            if key in self._mem:
                return self._mem[key]
        if self.cache_dir is not None:
            path = self.cache_dir / f"{key}.json"
            if path.is_file():
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                except Exception:
                    return None
                with self._lock:
                    self._mem[key] = data
                return data
        return None

    def _set(self, key: str, value: Any) -> None:
        if not self.enabled:
            return
        with self._lock:
            self._mem[key] = value
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            target = self.cache_dir / f"{key}.json"
            tmp = self.cache_dir / f".{key}.{uuid.uuid4().hex[:8]}.tmp"
            try:
                tmp.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
                os.replace(tmp, target)
            except Exception:
                try:
                    tmp.unlink(missing_ok=True)
                except Exception:
                    pass

    def get_image_cache(self, fingerprint: str, image_sha256: str) -> dict[str, Any] | None:
        key = self._key_hash("img", (fingerprint, image_sha256))
        return self._get(key)

    def set_image_cache(self, fingerprint: str, image_sha256: str, data: dict[str, Any]) -> None:
        key = self._key_hash("img", (fingerprint, image_sha256))
        self._set(key, data)

    def get_score_cache(
        self, fingerprint: str, image_sha256: str, theme_normalized: str
    ) -> dict[str, Any] | None:
        key = self._key_hash("score", (fingerprint, image_sha256, theme_normalized))
        return self._get(key)

    def set_score_cache(
        self,
        fingerprint: str,
        image_sha256: str,
        theme_normalized: str,
        data: dict[str, Any],
    ) -> None:
        key = self._key_hash("score", (fingerprint, image_sha256, theme_normalized))
        self._set(key, data)

    def get_text_embedding(self, fingerprint: str, text: str) -> np.ndarray | None:
        key = self._key_hash("txt", (fingerprint, text.strip()))
        data = self._get(key)
        if not data or "embedding" not in data:
            return None
        return np.asarray(data["embedding"], dtype=np.float32)

    def set_text_embedding(self, fingerprint: str, text: str, vector: np.ndarray) -> None:
        key = self._key_hash("txt", (fingerprint, text.strip()))
        self._set(key, {"embedding": [float(x) for x in vector.tolist()]})


@dataclass
class StoredPhoto:
    """Normalized photo stored within a session."""

    id: str
    filename: str
    full_name: str
    thumb_name: str
    full_path: Path
    thumb_path: Path
    width: int
    height: int
    taken_at: str | None
    sha256: str
    sharpness: float
    gray64: np.ndarray
    note: str = ""

    def read_full_bytes(self) -> bytes:
        return self.full_path.read_bytes()

    def to_initial_item(self, session_id: str) -> dict[str, Any]:
        return {
            "id": self.id,
            "filename": self.filename,
            "thumbUrl": f"/api/sessions/{session_id}/assets/{self.thumb_name}",
            "fullUrl": f"/api/sessions/{session_id}/assets/{self.full_name}",
            "width": self.width,
            "height": self.height,
            "takenAt": self.taken_at,
            "burstGroupId": f"g_{self.id}",
            "burstSize": 1,
            "sharpness": round(float(self.sharpness), 4),
            "category": "other",
            "categorySource": "embedding",
            "themeScore": 0.0,
            "excludePenalty": 0.0,
            "qualityScore": 0.5,
            "scoreProbs": [0.05, 0.1, 0.5, 0.25, 0.1],
        }


@dataclass
class SessionData:
    """Active photo session (sample or uploaded local photos)."""

    session_id: str
    album_name: str
    temp_dir: Path
    photos: dict[str, StoredPhoto]
    photo_order: list[str]
    is_sample: bool = False
    manual_categories: dict[str, str] = field(default_factory=dict)
    last_curate: dict[str, Any] | None = None
    caption_attempts: int = 0
    last_accessed: float = field(default_factory=time.monotonic)


class SessionManager:
    """Manage sample and uploaded sessions, safe asset paths, and TTL cleanup."""

    def __init__(self, sample_dir: Path, *, ttl_seconds: float = 7200.0) -> None:
        self.sample_dir = Path(sample_dir)
        self.ttl_seconds = ttl_seconds
        self._lock = threading.RLock()
        self._sessions: dict[str, SessionData] = {}
        self._temp_dirs: set[Path] = set()
        self._closed = False
        atexit.register(self.cleanup_all)

    def _make_temp_dir(self, prefix: str = "wepm_moments_") -> Path:
        path = Path(tempfile.mkdtemp(prefix=prefix)).resolve()
        self._temp_dirs.add(path)
        return path

    def get_sample_session(self) -> SessionData:
        with self._lock:
            existing = self._sessions.get("sample")
            if existing is not None:
                existing.last_accessed = time.monotonic()
                return existing

            manifest_path = self.sample_dir / "manifest.json"
            if not manifest_path.is_file():
                raise FileNotFoundError(
                    f"Sample manifest not found: {manifest_path}. "
                    "Run scripts/prepare_samples.py to generate sample_photos/."
                )
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            album_name = manifest.get("albumName") or "海边周末样例"
            entries = manifest.get("photos") or []
            if not entries:
                raise ValueError(f"Sample manifest has no photos: {manifest_path}")

            temp_dir = self._make_temp_dir("wepm_moments_sample_")
            photos: dict[str, StoredPhoto] = {}
            order: list[str] = []
            for idx, entry in enumerate(entries, start=1):
                photo_id = str(entry.get("id") or f"p_{idx:02d}")
                filename = str(entry["filename"])
                src_path = (self.sample_dir / filename).resolve()
                if not src_path.is_file():
                    raise FileNotFoundError(f"Sample photo missing: {src_path}")
                norm = normalize_image(src_path.read_bytes())
                taken_at = entry.get("takenAt") or norm.taken_at
                stored = self._store_normalized(
                    temp_dir=temp_dir,
                    photo_id=photo_id,
                    filename=filename,
                    norm=norm,
                    taken_at=taken_at,
                    note=str(entry.get("note") or ""),
                )
                photos[photo_id] = stored
                order.append(photo_id)

            session = SessionData(
                session_id="sample",
                album_name=album_name,
                temp_dir=temp_dir,
                photos=photos,
                photo_order=order,
                is_sample=True,
            )
            self._sessions["sample"] = session
            return session

    def create_upload_session(
        self, uploaded_files: list[tuple[str, bytes]], *, album_name: str = "本地照片"
    ) -> SessionData:
        self.cleanup_expired()
        session_id = f"u_{uuid.uuid4().hex[:12]}"
        temp_dir = self._make_temp_dir(f"wepm_moments_{session_id}_")
        photos: dict[str, StoredPhoto] = {}
        order: list[str] = []

        for idx, (filename, raw_bytes) in enumerate(uploaded_files, start=1):
            try:
                norm = normalize_image(raw_bytes)
            except Exception:
                continue
            photo_id = f"p_{idx:02d}"
            safe_name = Path(filename).name if filename else f"{photo_id}.jpg"
            stored = self._store_normalized(
                temp_dir=temp_dir,
                photo_id=photo_id,
                filename=safe_name,
                norm=norm,
                taken_at=norm.taken_at,
            )
            photos[photo_id] = stored
            order.append(photo_id)

        if not photos:
            shutil.rmtree(temp_dir, ignore_errors=True)
            self._temp_dirs.discard(temp_dir)
            raise ValueError("未能解析任何有效的图片文件")

        session = SessionData(
            session_id=session_id,
            album_name=album_name,
            temp_dir=temp_dir,
            photos=photos,
            photo_order=order,
            is_sample=False,
        )
        with self._lock:
            self._sessions[session_id] = session
        return session

    @staticmethod
    def _store_normalized(
        *,
        temp_dir: Path,
        photo_id: str,
        filename: str,
        norm: NormalizedImage,
        taken_at: str | None,
        note: str = "",
    ) -> StoredPhoto:
        full_name = f"{photo_id}_full.jpg"
        thumb_name = f"{photo_id}_thumb.jpg"
        full_path = temp_dir / full_name
        thumb_path = temp_dir / thumb_name
        full_path.write_bytes(norm.rgb_bytes)
        thumb_path.write_bytes(norm.thumb_bytes)
        return StoredPhoto(
            id=photo_id,
            filename=filename,
            full_name=full_name,
            thumb_name=thumb_name,
            full_path=full_path,
            thumb_path=thumb_path,
            width=norm.width,
            height=norm.height,
            taken_at=taken_at,
            sha256=norm.sha256,
            sharpness=norm.sharpness,
            gray64=norm.gray64,
            note=note,
        )

    def get_session(self, session_id: str) -> SessionData | None:
        if session_id == "sample":
            return self.get_sample_session()
        with self._lock:
            session = self._sessions.get(session_id)
            if session is not None:
                session.last_accessed = time.monotonic()
            return session

    def save_session_asset(self, session: SessionData, prefix: str, data: bytes) -> tuple[str, str]:
        """Write an image asset (contact sheet / reference) into session temp_dir."""
        digest = hashlib.sha256(data).hexdigest()[:12]
        name = f"{prefix}_{digest}.jpg"
        path = session.temp_dir / name
        path.write_bytes(data)
        url = f"/api/sessions/{session.session_id}/assets/{name}"
        return name, url

    def resolve_asset_path(self, session_id: str, name: str) -> Path:
        """Strictly validate asset name and return resolved path inside session temp_dir."""
        if (
            not name
            or "/" in name
            or "\\" in name
            or ".." in name
            or Path(name).name != name
        ):
            raise ValueError("invalid asset name")
        if Path(name).suffix.lower() not in ALLOWED_ASSET_EXTENSIONS:
            raise ValueError("unsupported asset extension")

        session = self.get_session(session_id)
        if session is None:
            raise KeyError(f"unknown session: {session_id}")

        base = session.temp_dir.resolve()
        candidate = (base / name).resolve()
        try:
            candidate.relative_to(base)
        except ValueError as exc:
            raise ValueError("path traversal detected") from exc
        if not candidate.is_file():
            raise FileNotFoundError(name)
        return candidate

    def cleanup_expired(self) -> int:
        """Remove uploaded sessions idle past ttl_seconds."""
        now = time.monotonic()
        removed = 0
        with self._lock:
            expired_ids = [
                sid
                for sid, sess in self._sessions.items()
                if not sess.is_sample and (now - sess.last_accessed) > self.ttl_seconds
            ]
            for sid in expired_ids:
                sess = self._sessions.pop(sid, None)
                if sess is not None:
                    shutil.rmtree(sess.temp_dir, ignore_errors=True)
                    self._temp_dirs.discard(sess.temp_dir)
                    removed += 1
        return removed

    def cleanup_all(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            dirs = list(self._temp_dirs)
            self._temp_dirs.clear()
            self._sessions.clear()
        for path in dirs:
            shutil.rmtree(path, ignore_errors=True)
