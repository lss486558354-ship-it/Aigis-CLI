"""Aigis CLI 关键时刻语音播报（复用 LongRun TTS 模式，默认关闭）。

适配自 Agent-LongRun-Framework 的 tts.py（MIT License，见同目录 audio/LICENSE）。

只在**两个时刻**说话：

    收到任务 →「<项目名> 开始任务，本轮可写 / 当前只读」
    本轮结束 →「<项目名> 本轮任务结束」

设计（与 LongRun 一致）：

* **固定短语预生成，随仓库分发**（`audio/`）：开始任务、只读、结束、
  flash 前缀/后缀、数字 1-60。运行时直接读文件，不联网。
* **变量实时合成**：项目名等按内容缓存到 `<项目>/.aigis/tts_cache/`。
* **本地 TTS 优先，edge-tts 是降级**：若存在 `tts_local.py` 且暴露
  `synthesize(text, cfg) -> bytes|None` 就先走本地；否则走 edge-tts
  （免费，偶发连不上，重试 2 次）。
* **播放用独立进程**：避免宿主很快退出导致后台线程被回收。
* **Aigis GUI 优先**：检测到 `AIGIS_GUI` / `AIGIS_TERMINAL` 时，自动播报
  交给 GUI 自己的语音播报，CLI TTS 不重复发声；显式设置
  `AIGIS_TTS_FORCE_CLI=1` 可强制 CLI 播报。

播报本身**永远不能影响门禁或任务结果**：配置、合成、播放异常全部吞掉。
与 LongRun 不同，Aigis CLI 默认 `enabled=False`，需显式 `/tts-on`。
配置存在 `<项目>/.aigis/tts.json`。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

# 中文音色：晓晓（女，温暖）、云希（男，沉稳）、云扬（男，播报感）
VOICES = {
    "xiaoxiao": "zh-CN-XiaoxiaoNeural",
    "yunxi": "zh-CN-YunxiNeural",
    "yunyang": "zh-CN-YunyangNeural",
    "yunjian": "zh-CN-YunjianNeural",
    "xiaoyi": "zh-CN-XiaoyiNeural",
}

DEFAULT = {
    "enabled": False,
    "voice": VOICES["xiaoxiao"],
    "rate": "-5%",
    "pitch": "+0Hz",
    "volume": 1.0,
}

TTS_COMMANDS = frozenset({
    "/tts-on",
    "/tts-off",
    "/tts-test",
    "/tts-status",
    "/tts-voice",
    "/tts-rate",
    "/tts-pitch",
})
GUI_PRIORITY_ENV_KEYS = ("AIGIS_GUI", "AIGIS_TERMINAL")
FORCE_CLI_ENV = "AIGIS_TTS_FORCE_CLI"
GUI_PRIORITY_NOTE = (
    "Aigis GUI 中优先使用 GUI 播报，CLI TTS 自动播报已暂停"
    "（如需强制 CLI，可设置 AIGIS_TTS_FORCE_CLI=1）。"
)


def _env_truthy(value: str | None) -> bool:
    return str(value or "").strip().lower() not in ("", "0", "false", "off", "no")


def gui_priority_active() -> bool:
    """Aigis GUI 上下文里由 GUI 语音播报优先，CLI TTS 不重复发声。"""
    if _env_truthy(os.environ.get(FORCE_CLI_ENV)):
        return False
    return any(_env_truthy(os.environ.get(key)) for key in GUI_PRIORITY_ENV_KEYS)


def broadcast_channel() -> str:
    return "gui" if gui_priority_active() else "cli"

# 预生成片段所在目录：运行时（D:/longrun）是 <STATE_DIR>/audio，
# 仓库里在 skills/longrun-tts/audio —— 两处都找。
def _find_audio_dir() -> Path:
    here = Path(__file__).resolve().parent
    for candidate in (here / "audio", here / "skills" / "longrun-tts" / "audio"):
        if candidate.is_dir():
            return candidate
    return here / "audio"


AUDIO_DIR = _find_audio_dir()

# 固定片段：clip 名 → 文本（scripts/gen_tts_audio.py 按这个生成）
CLIPS: dict[str, str] = {
    "start_writable": "开始任务，本轮可写",
    "start_readonly": "开始任务，当前只读",
    "done": "本轮任务结束",
    "flash_prefix": "开始任务，还剩",
    "flash_suffix": "分钟可写",
}

_NUM = ["零", "一", "二", "三", "四", "五", "六", "七", "八", "九"]


def zh_num(n: int) -> str:
    """0-99 的中文读法。"""
    if n < 10:
        return _NUM[n]
    tens, ones = divmod(n, 10)
    head = "十" if tens == 1 else _NUM[tens] + "十"
    return head if ones == 0 else head + _NUM[ones]


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------


def state_dir_for(project_root: Path | str) -> Path:
    """Aigis 项目的 TTS 状态目录：`<项目>/.aigis/`。"""
    return Path(project_root).expanduser().resolve() / ".aigis"


def config_path(state_dir: Path) -> Path:
    return state_dir / "tts.json"


def load_config(state_dir: Path) -> dict[str, Any]:
    cfg = dict(DEFAULT)
    path = config_path(state_dir)
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                cfg.update(data)
        except (OSError, ValueError):
            pass
    return cfg


def save_config(state_dir: Path, cfg: dict[str, Any]) -> None:
    state_dir.mkdir(parents=True, exist_ok=True)
    config_path(state_dir).write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# 合成
# ---------------------------------------------------------------------------


def _edge_synthesize(text: str, cfg: dict[str, Any], *, retries: int = 2) -> bytes | None:
    """用 edge-tts 合成 mp3 字节。失败返回 None，绝不抛。

    edge-tts 走 Microsoft 的在线服务，实测偶发连接被拒（3 次里挂 1 次）。
    所以重试 1-2 次再放弃；总耗时约 2-4 秒，在 hook 超时范围内。
    """
    try:
        import asyncio

        import edge_tts
    except ImportError:
        return None

    async def run() -> bytes:
        communicate = edge_tts.Communicate(
            text,
            cfg["voice"],
            rate=cfg.get("rate", "-5%"),
            pitch=cfg.get("pitch", "+0Hz"),
        )
        buf = bytearray()
        async for chunk in communicate.stream():
            if chunk.get("type") == "audio":
                buf.extend(chunk["data"])
        return bytes(buf)

    for attempt in range(retries + 1):
        try:
            data = asyncio.run(run())
            if data:
                return data
        except Exception:  # noqa: BLE001 - 网络/服务异常一律吞掉
            pass
        if attempt < retries:
            time.sleep(0.6)
    return None


def _local_synthesize(text: str, cfg: dict[str, Any]) -> bytes | None:
    """可选的本地 TTS 引擎。

    同目录下放一个 `tts_local.py`，暴露 `synthesize(text, cfg) -> bytes | None`
    （例如 VoxCPM / Kokoro）。存在且成功就用它；edge-tts 是没有本地引擎时的
    降级方案。
    """
    try:
        import tts_local  # type: ignore

        fn = getattr(tts_local, "synthesize", None)
        if fn is None:
            return None
        data = fn(text, cfg)
        return bytes(data) if data else None
    except Exception:  # noqa: BLE001
        return None


def _synthesize(text: str, cfg: dict[str, Any]) -> bytes | None:
    """本地 TTS 优先，失败则 edge-tts。"""
    data = _local_synthesize(text, cfg)
    if data:
        return data
    return _edge_synthesize(text, cfg)


# ---------------------------------------------------------------------------
# 预生成片段 & 变量缓存
# ---------------------------------------------------------------------------


def clip_path(name: str) -> Path:
    return AUDIO_DIR / f"{name}.mp3"


def _clip_bytes(name: str) -> bytes | None:
    path = clip_path(name)
    if path.is_file():
        try:
            data = path.read_bytes()
            return data or None
        except OSError:
            return None
    return None


def _num_bytes(n: int, cfg: dict[str, Any]) -> bytes | None:
    """数字片段：1-60 读预生成；其他现场合成并缓存。"""
    if 1 <= n <= 60:
        data = _clip_bytes(f"num_{n:02d}")
        if data:
            return data
    return _synthesize(zh_num(n) if n < 100 else str(n), cfg)


def _cache_path(state_dir: Path, text: str, cfg: dict[str, Any]) -> Path:
    key = f"{cfg.get('voice')}|{cfg.get('rate')}|{cfg.get('pitch')}|{text}"
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]
    return state_dir / "tts_cache" / f"{digest}.mp3"


def _text_bytes(text: str, cfg: dict[str, Any], state_dir: Path) -> bytes | None:
    """变量文本（项目名等）：先查缓存，没有就合成并写回缓存。"""
    if not text.strip():
        return None
    path = _cache_path(state_dir, text, cfg)
    if path.is_file():
        try:
            data = path.read_bytes()
            if data:
                return data
        except OSError:
            pass
    data = _synthesize(text, cfg)
    if data:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        except OSError:
            pass
    return data


def _clips_compatible(cfg: dict[str, Any]) -> bool:
    """片段是默认音色/语速/音调生成的；配置改过就不能用（音色会对不上）。"""
    return (
        AUDIO_DIR.is_dir()
        and cfg.get("voice") == DEFAULT["voice"]
        and cfg.get("rate") == DEFAULT["rate"]
        and cfg.get("pitch") == DEFAULT["pitch"]
    )


# ---------------------------------------------------------------------------
# 播放
# ---------------------------------------------------------------------------


class _PlaybackLock:
    """跨进程播放锁：同一时刻只允许一个播报在响，后到的排队等待。

    锁文件放在系统临时目录，按机器共享（不同项目/会话之间也互斥）。
    等待超时后照常播放，避免丢失播报。
    """

    def __init__(self, timeout: float = 20.0) -> None:
        self.timeout = timeout
        self._fh: Any = None
        self._locked = False

    def __enter__(self) -> "_PlaybackLock":
        try:
            fh = open(Path(tempfile.gettempdir()) / "longrun-tts-play.lock", "a+b")
            fh.seek(0, os.SEEK_END)
            if fh.tell() == 0:
                fh.write(b"0")
                fh.flush()
            fh.seek(0)
            deadline = time.monotonic() + self.timeout
            while True:
                try:
                    if os.name == "nt":
                        import msvcrt

                        msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    self._fh = fh
                    self._locked = True
                    return self
                except OSError:
                    if time.monotonic() >= deadline:
                        self._fh = fh
                        return self
                    time.sleep(0.05)
        except OSError:
            return self

    def __exit__(self, *exc: Any) -> None:
        fh = self._fh
        self._fh = None
        if fh is None:
            return
        try:
            if self._locked:
                fh.seek(0)
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            fh.close()
        except OSError:
            pass


def _play_serialized(blobs: list[bytes], volume: float) -> None:
    """加跨进程锁后播放，避免两条播报叠在一起。"""
    if not blobs:
        return
    with _PlaybackLock():
        _play_many(blobs, volume)


def _play_many(blobs: list[bytes], volume: float) -> None:
    """按顺序播放多段 mp3。"""
    if not blobs:
        return
    tmpdir = tempfile.mkdtemp(prefix="longrun-tts-")
    paths: list[str] = []
    try:
        for i, blob in enumerate(blobs):
            p = os.path.join(tmpdir, f"{i}.mp3")
            with open(p, "wb") as fh:
                fh.write(blob)
            paths.append(p)

        try:
            os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
            import contextlib
            import io

            with contextlib.redirect_stdout(io.StringIO()):
                import pygame.mixer

                pygame.mixer.init()
            pygame.mixer.music.set_volume(max(0.0, min(1.0, float(volume))))
            for p in paths:
                pygame.mixer.music.load(p)
                pygame.mixer.music.play()
                while pygame.mixer.music.get_busy():
                    time.sleep(0.05)
            return
        except Exception:  # noqa: BLE001
            pass

        # 退回：Windows 端用 powershell 的 MediaPlayer
        if os.name == "nt":
            import subprocess

            for p in paths:
                subprocess.run(
                    [
                        "powershell", "-NoProfile", "-Command",
                        f'(New-Object Media.SoundPlayer "{p}").PlaySync()',
                    ],
                    check=False,
                    capture_output=True,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    timeout=30,
                )
    finally:
        try:
            import shutil

            shutil.rmtree(tmpdir, ignore_errors=True)
        except Exception:  # noqa: BLE001
            pass


def _render(parts: list[dict[str, Any]], cfg: dict[str, Any], state_dir: Path) -> list[bytes]:
    """把 part 列表解析成 mp3 字节列表。"""
    blobs: list[bytes] = []
    for part in parts:
        kind = part.get("kind")
        if kind == "clip":
            name = str(part.get("name") or "")
            data = _clip_bytes(name)
            if data is None and name in CLIPS:
                data = _synthesize(CLIPS[name], cfg)  # 片段缺失：退回整句合成
            if data:
                blobs.append(data)
        elif kind == "num":
            try:
                n = int(part.get("n") or 0)
            except (TypeError, ValueError):
                n = 0
            data = _num_bytes(n, cfg)
            if data:
                blobs.append(data)
        elif kind == "text":
            data = _text_bytes(str(part.get("text") or ""), cfg, state_dir)
            if data:
                blobs.append(data)
    return blobs


def _send(payload: dict[str, Any], blocking: bool) -> None:
    """同步（blocking）或派生成独立进程播放。"""
    if blocking:
        blobs = _render(payload.get("parts") or [], payload.get("cfg") or DEFAULT,
                        Path(payload.get("state_dir") or "."))
        try:
            _play_serialized(blobs, (payload.get("cfg") or DEFAULT).get("volume", 1.0))
        except Exception:  # noqa: BLE001
            pass
        return

    # 只在「派生子进程失败」时走同步兜底；
    # 不能再对子进程 communicate(timeout=...) 等退出 —— 子进程要播完才退出，
    # 超时抛异常后兜底又播一遍，同一句话会叠着响两遍。
    try:
        import subprocess
        import sys

        kwargs: dict[str, Any] = {
            "stdin": subprocess.PIPE,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
        }
        if os.name == "nt":
            # CREATE_NO_WINDOW hides the console for the detached python child;
            # DETACHED_PROCESS alone lets Windows allocate a visible console.
            kwargs["creationflags"] = (
                getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                | getattr(subprocess, "CREATE_NO_WINDOW", 0)
            )
        else:
            kwargs["start_new_session"] = True
        proc = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "--say-stdin"],
            **kwargs,
        )
    except Exception:  # noqa: BLE001 - 派生失败才同步兜底
        try:
            blobs = _render(payload.get("parts") or [], payload.get("cfg") or DEFAULT,
                            Path(payload.get("state_dir") or "."))
            threading.Thread(
                target=lambda: _play_serialized(
                    blobs, (payload.get("cfg") or DEFAULT).get("volume", 1.0)
                ),
                daemon=False,
            ).start()
        except Exception:  # noqa: BLE001
            pass
        return

    # 把 payload 写进 stdin 后立刻关闭，不等子进程播放结束。
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    try:
        if proc.stdin is not None:
            proc.stdin.write(data)
            proc.stdin.close()
    except OSError:
        pass


def speak_parts(parts: list[dict[str, Any]], state_dir: Path, *, blocking: bool = False) -> None:
    """按 part 列表播放。parts 的 kind: clip / num / text。"""
    if not parts:
        return
    cfg = load_config(state_dir)
    if not cfg.get("enabled", False):
        return
    payload = {"parts": parts, "cfg": cfg, "state_dir": str(state_dir)}
    _send(payload, blocking)


def speak(text: str, state_dir: Path, *, blocking: bool = False) -> None:
    """播报任意一句话（整句合成，用于 /tts-test 等）。任何失败都静默。"""
    if not text.strip():
        return
    cfg = load_config(state_dir)
    if not cfg.get("enabled", False):
        return
    payload = {
        "parts": [{"kind": "text", "text": text}],
        "cfg": cfg,
        "state_dir": str(state_dir),
    }
    _send(payload, blocking)


def _cli() -> int:
    """独立进程入口：从 stdin 读 {parts, cfg, state_dir} 并播完。"""
    import sys

    for stream in (sys.stdin, sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                pass
    try:
        data = json.loads(sys.stdin.read() or "{}")
    except ValueError:
        return 0
    parts = data.get("parts") or []
    cfg = data.get("cfg") or DEFAULT
    state_dir = Path(data.get("state_dir") or ".")
    if not parts:
        return 0
    blobs = _render(parts, cfg, state_dir)
    if blobs:
        try:
            _play_serialized(blobs, cfg.get("volume", 1.0))
        except Exception:  # noqa: BLE001
            pass
    return 0


# ---------------------------------------------------------------------------
# 关键时刻的文案
# ---------------------------------------------------------------------------


def _project_name(state_dir: Path) -> str:
    """项目名：`<root>/.aigis` → `<root>`；兼容 LongRun 状态目录布局。"""
    p = state_dir.resolve()
    if p.name == ".aigis":
        project = p.parent.name
    elif p.name == ".longrun":
        project = p.parent.name
    elif p.parent.name == ".longrun":
        project = p.parent.parent.name
    else:
        project = p.name
    # 下划线 TTS 会念得怪：AgentSafe_ws → "AgentSafe ws"
    return project.replace("_", " ").strip() or "项目"


def say_received(state_dir: Path, writable: bool, turn: int | None = None, flash_left: int = 0) -> None:
    """开始任务：`<项目名> 开始任务，...可写 / 当前只读`（不念轮次）。

    turn 参数保留但不再播报 —— 听众不关心轮次数字。
    """
    if gui_priority_active():
        return
    cfg = load_config(state_dir)
    if not cfg.get("enabled", False):
        return
    project = _project_name(state_dir)

    if not _clips_compatible(cfg):
        # 片段不可用（没装 audio / 改过音色）：整句合成。
        if writable and flash_left > 0:
            speak(f"{project} 开始任务，还剩 {flash_left // 60} 分钟可写", state_dir)
        elif writable:
            speak(f"{project} 开始任务，本轮可写", state_dir)
        else:
            speak(f"{project} 开始任务，当前只读", state_dir)
        return

    parts: list[dict[str, Any]] = [{"kind": "text", "text": project}]
    if writable and flash_left > 0:
        minutes = max(1, int(flash_left // 60))
        parts.append({"kind": "clip", "name": "flash_prefix"})
        parts.append({"kind": "num", "n": minutes})
        parts.append({"kind": "clip", "name": "flash_suffix"})
    elif writable:
        parts.append({"kind": "clip", "name": "start_writable"})
    else:
        parts.append({"kind": "clip", "name": "start_readonly"})
    speak_parts(parts, state_dir)


def say_done(state_dir: Path, summary: str = "") -> None:
    """本轮结束：`<项目名> 本轮任务结束`。summary 不再播报。"""
    if gui_priority_active():
        return
    cfg = load_config(state_dir)
    if not cfg.get("enabled", False):
        return
    project = _project_name(state_dir)
    if not _clips_compatible(cfg):
        speak(f"{project} 本轮任务结束", state_dir)
        return
    speak_parts(
        [
            {"kind": "text", "text": project},
            {"kind": "clip", "name": "done"},
        ],
        state_dir,
    )


def say_test(state_dir: Path) -> bool:
    """试听一句；GUI 优先、语音关闭或合成/播放失败时返回 False。"""
    if gui_priority_active():
        return False
    cfg = load_config(state_dir)
    if not cfg.get("enabled", False):
        return False
    try:
        blobs = _render(
            [{"kind": "text", "text": "语音播报已就绪，当前音色试听中"}],
            cfg,
            state_dir,
        )
        if not blobs:
            return False
        _play_serialized(blobs, cfg.get("volume", 1.0))
        return True
    except Exception:  # noqa: BLE001
        return False


# ---------------------------------------------------------------------------
# CLI 接入：命令与自动播报（全部吞掉异常，绝不影响任务）
# ---------------------------------------------------------------------------


_RATE_RE = re.compile(r"^[+-]\d{1,3}%$")
_PITCH_RE = re.compile(r"^[+-]\d{1,2}Hz$", re.IGNORECASE)


def _normalize_rate(arg: str) -> str:
    value = (arg or "").strip() or "-5%"
    if not value.endswith("%"):
        value += "%"
    if not value.startswith(("+", "-")):
        value = "+" + value
    if not _RATE_RE.match(value):
        raise ValueError("语速格式应为 ±N%，例如 -10%")
    if abs(int(value[:-1])) > 50:
        raise ValueError("语速范围 -50%..+50%")
    return f"{int(value[:-1]):+d}%"


def _normalize_pitch(arg: str) -> str:
    value = (arg or "").strip() or "+0Hz"
    if not value.lower().endswith("hz"):
        value += "Hz"
    if not value.startswith(("+", "-")):
        value = "+" + value
    if not _PITCH_RE.match(value):
        raise ValueError("音调格式应为 ±NHz，例如 +20Hz")
    if abs(int(value[:-2])) > 20:
        raise ValueError("音调范围 -20Hz..+20Hz")
    return f"{int(value[:-2]):+d}Hz"


def handle_command(project_root: Path | str, head: str, arg: str = "") -> tuple[str, str]:
    """处理 `/tts-*`，返回 (提示文本, 级别: info|warning|error)。"""
    head = head.strip().lower()
    sdir = state_dir_for(project_root)
    cfg = load_config(sdir)
    try:
        if head == "/tts-on":
            cfg["enabled"] = True
            save_config(sdir, cfg)
            text = "语音播报已开启（默认关闭，仅在本轮开始/结束时播报）。"
            if gui_priority_active():
                text += "\n" + GUI_PRIORITY_NOTE
            return text, "info"
        if head == "/tts-off":
            cfg["enabled"] = False
            save_config(sdir, cfg)
            return "语音播报已关闭。", "info"
        if head == "/tts-test":
            if gui_priority_active():
                return GUI_PRIORITY_NOTE, "info"
            if not cfg.get("enabled", False):
                return "语音播报当前关闭，请先 /tts-on 再试听。", "warning"
            if not say_test(sdir):
                return "语音播报未能播放（缺少依赖、网络不可用或音频资源缺失）。", "warning"
            return "正在试听（播放完成前可能短暂等待）。", "info"
        if head == "/tts-status":
            state = "开启" if cfg.get("enabled", False) else "关闭"
            channel = (
                "Aigis GUI 优先（GUI 播报接管，CLI TTS 自动播报已暂停）"
                if gui_priority_active()
                else "CLI TTS"
            )
            lines = [
                f"语音播报：{state}",
                f"音色：{cfg.get('voice', '')}",
                f"语速：{cfg.get('rate', '')}",
                f"音调：{cfg.get('pitch', '')}",
                f"播报通道：{channel}",
                f"配置：{config_path(sdir)}",
            ]
            return "\n".join(lines), "info"
        if head == "/tts-voice":
            name = arg.strip().lower()
            if not name:
                return "可用音色：" + ", ".join(VOICES), "info"
            if name in VOICES:
                cfg["voice"] = VOICES[name]
            elif name.endswith("neural"):
                cfg["voice"] = arg.strip()
            else:
                return f"未知音色 {name}。可用：" + ", ".join(VOICES), "error"
            save_config(sdir, cfg)
            if not gui_priority_active():
                speak("音色已切换", sdir)
            return f"音色已切换到 {cfg['voice']}。", "info"
        if head == "/tts-rate":
            try:
                value = _normalize_rate(arg)
            except ValueError as exc:
                return f"/tts-rate: {exc}", "error"
            cfg["rate"] = value
            save_config(sdir, cfg)
            if not gui_priority_active():
                speak("语速已调整", sdir)
            return f"语速已设为 {value}。", "info"
        if head == "/tts-pitch":
            try:
                value = _normalize_pitch(arg)
            except ValueError as exc:
                return f"/tts-pitch: {exc}", "error"
            cfg["pitch"] = value
            save_config(sdir, cfg)
            if not gui_priority_active():
                speak("音调已调整", sdir)
            return f"音调已设为 {value}。", "info"
    except Exception as exc:  # noqa: BLE001 - TTS must never break the CLI
        return f"语音播报操作失败：{type(exc).__name__}: {exc}", "error"
    return "未知语音命令。", "error"


def announce_turn_started(
    project_root: Path | str,
    *,
    writable: bool,
    turn: int | None = None,
    flash_left: int = 0,
) -> bool:
    """自动播报本轮开始；任何异常吞掉。返回是否实际尝试播报。"""
    try:
        if gui_priority_active():
            return False
        sdir = state_dir_for(project_root)
        if not load_config(sdir).get("enabled", False):
            return False
        say_received(sdir, writable=writable, turn=turn, flash_left=flash_left)
        return True
    except Exception:  # noqa: BLE001
        return False


def announce_turn_done(project_root: Path | str) -> bool:
    """自动播报本轮结束；任何异常吞掉。返回是否实际尝试播报。"""
    try:
        if gui_priority_active():
            return False
        sdir = state_dir_for(project_root)
        if not load_config(sdir).get("enabled", False):
            return False
        say_done(sdir)
        return True
    except Exception:  # noqa: BLE001
        return False


if __name__ == "__main__":
    import sys as _sys

    raise SystemExit(_cli() if "--say-stdin" in _sys.argv else 0)
