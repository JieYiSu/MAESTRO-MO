"""项目配置和 .env 读取工具。

不依赖 python-dotenv，避免 EvoX 实验环境增加额外依赖。进程环境变量优先级
高于项目 .env 文件，便于在服务器或任务调度器中覆盖本地配置。
"""

from __future__ import annotations

import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
import time
from typing import Mapping

PROJECT_ENV = Path(__file__).resolve().parents[2] / ".env"


def _strip_quotes(value: str) -> str:
    value = value.strip()
    # 仅去掉引号外且前面有空白的行尾注释，保留密钥中的 # 字符。
    quote = value[:1] if value.startswith(("'", '"')) else None
    for i, char in enumerate(value):
        if quote:
            if i and char == quote and value[i - 1] != "\\":
                quote = None
        elif char == "#" and i and value[i - 1].isspace():
            value = value[:i].rstrip()
            break
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value


def load_env_file(path: str | Path) -> dict[str, str]:
    """读取简单 KEY=VALUE 格式的环境文件。"""

    path = Path(path)
    if not path.exists():
        return {}
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key:
            values[key] = _strip_quotes(value)
    return values


def load_project_env(path: str | Path | None = None) -> dict[str, str]:
    """读取 ``code/.env``，并用进程环境变量覆盖同名字段。"""

    values = load_env_file(PROJECT_ENV if path is None else path)

    for key in list(values) + ["LLM_ENDPOINT", "LLM_MODEL", "LLM_API_KEY", "LLM_TIMEOUT"]:
        if key in os.environ:
            values[key] = os.environ[key]
    return values


def save_project_api_key(api_key: str, original: bytes) -> None:
    """只替换已核验的密钥，保留原文件的注释、BOM 和换行格式。"""

    text = original.decode("utf-8-sig")
    field = re.compile(r"^([ \t]*LLM_API_KEY[ \t]*=)[^\r\n]*?([ \t]+#[^\r\n]*)?(?=\r?$)", re.MULTILINE)
    updated, count = field.subn(lambda match: match[1] + api_key + (match[2] or ""), text)
    if not count:
        newline = "\r\n" if "\r\n" in text else "\n"
        if text and not text.endswith("\n"):
            text += newline
        updated = text + "LLM_API_KEY=" + api_key + newline
    encoding = "utf-8-sig" if original.startswith(b"\xef\xbb\xbf") else "utf-8"

    stream = NamedTemporaryFile(dir=PROJECT_ENV.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            stream.write(updated.encode(encoding))
        # Windows 可能短暂锁定刚写入的文件。每次替换前确认用户未修改原配置。
        for attempt in range(4):
            try:
                if PROJECT_ENV.read_bytes() != original:
                    raise OSError(".env 已被修改，请重新启动实验以读取最新配置。")
                temporary.replace(PROJECT_ENV)
                return
            except PermissionError:
                if attempt == 3:
                    raise
                time.sleep(0.1 * (attempt + 1))
    finally:
        temporary.unlink(missing_ok=True)


def llm_config(values: Mapping[str, str] | None = None) -> dict[str, str | float]:
    """返回统一 Agent 后端所需的配置。"""

    values = dict(values or load_project_env())
    return {
        "endpoint": values.get("LLM_ENDPOINT") or values.get("LLM_BASE_URL") or values.get("OPENAI_BASE_URL", ""),
        "model": values.get("LLM_MODEL", ""),
        "api_key": values.get("LLM_API_KEY", ""),
        "timeout": float(values.get("LLM_TIMEOUT", "120")),
    }

