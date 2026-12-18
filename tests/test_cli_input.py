"""交互输入：退格必须一次删掉整个汉字，不能在行尾留下空格。"""

from __future__ import annotations

import os
import pty
import select
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run_line(keys: bytes) -> bytes:
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "from run import _read_user_line\n"
        "print('RESULT', repr(_read_user_line('你：')), flush=True)\n"
    )
    pid, fd = pty.fork()
    if pid == 0:
        os.environ["TERM"] = "xterm-256color"
        os.environ["LANG"] = "en_US.UTF-8"
        os.environ["LC_ALL"] = "en_US.UTF-8"
        os.execv(sys.executable, [sys.executable, "-u", "-c", code])

    buf = b""
    sent = False
    # 子进程自己会在读到一行后退出；这里只负责喂按键。
    while True:
        readable, _, _ = select.select([fd], [], [], 2)
        if not readable:
            break
        try:
            chunk = os.read(fd, 8192)
        except OSError:
            break
        if not chunk:
            break
        buf += chunk
        if not sent and "你".encode() in buf:
            os.write(fd, keys)
            sent = True
        if b"RESULT" in buf or b"Traceback" in buf:
            break
    try:
        os.close(fd)
    except OSError:
        pass
    try:
        os.waitpid(pid, 0)
    except ChildProcessError:
        pass
    return buf


def test_backspace_deletes_whole_cjk_character():
    buf = _run_line("你".encode() + b"\x7f\n")
    text = buf.decode("utf-8", "replace")
    assert "Traceback" not in text
    assert b"\x08 \x08" not in buf
    assert "RESULT ''" in text


def test_backspace_one_of_two_cjk_characters_keeps_the_other():
    buf = _run_line("你好".encode() + b"\x7f\n")
    text = buf.decode("utf-8", "replace")
    assert "Traceback" not in text
    assert b"\x08 \x08" not in buf
    assert "RESULT '你'" in text
