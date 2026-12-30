"""Opening an attached file in a process of its own, with a hard memory and time limit."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
import sys
import threading
import time
from collections import OrderedDict
from typing import Any, BinaryIO

from .document_intake import MAX_FILE_BYTES, Document, IntakeError, Sheet

logger = logging.getLogger("ai_assistant")

HELPERS = 2
OPEN_SECONDS = 12.0
WAIT_SECONDS = 15.0
START_SECONDS = 30.0  # loading the libraries on a busy machine
MEMORY_MB = 700  # beyond what a helper with its libraries loaded uses
FILES_PER_HELPER = 200  # then a fresh one, so that nothing piles up
MAX_ANSWER_BYTES = 80_000_000
REFUSED_FOR_SECONDS = 600.0

TOO_MUCH = ("Opening the file takes far more memory or time than a roster ever needs, so it was stopped. "
            "Export only the needed tab or pages, or attach a screenshot.")
TOO_SLOW = ("Opening the file took too long just now. Try it once more in a minute; if that happens again, export only the "
            "needed tab or pages, or attach a screenshot.")
NOT_NOW = "The file could not be opened just now. Try again in a few seconds."
BUSY = "Too many files are being opened at the moment. Try again in a few seconds."

_CHILD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "file_opener_child.py")
# All a helper is told about this machine: enough for Python and its libraries to start.
_ENVIRONMENT = ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "TMPDIR", "HOME", "USERPROFILE", "APPDATA", "LANG", "LC_ALL",
                "LD_LIBRARY_PATH", "VIRTUAL_ENV")


class _Lost(Exception):
    """The helper is gone: killed, out of memory, or it could not start."""


class _TimeUp(_Lost):
    """It was stopped by the time limit."""


def write_part(pipe: BinaryIO, data: bytes) -> None:
    pipe.write(len(data).to_bytes(8, "big"))
    pipe.write(data)


def read_part(pipe: BinaryIO, limit: int) -> bytes:
    size = pipe.read(8)
    length = int.from_bytes(size, "big")
    if len(size) < 8 or length > limit:
        raise _Lost
    data = pipe.read(length)
    if len(data) < length:
        raise _Lost
    return data


class _Helper:
    def __init__(self) -> None:
        self.files = 0
        self.succeeded = False  # its successor is there; it goes as soon as it is free
        flags = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {"start_new_session": True}
        self.process = subprocess.Popen(
            [sys.executable, _CHILD, str(MEMORY_MB)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            env={k: v for k, v in os.environ.items() if k.upper() in _ENVIRONMENT}, **flags)
        self.ready = False

    def _within(self, seconds: float, work: Any) -> Any:
        """`work()`, which blocks on the pipes; the kill ends the waiting."""
        time_is_up = threading.Event()

        def stop() -> None:
            time_is_up.set()
            self.process.kill()

        watch = threading.Timer(seconds, stop)
        watch.daemon = True
        watch.start()
        try:
            return work()
        except (_Lost, OSError, ValueError) as error:
            raise (_TimeUp if time_is_up.is_set() else _Lost) from error
        finally:
            watch.cancel()

    def wait_until_ready(self) -> None:
        if not self.ready:
            self._within(START_SECONDS, lambda: read_part(self.process.stdout, 16))
            self.ready = True

    def open(self, file_bytes: bytes, file_name: str) -> dict[str, Any]:
        self.files += 1

        def work() -> dict[str, Any]:
            write_part(self.process.stdin, file_name[:300].encode("utf-8", "replace"))
            write_part(self.process.stdin, file_bytes)
            self.process.stdin.flush()
            answer = json.loads(read_part(self.process.stdout, MAX_ANSWER_BYTES))
            answer["pictures"] = [read_part(self.process.stdout, MAX_ANSWER_BYTES) for _ in range(answer.get("pictures", 0))]
            return answer

        return self._within(OPEN_SECONDS, work)

    def stop(self) -> None:
        self.process.kill()
        for pipe in (self.process.stdin, self.process.stdout):
            try:
                pipe.close()
            except OSError:
                pass
        self.process.wait()


_free = threading.BoundedSemaphore(HELPERS)
_idle: list[_Helper] = []
_lock = threading.Lock()
# Files that were stopped, by their fingerprint: sent again they are refused at once.
_refused: OrderedDict[str, float] = OrderedDict()
# Files that ran into the time limit once: that can be the machine's fault, twice is the file's.
_slow: OrderedDict[str, float] = OrderedDict()


def _remember(marks: OrderedDict[str, float], mark: str) -> None:
    with _lock:
        marks[mark] = time.monotonic() + REFUSED_FOR_SECONDS
        while len(marks) > 100:
            marks.popitem(last=False)


def _take() -> _Helper:
    with _lock:
        helper = _idle.pop() if _idle else None
    if helper and helper.process.poll() is None:
        return helper
    if helper:
        helper.stop()
    return _Helper()


def _give_back(helper: _Helper) -> None:
    with _lock:
        if len(_idle) < HELPERS and not helper.succeeded:
            _idle.append(helper)
            return
    helper.stop()


def _replace() -> None:
    """A new helper in place of a lost one, so that the next file does not wait for it."""
    try:
        helper = _Helper()
        helper.wait_until_ready()
        _give_back(helper)
    except (_Lost, OSError) as error:
        logger.warning("file opener: no replacement could be started: %s", type(error).__name__)


def _renew(old: _Helper) -> None:
    """A successor for a helper that opened its share of files. The old one stays in use until the
    new one is ready: otherwise some owner's file waits for the start."""
    try:
        new = _Helper()
        new.wait_until_ready()
    except (_Lost, OSError) as error:
        logger.warning("file opener: no successor could be started: %s", type(error).__name__)
        return  # the old one goes on
    with _lock:
        old.succeeded = True
        waiting = old in _idle  # if not, it is opening a file, and `_give_back` ends it
        if waiting:
            _idle.remove(old)
    if waiting:
        old.stop()
    _give_back(new)


def _open_in(helper: _Helper, file_bytes: bytes, file_name: str) -> dict[str, Any]:
    """The answer of a helper that is ready for the file."""
    try:
        helper.wait_until_ready()
    except _Lost as error:
        logger.error("file opener: the helper process could not be started: %s", type(error).__name__)
        raise IntakeError(NOT_NOW) from error
    return helper.open(file_bytes, file_name)


def open_document(file_bytes: bytes, file_name: str) -> Document:
    """`document_intake.open_document` behind the limits above. Raises only IntakeError, with
    a sentence for the owner."""
    if not file_bytes:
        raise IntakeError("The attached file was empty.")
    if len(file_bytes) > MAX_FILE_BYTES:
        raise IntakeError("The file is larger than 10 MB.")
    mark = hashlib.sha256(file_bytes).hexdigest()
    with _lock:
        if _refused.get(mark, 0.0) > time.monotonic():
            raise IntakeError(TOO_MUCH)
    if not _free.acquire(timeout=WAIT_SECONDS):
        logger.warning("file opener: busy, a file was turned away")
        raise IntakeError(BUSY)
    helper = None
    try:
        try:
            helper = _take()
            try:
                answer = _open_in(helper, file_bytes, file_name or "")
            except _TimeUp:
                raise
            except _Lost:
                # A helper that meets its own limit says so. One that is simply gone was more likely
                # ended by the machine (short of memory during a solve), so the file gets a second one.
                logger.warning("file opener: the helper was lost, the file is opened once more")
                helper.stop()
                helper = _Helper()
                answer = _open_in(helper, file_bytes, file_name or "")
        except _TimeUp as error:
            with _lock:
                first_time = _slow.get(mark, 0.0) <= time.monotonic()
            if first_time:
                logger.warning("file opener: a file of %d bytes ran into the time limit", len(file_bytes))
                _remember(_slow, mark)
                raise IntakeError(TOO_SLOW) from error
            answer = {"too_much": True}
        except _Lost:
            answer = {"too_much": True}
        except OSError as error:
            logger.error("file opener: no helper process: %s", type(error).__name__)
            raise IntakeError(NOT_NOW) from error
        if answer.get("too_much"):
            logger.warning("file opener: a file of %d bytes was stopped", len(file_bytes))
            _remember(_refused, mark)
        else:
            used, helper = helper, None
            _give_back(used)
            if used.files == FILES_PER_HELPER:
                threading.Thread(target=_renew, args=(used,), name="file-opener", daemon=True).start()
    finally:
        if helper is not None:
            helper.stop()
            threading.Thread(target=_replace, name="file-opener", daemon=True).start()
        _free.release()
    if answer.get("too_much"):
        raise IntakeError(TOO_MUCH)
    if "error" in answer:
        raise IntakeError(str(answer["error"]))
    return unpack(answer)


# A Document as JSON
def pack(document: Document) -> dict[str, Any]:
    return {"source": document.source, "notes": document.notes, "sheets": [
        [s.title, [[r, c, t] for (r, c), t in s.cells.items()], [[r, c, t] for (r, c), t in s.fills.items()], s.merges,
         [[r, c, v] for (r, c), v in s.unsure.items()]] for s in document.sheets]}


def unpack(answer: dict[str, Any]) -> Document:
    def by_place(items: list) -> dict[tuple[int, int], Any]:
        return {(r, c): value for r, c, value in items}

    sheets = [Sheet(title, by_place(cells), by_place(fills), [tuple(m) for m in merges], by_place(unsure))
              for title, cells, fills, merges, unsure in answer["sheets"]]
    return Document(sheets, answer["source"], answer["notes"], answer["pictures"])
