"""The helper process of `file_opener.py`: opens one attached file after the other."""
from __future__ import annotations

import importlib
import json
import os
import sys
import types


def _limit_memory(extra_mb: int) -> None:
    """From here on this process cannot get more than `extra_mb` beyond what it uses now."""
    if os.name == "nt":
        _limit_memory_windows(extra_mb)
        return
    import resource

    for kind in (resource.RLIMIT_FSIZE, resource.RLIMIT_CORE):
        resource.setrlimit(kind, (0, 0))
    if sys.platform == "darwin":  # macOS refuses a limit on the address space
        _watch_memory(extra_mb)
        return
    try:  # if the machine runs out of memory all the same, this is the process to end
        with open("/proc/self/oom_score_adj", "w") as handle:
            handle.write("1000")
    except OSError:
        pass
    used = 0
    try:
        with open("/proc/self/statm") as handle:
            used = int(handle.read().split()[0]) * resource.getpagesize()
    except OSError:
        pass
    limit = used + extra_mb * 1_048_576
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))


def _watch_memory(extra_mb: int) -> None:
    """The limit where the system has none: this process ends itself as soon as it uses more."""
    import resource
    import threading
    import time

    unit = 1 if sys.platform == "darwin" else 1024  # macOS counts in bytes, Linux in KB

    def used() -> int:
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit

    limit = used() + extra_mb * 1_048_576

    def watch() -> None:
        while used() <= limit:
            time.sleep(0.02)
        os._exit(9)

    threading.Thread(target=watch, daemon=True).start()


def _limit_memory_windows(extra_mb: int) -> None:
    import ctypes
    from ctypes import wintypes

    class Basic(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD)]

    class Extended(ctypes.Structure):
        _fields_ = [("Basic", Basic), ("Io", ctypes.c_uint64 * 6), ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t)]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    job = kernel.CreateJobObjectW(None, None)  # stays open for as long as this process lives
    limits = Extended()
    limits.Basic.LimitFlags = 0x100  # JOB_OBJECT_LIMIT_PROCESS_MEMORY
    limits.ProcessMemoryLimit = (extra_mb + 100) * 1_048_576  # Python with the libraries: about 100 MB
    if not (kernel.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits))
            and kernel.AssignProcessToJobObject(job, kernel.GetCurrentProcess())):
        raise OSError("the memory limit could not be set")


def _load() -> tuple[types.ModuleType, types.ModuleType]:
    """document_intake and file_opener as members of an empty package `intake`."""
    package = types.ModuleType("intake")
    package.__path__ = [os.path.dirname(os.path.abspath(__file__))]
    sys.modules["intake"] = package
    for name in ("openpyxl", "openpyxl.styles.colors", "PIL.Image", "PIL.ImageOps", "PIL.JpegImagePlugin", "PIL.PngImagePlugin",
                 "pypdfium2", "python_calamine", "pi_heif", "xml.parsers.expat", "zoneinfo"):
        try:
            importlib.import_module(name)
        except ImportError:
            pass  # said by the reader that needs it
    return importlib.import_module("intake.document_intake"), importlib.import_module("intake.file_opener")


def _ran_out(error: BaseException | None) -> bool:
    while error is not None:
        if isinstance(error, MemoryError):
            return True
        error = error.__cause__ or error.__context__
    return False


def main() -> None:
    # The answers' pipe is kept to ourselves: a library that prints must not break them.
    asked = os.fdopen(os.dup(0), "rb")
    answers = os.fdopen(os.dup(1), "wb")
    nowhere = os.open(os.devnull, os.O_RDWR)
    os.dup2(nowhere, 0)
    os.dup2(nowhere, 1)
    sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != os.path.dirname(os.path.abspath(__file__))]
    intake, opener = _load()
    _limit_memory(int(sys.argv[1]))
    opener.write_part(answers, b"ready")
    answers.flush()
    while True:
        try:
            name = opener.read_part(asked, 10_000).decode("utf-8", "replace")
            data = opener.read_part(asked, intake.MAX_FILE_BYTES)
        except opener._Lost:
            return
        pictures: list[bytes] = []
        try:
            document = intake.open_document(data, name)
            pictures = document.pictures
            answer = json.dumps({**opener.pack(document), "pictures": len(pictures)}, ensure_ascii=False,
                                separators=(",", ":")).encode("utf-8", "replace")
        except BaseException as error:
            pictures = []
            answer = json.dumps({"too_much": True} if _ran_out(error) else {
                "error": str(error) if isinstance(error, intake.IntakeError) else "The file could not be read."}).encode()
        document = None
        opener.write_part(answers, answer)
        for picture in pictures:
            opener.write_part(answers, picture)
        answers.flush()


if __name__ == "__main__":
    main()
