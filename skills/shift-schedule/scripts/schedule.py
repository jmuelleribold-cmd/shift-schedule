"""One command for everything the skill does. Run it with any Python from 3.11 on:

    python schedule.py setup                     once: prepares its own Python environment
    python schedule.py read FILE                 look at a file (asks where things stand in it)
    python schedule.py take FILE --people --jobs  put what was read into the project
    python schedule.py set FACTS.json            enter typed facts ("-" reads them from the input)
    python schedule.py show                      everything known, and what is missing
    python schedule.py solve                     make the schedule, or change the current one
    python schedule.py choose ID                 take one of the offered schedules
    python schedule.py export                    Excel and PDF (also csv, ics)
    python schedule.py interview                 the setup questions for the website, one at a time

The project is ./shift-schedule.json, working files are in ./.shift-schedule/.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
WORK = Path.cwd() / ".shift-schedule"
ENVIRONMENT = WORK / "python"
PYTHON = ENVIRONMENT / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
READY = ENVIRONMENT / "ready.txt"
NEEDS_NO_SETUP = {"setup", "interview"}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    options = arguments()
    sys.path[:0] = [str(SCRIPTS), str(SCRIPTS / "app")]
    if options.command != "interview":
        _stay_in_this_folder()
    if options.command == "setup":
        return setup()
    if options.command not in NEEDS_NO_SETUP and not _is_ready():
        print("Run `setup` first (it installs about 250 MB into ./.shift-schedule/python and needs the internet once).")
        return 2
    if options.command not in NEEDS_NO_SETUP and Path(sys.prefix).resolve() != ENVIRONMENT.resolve():
        return subprocess.call([str(PYTHON), "-X", "utf8", str(Path(__file__).resolve()), *sys.argv[1:]])
    from shiftskill.words import InputError
    try:
        if options.command == "interview":
            return interview(options)
        if engine := engine_path():
            os.environ["SCHEDULING_SOLVER_RAPID_PATH"] = str(engine)
        from shiftskill import commands
        return commands.run(options, WORK)
    except InputError as error:
        print(f"NOT DONE: {error}")
        return 1


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project", type=Path, default=Path("shift-schedule.json"), help="another project file")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("setup")
    commands.add_parser("show")
    for name in ("read", "take"):
        command = commands.add_parser(name)
        command.add_argument("file", type=Path)
        command.add_argument("--as-availability", action="store_true", help="only when the owner said these are times people CAN work")
        if name == "take":
            command.add_argument("--people", action="store_true")
            command.add_argument("--jobs", action="store_true", help="jobs and head counts of an old schedule")
    facts = commands.add_parser("set")
    facts.add_argument("facts", help="a JSON file, or - for the standard input")
    solve = commands.add_parser("solve")
    solve.add_argument("--new", action="store_true", help="make it again from scratch instead of changing the current one")
    solve.add_argument("--grid", type=int, choices=(15, 30, 60), default=15, help="minutes between possible shift starts")
    choose = commands.add_parser("choose")
    choose.add_argument("id")
    export = commands.add_parser("export")
    export.add_argument("formats", nargs="*", default=["xlsx", "pdf"], help="xlsx pdf csv ics")
    ask = commands.add_parser("interview")
    ask.add_argument("--answers", default="{}", help='JSON like {"type": "cafe"}, or @FILE')
    ask.add_argument("--language", default="en")
    ask.add_argument("--defaults", action="store_true", help="answer the rest with the defaults")
    ask.add_argument("--code", default="", help="go on from a setup code or link")
    return parser.parse_args()


def _stay_in_this_folder() -> None:
    """Some assistants let a command write only into the folder it works in: temporary files go there too."""
    temporary = (WORK / "temp").resolve()
    temporary.mkdir(parents=True, exist_ok=True)
    (WORK / ".gitignore").write_text("*\n", encoding="utf-8")
    for name in ("TMPDIR", "TEMP", "TMP"):
        os.environ[name] = str(temporary)
    os.environ["PIP_NO_CACHE_DIR"] = "1"


def _requirements() -> Path:
    return SCRIPTS / "requirements.txt"


def _is_ready() -> bool:
    return READY.is_file() and READY.read_text(encoding="utf-8") == _requirements().read_text(encoding="utf-8")


def setup() -> int:
    if sys.version_info < (3, 11):
        print("This needs Python 3.11 or newer (python.org).")
        return 1
    if not _is_ready():
        import venv
        try:
            venv.create(ENVIRONMENT, with_pip=True)
        except (subprocess.CalledProcessError, ImportError):  # Debian and Ubuntu ship it separately
            print("This Python has no `venv`. On Ubuntu and Debian the package python3-venv is missing: ask the owner to install it "
                  "(sudo apt install python3-venv), then run `setup` again. Nothing was installed yet.")
            return 1
        done = subprocess.run([str(PYTHON), "-m", "pip", "install", "--quiet", "--disable-pip-version-check",
                               "--only-binary", ":all:", "-r", str(_requirements())])
        if done.returncode:
            print("The packages could not be installed. If this assistant blocks the internet for commands, ask the owner to allow it "
                  "for this one command and run `setup` again. Without the packages there is no schedule; never write one by hand.")
            return 1
        READY.write_text(_requirements().read_text(encoding="utf-8"), encoding="utf-8")
    engine = engine_path()
    print("READY. " + ("The fast solver runs here: a schedule takes seconds." if engine else
                       "There is no fast solver for this system, so the exact one does all the work: minutes instead of seconds."))
    return 0


def engine_path() -> Path | None:
    """The prebuilt fast solver for this system, if it really starts here. Your own build of `engine/`
    wins when SCHEDULING_SOLVER_RAPID_PATH names it."""
    if own := os.environ.get("SCHEDULING_SOLVER_RAPID_PATH"):
        return Path(own)
    system = {"win32": "windows", "darwin": "macos", "linux": "linux"}.get(sys.platform)
    machine = {"amd64": "x64", "x86_64": "x64", "arm64": "arm64", "aarch64": "arm64"}.get(platform.machine().lower())
    program = SCRIPTS / "engine" / f"{system}-{machine}" / ("rapid.exe" if os.name == "nt" else "rapid")
    if not program.is_file():
        return None
    if os.name != "nt" and not os.access(program, os.X_OK):
        # An archive or a copy can lose the permission to run.
        copy = WORK / "rapid"
        WORK.mkdir(exist_ok=True)
        if not copy.is_file() or copy.stat().st_size != program.stat().st_size:
            copy.write_bytes(program.read_bytes())
            copy.chmod(0o755)
        program = copy
    try:
        answer = subprocess.run([str(program)], capture_output=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    return program if b"refused" in answer.stdout else None


def interview(options: argparse.Namespace) -> int:
    from shiftskill import handover
    from shiftskill.words import InputError
    try:
        given = options.answers
        answers = json.loads(Path(given[1:]).read_text(encoding="utf-8-sig") if given.startswith("@") else given)
    except (ValueError, OSError) as error:
        raise InputError(f"--answers is no JSON: {error}") from None
    answers = {**handover.read_code(options.code), **answers}
    print(handover.interview_text(handover.with_defaults(answers, options.language) if options.defaults else answers, options.language))
    return 0


if __name__ == "__main__":
    sys.exit(main())
