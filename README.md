# Shift schedules, made by your AI assistant

Tell your assistant who can work when and what has to be staffed. Or drop in the Excel file, PDF or photo
you already have. You get a checked schedule as Excel and PDF.

The assistant talks with you. The schedule itself comes from a real solver, and a separate program checks every
rule afterwards: availability, hours, rest, days in a row, how many people are needed. If no schedule can keep all
your rules, it tells you why and what your choices are.

## Install

**Claude Code**

    claude plugin marketplace add jmuelleribold-cmd/shift-schedule
    claude plugin install shift-schedule@shift-schedule

**Codex**: write in a chat

    $skill-installer install https://github.com/jmuelleribold-cmd/shift-schedule/tree/main/skills/shift-schedule

or copy the folder `skills/shift-schedule` into `.agents/skills` in your home folder. Then start a new chat in an empty
folder and write `$shift-schedule`. Codex asks once for permission to use the internet, to install the packages.

**Other assistants** that know the [Agent Skills format](https://agentskills.io) may work, untested.

You need Python 3.11 or newer. The first schedule installs about 250 MB of packages into the folder you work in.

## Use

> Make a schedule for January from availability.xlsx. Two people in service every day from 8 to 16.

> Anna can't work on Friday.

> Now February. Ben is on holiday in the first week.

## Where your data goes

- What you give your assistant is processed by its provider, under your account. First names or initials are enough.
- The solver runs on your computer. The skill itself sends nothing anywhere.
- There is also a [ready-made website](https://jakes-scheduler.duckdns.org) where employees enter their availability
  with a link. Only if you choose it, the skill gives you a link that holds your setup answers and nothing else.

## Systems

| System | Fast solver |
|---|---|
| Windows (Intel, AMD) | included |
| Linux (Intel, AMD) | included |
| Linux (ARM) | included |
| macOS (Apple chips) | included |
| macOS (Intel) | included |

Without the fast solver the exact one ([SCIP](https://scipopt.org)) does all the work, in minutes instead of seconds.

## What is in here

| Folder | What it is |
|---|---|
| `skills/shift-schedule` | The skill: the instructions for the assistant (`SKILL.md`) and the Python programs it runs |
| `engine` | The fast solver, written in Rust, with its own tests |
| `tests` | Tests of the skill, from typed facts to finished schedules |

In `skills/shift-schedule/scripts`, `shiftskill` is written for the skill. `app` is a generated copy from the app behind
the website: the exact solver, the checker, the file reader and the export, without the parts the skill does not use. The
app itself is not public.

**Run the tests** (Python 3.11 or newer, and Rust for the second part):

    pip install pytest -r skills/shift-schedule/scripts/requirements.txt
    python -m pytest tests
    cargo test --release --manifest-path engine/Cargo.toml

**Build the fast solver yourself**, if you do not want to run the finished program that comes along:

    cargo build --release --manifest-path engine/Cargo.toml

Then set the environment variable `SCHEDULING_SOLVER_RAPID_PATH` to `engine/target/release/rapid`, with its full path.

MIT licence. Other people's work in it: [THIRD_PARTY.md](THIRD_PARTY.md).

Something off? [Message me](https://www.linkedin.com/in/jakob-muller-ibold-972674402).
