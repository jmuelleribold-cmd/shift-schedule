# If something goes wrong

- **`python` is not found or too old:** try `python3`, or `py -3` on Windows. Python 3.11 or newer is needed
  (python.org). Ask the owner before you install anything.
- **`setup` says that `venv` is missing:** Ubuntu and Debian keep it in the package `python3-venv`. Installing it needs the
  owner's password, so ask them to do it, then run `setup` again.
- **`setup` cannot install packages:** there is no internet, or this assistant blocks it. Ask the owner to allow
  network access for this command (Codex: run it with network access, the owner confirms once). Without the packages there is no schedule. Offer the website instead.
- **"There is no fast solver for this system":** it still works, with the exact solver only. That takes minutes.
  `solve --grid 30` or `--grid 60` (shifts start only at half or full hours) is much faster.
- **`solve` runs into a time limit of your command tool:** run it in the background, or give it 10 minutes.
- **A message starts with NOT DONE:** nothing was changed. Correct what it names and try again.
- **A file cannot be read:** say which file and why. Ask for another format (Excel, CSV, PDF, a photo), or for the
  times as text. Never guess the content.
- **`shift-schedule.json` is damaged:** `shift-schedule.before.json` is the copy from before the last change.
