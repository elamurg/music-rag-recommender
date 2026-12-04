---
description: Pick up the next open task from docs/research/TASKS.md and work it through
argument-hint: "[optional task ID, e.g. P1-M2]"
---

Work one task from `docs/research/TASKS.md`, following the rules in `CLAUDE.md`.

1. **Choose the task.** If a task ID was given ($ARGUMENTS), use it. Otherwise take the first unchecked task in the current phase that is not marked `(human)`.
2. **Plan before touching anything.** Restate the task and its "done when" line, list the files you will change, and check Open decisions in `CLAUDE.md`. If the task depends on an open decision, or would run a `(paid)` command, stop and ask me.
3. **Branch.** Use the branch named in the task's section, or create one with the right prefix.
4. **Tests first for evaluation code.** If the task touches `src/evaluation/`, write or update the tests first, run them, and show me they fail for the right reason.
5. **Implement**, then run `pytest -q` (once tests exist) and whatever check the "done when" line names.
6. **Explain and stop.** Tick the task's box in `TASKS.md`, then show: the verification output, a file-by-file summary of what changed, and why it works, in plain language. Then stop and wait. Leave every change uncommitted.
7. **Commit only after I approve.** When I reply "approved", commit on the branch with a conventional message. If I ask for changes, make them and go back to step 6. Never push, and never open a pull request: I do both myself.
