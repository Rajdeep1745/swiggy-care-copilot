# Initialization inspection — 8 December 2026

Gate: BLOCKED — Initialization.

## Scope and decisions

Read the complete parent `AGENTS.md`, `plan.md` including Appendix A, both
project-specific audit skills, and the global test-code policy. The user has
authorized Initialization only. The parent instruction files remain untouched
and outside Git. The generator and canonical raw data belong to Part A.

The user selected guided Docker Desktop, WSL 2, and Python 3.11 setup and declined
test code for Initialization. No native fallback is authorized. No system
software, packages, settings, remotes, or remote publication have been changed.

## Initial environment evidence

The application directory was empty, including hidden files. Git inspection
reported that it was not a repository; there were no existing commits, branches,
working-tree changes, remotes, reports, tests, or configuration to preserve.

| Check | Actual observation |
| --- | --- |
| `$PSVersionTable` | PowerShell 7.7.0 Core, Win32NT |
| OS description | Microsoft Windows 10.0.26300 |
| `python --version` | Python 3.10.11 |
| `python -m pip --version` | pip 26.2.1 for Python 3.10 |
| `py -0p` | No installed Pythons found by the launcher, despite `python` working |
| `git --version` | 2.50.1.windows.1 |
| `docker --version` | Command not recognized |
| `docker compose version` | Command not recognized |
| `docker info` | Command not recognized; Engine unverified |
| Standard Docker Desktop executable path | Absent |
| Docker process lookup | No matching process observed |
| `wsl --status` / `wsl --list --verbose` | Windows Subsystem for Linux is not installed |

The Docker executable was not discoverable on PATH. The standard installation
path and process checks do not rule out every possible custom installation.
Read-only `Get-CimInstance` queries for Windows edition, RAM and CPU
virtualization returned access errors; those hardware prerequisites remain
unverified and require a manual check.

## Foundation work

Ran `git init -b main` inside `swiggy-care-copilot/` only. Added the package and
directory scaffold, README, Git ignore rules, Docker build-context ignore rules,
and this report. No later-phase implementations or empty model files were added.
Required CSV, Markdown, `.pkl`, and `.pt` artifacts are not broadly ignored.

## Pending verification

| Criterion | Status | Remaining action |
| --- | --- | --- |
| Git on main, no remote configured | PASS | Inspect final commit and status |
| Plan available outside repository | PASS | Keep parent files unchanged |
| Initial skeleton and ignore rules | PASS | Populate phase-owned files later |
| Python 3.11 and compatible exact dependency pins | UNVERIFIED | Set up runtime, select and install approved pins, run import and pip checks |
| Single care service, bind mount, persistent embedding cache | PENDING | Add configuration after runtime selection |
| Docker image build and disposable Python invocation | UNVERIFIED | Install/start Docker, build, run Python and pip checks |
| Native reproduction route | UNVERIFIED | Verify compatible native environment with matching pins |

No automated tests exist or were executed. Manual verification is used for this
foundation; test code was explicitly declined. No experiments were run, so the
ML experiment audit is not applicable yet. The capstone-verifier audit cannot
pass Initialization until environment and reproduction checks are complete.

Manual foundation checks confirmed every scaffold path exists and all five
README headings are present. `git check-ignore` matched `.venv/pyvenv.cfg`,
`.env`, and `.cache/example`, and matched none of the required raw/processed CSV
or model artifact examples. `git diff --cached --check` passed. Staging required
sandbox escalation because `.git` is protected; the approved retry succeeded.

Next authorized action: guide prerequisite setup, then resume Initialization.
Do not start Part A until the gate passes and the user explicitly authorizes it.
