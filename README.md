# Swiggy Care Copilot — CareRelay

## Overview

CareRelay is an IIT Patna AI/ML capstone implementing refund-risk modelling,
customer segmentation, ticket classification, policy retrieval, a deterministic
tool-using care agent with memory, and a local FastAPI API.

All assignment data is synthetic. This educational project uses no real Swiggy
customer data and implies no affiliation with Swiggy. Execution will be local,
free, and CPU-compatible, using the required deterministic mock LLM.

Current scope: Initialization only. Parts A–F have not started. See
`docs/initialization_report.md` for actual verification evidence and gate status.

## Setup

Use Docker Desktop with the WSL 2 backend and Linux containers on Windows.
The user installed these prerequisites manually. Start Docker Desktop before
using the commands below. Docker is the canonical environment for future
experiments; the native route is also supported for reproduction.

An **image** packages Python and dependencies; a **container** runs a command
using that image. `Dockerfile` is the build recipe, and `compose.yaml` describes
the single `care` service. No ports are published during Initialization.

The Dockerfile instructions have these purposes:

- `FROM` selects official Python 3.11.18 on Debian Bookworm, pinned by digest so
  the underlying image cannot silently change.
- `ENV` disables bytecode writes, flushes Python output immediately, sets the
  embedding cache location, and hides CUDA devices.
- `WORKDIR /app` sets the command working directory.
- `COPY requirements.txt` followed by `RUN` installs exact approved package
  versions and checks dependency consistency. This layer is reusable when only
  application source changes.
- `COPY . .` adds the project, excluding `.dockerignore` entries such as secrets,
  the native environment, Git metadata and downloaded caches.
- `CMD` defaults to printing Python's version; no unfinished API is launched.

Compose **bind-mounts** this repository at `/app`: files written there remain on
Windows after a container exits. The **named volume** `embedding_cache` persists
the shared Hugging Face cache at `/cache/huggingface`. Model downloads belong to
later phases; no transformer weights are committed.

`requirements.txt` selects official CPU PyTorch wheels. Linux uses
`xgboost-cpu`, while native Windows uses `xgboost` at the same version; both expose
the `xgboost` module. No GPU is required. Sentence Transformers and Transformers
are pinned together to a compatible 3.x/4.x combination. No LLM service is used.

## How to reproduce

Run the following commands yourself if reproducing setup. The agent also runs
them during verification. Use PowerShell from the repository root:

```powershell
docker --version
docker compose version
docker info
docker compose config --quiet
docker compose build care
docker compose run --rm care python --version
docker compose run --rm care python -m pip check
```

The first three inspect the installation and running Engine. `config --quiet`
validates Compose without starting a container. `build care` downloads the base
and packages on the first run and creates the image locally. `run --rm` creates
a disposable container, executes the command and removes that container after
exit; repository files and the named cache volume survive. `pip check` checks
installed dependency requirements, while import checks are recorded separately
in the initialization report.

For native Windows reproduction, create an isolated environment and install the
same requirements without activating it or changing PowerShell execution policy:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
$env:HF_HOME = Join-Path (Get-Location) ".cache/huggingface"
```

`HF_HOME` places the native embedding cache in an ignored, writable project
directory for this PowerShell session. It does not download a model. Native
Linux/macOS uses `python3.11 -m venv .venv`, `.venv/bin/python`, and
`export HF_HOME="$PWD/.cache/huggingface"`. Those host platforms have not been
tested.

Rebuild the image after dependency or Dockerfile changes. Bind-mounted Python
source edits ordinarily need only a new command/container, not an image rebuild.
No persistent application service is started yet, so nothing needs stopping.
Do not use volume deletion or Docker pruning commands as routine cleanup.

The implementation order is Initialization → Part A → Part B → Part C → Part D
→ Part E → Part F → final verification. Runnable Docker and native commands will
be added as each authorized task is implemented and executed. Do not generate
canonical raw files before Part A or overwrite them during reproduction checks.

## Repository layout

```text
swiggy-care-copilot/
├── README.md
├── .gitignore
├── .dockerignore
├── data/
│   ├── raw/
│   └── processed/
├── docs/
│   └── initialization_report.md
├── models/
├── notebooks/
├── prompts/
├── src/
│   └── __init__.py
└── tests/
```

The root also contains `requirements.txt`, `Dockerfile`, and `compose.yaml`.

Empty directories are tracked with `.gitkeep`; they contain no fabricated data
or model artifacts. Required modules and reports will be added in their owning
phases. The development instructions, plan, and project skills remain in the
parent workspace outside this submission repository, as instructed by the user.

## Versions used

Observed during inspection on 8 December 2026:

| Tool | Observed version or status |
| --- | --- |
| Windows | Reported OS version 10.0.26300 |
| PowerShell | 7.7.0 Core |
| Python | Native 3.11.9; container base pinned to 3.11.18 |
| pip | Native Python 3.11 starts with 24.0 |
| Git | 2.50.1.windows.1 |
| Docker CLI / Engine | 29.10.1; Linux Engine reachable |
| Docker Desktop | 4.102.0 |
| Docker Compose | 5.8.1 |
| WSL | 3.0.5.0 from user output; running Engine uses a WSL 2 kernel |
| Project packages | Exact direct pins in `requirements.txt`; verification in report |

No dataset or model has been generated and no experiment metrics are available.
The accessible Python 3.11 package index did not offer reference NumPy 2.5.5;
the selected pin is 2.4.6 with reference pandas 3.1.1. Part A must verify actual
generator counts and named scenario orders. Matching raw files across Docker
and native Python has not yet been checked; bitwise model equality is not assumed.

The user reviews and creates all future commits. The agent provides suggested
commit messages and does not stage or commit changes.
