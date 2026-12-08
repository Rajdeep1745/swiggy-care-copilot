# Swiggy Care Copilot — CareRelay

## Overview

CareRelay is an IIT Patna AI/ML capstone implementing refund-risk modelling,
customer segmentation, ticket classification, policy retrieval, a deterministic
tool-using care agent with memory, and a local FastAPI API.

All assignment data is synthetic. This educational project uses no real Swiggy
customer data and implies no affiliation with Swiggy. Execution will be local,
free, and CPU-compatible, using the required deterministic mock LLM.

Current status: Initialization is incomplete pending environment setup and
verification. Parts A–F have not started.

## Setup

The selected setup path is Python 3.11 and Docker Desktop with Linux containers
using WSL 2 on Windows. System installation is a guided manual step. No packages
or system software have been installed by this project.

Docker, Compose, and WSL are currently unavailable. Dependency pins, Dockerfile,
and Compose configuration will be added after the runtime can be verified.
Native Python reproduction will also be documented and verified; the existing
Python 3.10 installation has not been selected as a fallback.

## How to reproduce

No data-generation, training, or serving command is available yet. Initialization
can currently be inspected with these commands from the repository root:

```powershell
git branch --show-current
git status --short
git log --oneline
```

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
| Python | 3.10.11 available; Python 3.11 setup pending |
| pip | 26.2.1 for the existing Python 3.10 installation |
| Git | 2.50.1.windows.1 |
| Docker CLI / Engine / Compose | Unavailable; no successful runtime check |
| WSL | Executable present; subsystem reports not installed |
| Project third-party packages | Not installed or verified |

These are inspection results, not a verified experiment environment. No dataset,
model, metric, dependency compatibility result, or Docker build is claimed yet.
