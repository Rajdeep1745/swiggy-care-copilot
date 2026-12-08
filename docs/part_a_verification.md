# Part A verification and handoff

Gate: PASS — Part A technical verification and authorized Git tracking.

The capstone-verifier and ml-experiment-auditor skills were applied to Part A.
The user authorized focused test code, initially reserved staging/committing to
themselves, and then explicitly requested the Part A commits on 9 December 2026.
That later request authorized these commits; future commits still require an
explicit request. The inspected starting state was clean on `main`, with
`57449dc` (verified Initialization) and `250f069`. No remote is configured.
Parent instructions, plan and skills remain untouched. The user requested a slow,
interactive explanation of Part A before any further implementation.

## Capstone verification

| Criterion ID | Requirement                                                             | Evidence                                                                                                                                                  | Status  | Action needed                                                           |
| ------------ | ----------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- | ------- | ----------------------------------------------------------------------- |
| A1.1         | Exact supplied generator and reproducible raw files                     | Exact string comparison against Appendix A returned True; fixed source SHA-256; isolated Docker and native regeneration passed                            | PASS    | Preserve source and raw bytes                                           |
| A1.2         | Reference counts, versions and named order times                        | data_audit.md reference comparisons, all column counts and five measured scenario orders; all match                                                       | PASS    | None                                                                    |
| A1.3         | Five README headings, pinned dependencies and ordered commands          | README; requirements.txt; Docker/native pip checks; scripts.part_a stage CLI and isolated full reproduction                                               | PASS    | None                                                                    |
| A2.1         | Work on main and meaningful Part A commits                              | Four implementation commits on main, listed below; this handoff is a separate documentation commit                                                        | PASS    | Continue guided Part A learning                                         |
| A3.1         | Importable loaders and nonmutating audit contract                       | src/data.py; tests/test_data.py; 4080 × 21 audit, 80 duplicates, full dtype/missing/describe tables                                                       | PASS    | None                                                                    |
| A4.1         | All four EDA items with actual numbers                                  | docs/eda_findings.md; scripts/part_a.py write_eda; raw basis, sample counts, skewness, IQR fences/outliers, 12 numeric correlations, three grouped tables | PASS    | None                                                                    |
| A5.1         | Deduplicate, explicit date parse, justified imputation, retain outliers | 4000 × 22 clean table; zero missing; unique IDs; median rating 4.1, age 41; 410 flags, all eight extremes retained                                        | PASS    | None                                                                    |
| A5.2         | Persist fixed cleaning statistics and protect raw inputs                | cleaning_metadata.json with medians/fences/versions/source hashes; source frames remain unchanged; runner hashes before/after                             | PASS    | None                                                                    |
| A6.1         | All date/derived/binned/ordinal/one-hot features                        | 4000 × 44 features; hand-calculated tests; signed delays; all bands filled; Basic/Silver/Gold = 0/1/2; 14 fixed one-hot columns                           | PASS    | None                                                                    |
| A6.2         | Reusable inference-compatible feature schema without fitting            | 20 individual-row outputs equal batch features; target-free input matches; explicit CSV date parsing; invalid denominators/categories rejected            | PASS    | None                                                                    |
| A-AC.1       | All currently owned paths and final repository layout                   | Part A paths present; notebooks/models/prompts scaffold retained                                                                                          | PASS    | Parts B–F files remain future scope                                     |
| A-AC.2       | Raw artifacts committed unchanged                                       | Generator and all three raw files tracked by b9c1609; exact Docker regeneration passed; .gitattributes preserves bytes                                    | PASS    | Preserve originals                                                      |
| A-AC.3       | At least 15 commits and Parts A–F named in history                      | Genuine Initialization and Part A history established                                                                                                     | PENDING | Final-submission criterion; complete future phases only when authorized |

## ML audit: PASS — Part A data processing only

| Check                     | Expected                                                         | Observed                                                                                                                                     | Evidence                                                                      | Status |
| ------------------------- | ---------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------- | ------ |
| Provenance                | Seed 2604 and unchanged source; supplied synthetic data only     | Exact Appendix A match, fixed source digest, all reference counts and named scenario times match                                             | Generator, raw files, provenance/reproduction tests                           | PASS   |
| Source integrity          | Audit, clean and features do not mutate canonical data or inputs | Checksums unchanged; regeneration uses pytest temporary directories; input frames compared before/after                                      | tests/test_data.py, tests/test_features.py, tests/test_part_a_reproduction.py | PASS   |
| Cleaning statistics       | Deduplicate before medians and IQR; retain all outliers          | 80 duplicates removed; medians 4.1/41; fences -31/705 INR; 410 flags; 4000 retained                                                          | data_audit.md, cleaning_metadata.json                                         | PASS   |
| Feature arithmetic/schema | Correct formulas, valid denominators, complete stable encodings  | Hand calculations and edge cases pass; no missing/infinite outputs; single/batch and target-free schemas match                               | Feature tests and generated 44-column CSV                                     | PASS   |
| Evaluation integrity      | Explicit full-data simplifications; no scaling before split      | All-row cleaning disclosed; future global segmentation disclosed; no scaler/model fitted; IDs/target retained only for later selection/joins | src/data.py, src/features.py, audit limitations                               | PASS   |
| Runtime parity            | Same library versions and equivalent generated data              | Docker Python 3.11.18/native 3.11.9; both NumPy 2.4.6/pandas 3.1.1; isolated raw and full CLI outputs match                                  | Both full suites passed                                                       | PASS   |

This PASS applies only to the audited data-processing scope. It is not a model
evaluation, grade guarantee, or permission to advance to Part B. Actual delivery
time is a post-delivery feature, not a pre-dispatch signal. Global cleaning and
future all-customer segmentation are assignment simplifications. Synthetic data
does not establish real-world representativeness, privacy performance or fairness.

## Commands and actual outcomes

The generator was run once in the canonical checkout:

```powershell
docker compose run --rm care python src/generate_data.py
```

Output: `orders (4080, 21) tickets (900, 4)`. Later regeneration was isolated in
temporary directories; canonical raw files were never overwritten.

Derived outputs and final Docker checks:

```powershell
docker compose run --rm care python -m scripts.part_a all
docker compose run --rm care python -m pytest -q
docker compose run --rm care python -m pip check
docker compose ps -a
```

The ordered stages all completed: audit → EDA → clean → features. Clean output
was `(4000, 22)` with 0 missing cells; features were `(4000, 44)` with 0 missing
bands. Final Docker suite: **35 passed in 5.47 seconds**, with no warnings.
`pip check` returned `No broken requirements found.` No project containers remain.
Before committing on 9 December 2026, the full Docker suite was rerun:
**35 passed in 4.09 seconds**, with no warnings.

Native checks:

```powershell
.\.venv\Scripts\python.exe -m pytest -q -o cache_dir=.cache/pytest-native
.\.venv\Scripts\python.exe -m pip check
```

Final native suite: **35 passed in 6.63 seconds**, with no warnings. Native pip
check also found no broken requirements. The native suite regenerates raw and
processed files in temporary directories, not over the canonical artifacts.

The earlier Docker run passed 35 tests but reported 60 pandas deprecation
warnings. The code now uses `dt.day_of_week`; the public feature column remains
`order_dayofweek`. A sandboxed attempt to run existing Black hit a DLL relocation
error; retrying outside the sandbox succeeded. No formatter or dependency was
installed. The unchanged supplied generator was excluded from formatting.

Existing Black 24.10.0 formats the six new implementation/test Python files;
existing Prettier formats the new Markdown/JSON and updated README. Git whitespace,
attribute and ignore checks are included in final review. No existing tests were
deleted, skipped or weakened.

During staging, `git diff --cached --check` identified the original generator's
trailing blank line at EOF. The generator again matched Appendix A exactly, so
that supplied whitespace was preserved. All other staged files passed whitespace
checks; the generator was explicitly excluded from that formatting-only check.
No grading or runtime check was skipped.

## Changed paths and review groups

All deliverables are inside `swiggy-care-copilot/`:

- Provenance: `.gitattributes`, `src/generate_data.py`, and the three raw files.
- Reusable processing: `src/data.py`, `src/features.py`.
- Derived artifacts: `orders_clean.csv`, `orders_features.csv`, and
  `cleaning_metadata.json` under `data/processed/`.
- Reproduction/report generation: `scripts/part_a.py`.
- Evidence: `docs/data_audit.md`, `docs/eda_findings.md`, this gate report, README.
- Tests: `tests/test_data.py`, `tests/test_features.py`,
  `tests/test_part_a_reproduction.py`.
- Empty markers in `data/raw/`, `data/processed/` and `tests/` are replaced by
  actual files. Model/prompt/notebook markers remain for their owning phases.

Authorized implementation commits:

| Commit  | Work                                                   |
| ------- | ------------------------------------------------------ |
| b9c1609 | Preserve supplied generator and synthetic raw datasets |
| 8e91563 | Add data audit and reproducible order cleaning         |
| d45514f | Engineer validated unscaled order features             |
| d03c93f | Reproduce EDA and verify isolated data processing      |

README and this report are recorded in the separate handoff commit
`docs(part-a): record phase verification and reproduction workflow`.

No technical blocker remains. Future-phase paths, final 15+ commit history,
model experiments and publication remain pending in their authorized phases.
Guided Part A learning is now the active task: explain the reason for each
sub-part, inspect the relevant code, let the student run small commands and
discuss the output before moving on. Part B is not authorized.

## Learning notebook update — 9 December 2026

The user requested a runnable notebook for the already discussed Part A examples,
one sub-part at a time in future phases, and concise macro-level explanations.
Assume theory is known; line-by-line or theoretical explanations are on request.
These preferences are recorded in the parent AGENTS.md and repository README.
The user separately authorized a narrowly appended plan note and notebook-only
kernel support. No other plan content was changed.

`notebooks/01_part_a_walkthrough.ipynb` contains explanation/demo cells importing
the existing project functions. It ran in the project Python 3.11.9 environment:
**18 code cells completed, 0 error outputs**, and all eight final visible checks
returned True. Execution was verified from both `notebooks/` and the parent
CareRelay workspace to check repository discovery.
The executed notebook is saved with real text/table outputs. Hashes of the raw
files, processed artifacts and supplied generator were unchanged after execution.

`notebooks/requirements.txt` separately pins `ipykernel==6.30.1` and includes the
existing runtime requirements. The kernel and its local registration are inside
`.venv`; existing notebook execution tools were used for verification. No global
installation, Docker/runtime dependency change, or source/test implementation
change was made. The main pytest suite remains in `tests/`.
After kernel installation, the existing native suite passed **35 tests in
4.70 seconds**, and `pip check` found no broken requirements.
