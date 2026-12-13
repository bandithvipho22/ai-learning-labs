# Release checklist

Use this before publishing the repository on GitHub. The checks below were run
on Windows 11 with Python 3.13 and CPU PyTorch; results and unverified items are
listed honestly.

## Quality gate results

| Check | Status | Evidence |
|---|---|---|
| Shared package tests | PASS | 35 pytest tests, CPU, no network |
| Module tests (all 10) | PASS | 421 tests total, CPU |
| Module lint (all 10) | PASS | `ruff check` and `ruff format --check` |
| Module smoke (all 10) | PASS | every run under 3 minutes on CPU |
| Fresh clone + isolated venv | PASS | cloned from commit, installed editable packages, all tests and smokes pass |
| Repository audit | PASS | large files, notebook outputs, TODOs, module structure, relative links |
| Pre-commit hooks | PASS | whitespace, YAML, large files, ruff, nbstripout |
| Documentation links | PASS | every relative Markdown link resolves |
| Notebook execution | PASS | Module 1 (3), Module 4 (1), Module 10 (2) execute top to bottom |
| 8 GB memory contract | NOT MEASURED | no CUDA build/GPU in the verification environment; code paths reviewed |
| Full CIFAR-10 / Oxford-IIIT Pet runs | NOT RUN | dataset download too slow or unavailable in this environment |
| Docker image | PARTIAL | built and exercised earlier in this session; Docker daemon was stopped at final check |
| Module 10 full `make all` | NOT RUN | requires the 800 MB dataset and a longer training run |

The 421 tests are the sum of the ten module suites; the shared package adds 35.
No test downloads data or touches the network.

## Before you push

1. **Set the repository URL.** Replace `your-org` in these files with your
   GitHub organization or user name:
   - `README.md`
   - `docs/CITATION.cff`
   - `docs/setup-windows.md`
   - `docs/setup-linux-macos.md`
   - every `labs/module_*/README.md` that contains a clone command
2. **Create the GitHub repository** and add the remote:

   ```bash
   git remote add origin https://github.com/<owner>/ai-models-with-python-labs.git
   git push -u origin main
   git push origin v1.0.0
   ```

3. **Repository settings**
   - Description: `Ten self-contained PyTorch labs for the AI Models with Python Lessons Handbook; runs on one 8 GB GPU or CPU.`
   - Topics: `deep-learning`, `pytorch`, `computer-vision`, `education`, `image-classification`, `fastapi`, `transfer-learning`, `jupyter`
   - Enable Issues and Discussions.
   - Protect `main`: require the CI workflow and one review.
4. **Pin three issues** so learners find them: "Start here: Module 1", "Report a bug", "Show your project".
5. **Discussion categories**: General, Show and tell, Troubleshooting, Course questions.
6. **Upload the handbook PDF to a GitHub Release**, not to the repository, and
   link the release from the module READMEs.
7. **Check the licence**: code is MIT; datasets keep their own licences. Do not
   commit the handbook or dataset images.
8. **Tag a release** only after CI is green on Python 3.10 and 3.12:

   ```bash
   git tag -a v1.0.0 -m "v1.0.0: ten-module lab repository"
   git push origin v1.0.0
   ```

## Release notes template

```text
v1.0.0 - first complete release

- Ten self-contained modules, 37 lessons mapped to runnable labs
- Shared labkit: device selection, seeding, 8 GB memory helpers, batch back-off,
  synthetic data, run summaries, plotting
- Verified on CPU: 456 tests across the ten modules and shared labkit
- 8 GB contract implemented with mixed precision, OOM back-off and gradient
  accumulation; peak memory written to outputs/<run>/run_summary.json
- Module 10 includes a complete reference project, student template, rubric,
  submission verifier and presentation guide
```

## Known limitations to disclose in the release

- GPU peak memory was not measured in the authoring environment. The code
  enforces the contract but a maintainer with an 8 GB card should run every
  training lab once with `--simulate-8gb` and record the peaks.
- Full dataset runs (CIFAR-10, Oxford-IIIT Pet) were not executed here because
  the download exceeded the available time budget. Run `make run-all` once with
  a stable connection before calling the release "fully verified".
- The reference project's committed reports come from a synthetic smoke run.
  They demonstrate the reporting pipeline, not real-photo accuracy.
- The API has no authentication or TLS. It is a teaching service and must sit
  behind a gateway before any real deployment.
