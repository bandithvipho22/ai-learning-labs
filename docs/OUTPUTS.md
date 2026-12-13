# Lab outputs: where they go and how to view them

Every lab writes its results to a predictable place inside its own module. No
script writes to the repository root, and no output is committed to git.

## Folder convention

```text
labs/module_XX_name/
├── outputs/
│   ├── smoke/                # fast demo output, safe to delete
│   ├── lab_4_3/              # one folder per lab
│   │   ├── dataset/          # generated ImageFolder data
│   │   ├── cleaning_log.csv
│   │   └── figures/*.png
│   └── run_2026.../          # timestamped full runs
└── reports/                  # only where the module promises a report
    ├── evaluation_report.md
    └── figures/*.png
```

Rules followed by every module:

- **Relative paths only.** Outputs resolve from the module folder, so the repo
  works on Windows, macOS and Linux.
- **One folder per lab.** `outputs/<lab_slug>/` keeps runs separate.
- **Capstone projects follow the same rule.** `reference_project/outputs/` and
  `reference_project/reports/` are separate from the module-level folder.
- **Figures are PNG at 150 dpi.** They are readable in a browser, a slide or a
  report, and never embedded huge notebook blobs.
- **Data is machine-readable.** Tables are CSV; summaries and metrics are JSON;
  human reports are Markdown (and HTML in Module 7 and Module 10).
- **Smoke output is disposable.** `make smoke` writes to `outputs/smoke/`; delete
  it any time.
- **Training runs write `run_summary.json`.** Device, GPU name, peak memory,
  batch size, image size, epochs, seconds, metrics and git commit live in one
  file.

## View all outputs in one page

```bash
python labs/scripts/preview_outputs.py --open
```

This scans every module's `outputs/` and `reports/` folder and writes
`labs/outputs.html`: thumbnails for images, links for CSV/JSON/Markdown. The page
is local, dependency-free and ignored by git. Refresh it after a run.

## Clean between experiments

```bash
python labs/scripts/clean_outputs.py --dry-run   # see what would go
python labs/scripts/clean_outputs.py            # delete outputs, keep .gitkeep
```

The script never deletes `data/` (downloads are expensive) and never deletes
tracked report files in `reports/`.

## What to keep for a report

When you document a run, keep:

1. `run_summary.json` — proof of the hardware and settings.
2. The figure files used in the report.
3. `metrics.json` or the final metrics table.
4. The Git commit hash printed by `run_summary.json`.

Everything else is reproducible from the command and the config file.
