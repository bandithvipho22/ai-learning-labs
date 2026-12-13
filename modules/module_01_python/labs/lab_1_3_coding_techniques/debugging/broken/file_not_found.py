"""Broken script 5: reading a file that is not there.

Symptom: FileNotFoundError: [Errno 2] No such file or directory: 'data/labels.csv'.
Resolve the path and list the folder before opening the file.
"""

from pathlib import Path

labels_path = Path("data/labels.csv")
print("Looking for:", labels_path.resolve())
print(labels_path.read_text(encoding="utf-8"))
