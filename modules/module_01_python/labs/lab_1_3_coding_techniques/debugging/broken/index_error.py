"""Broken script 3: asking for a position that does not exist.

Symptom: IndexError: list index out of range.
A three-item list has indexes 0, 1 and 2, never 3.
"""

class_names = ["cat", "dog", "bird"]
print("Last class:", class_names[3])
