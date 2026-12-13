"""Broken script 2: adding text and a number.

Symptom: TypeError: can only concatenate str (not "int") to str.
Python will not silently turn the integer into text.
"""

image_count = 12
message = "images found: " + image_count
print(message)
