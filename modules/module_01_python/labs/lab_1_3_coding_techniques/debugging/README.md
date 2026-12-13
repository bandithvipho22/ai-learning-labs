# Five bugs, five fixes

Run a broken script, read the traceback from the **bottom up**, then compare with
the solution. Every broken script is expected to fail; every solution is expected
to run cleanly.

```bash
python debugging/broken/name_error.py
python debugging/solutions/name_error.py
```

From the module folder, prefix the paths with
`labs/lab_1_3_coding_techniques/`.

## Symptoms table

| Error | Symptom in the terminal | Usually means | First thing to try | Broken file |
|---|---|---|---|---|
| `NameError` | `name 'total_images' is not defined` | Typo, or the variable was never assigned | Check the spelling; print `dir()`; did you run the earlier cell? | `broken/name_error.py` |
| `TypeError` | `can only concatenate str (not "int") to str` | You mixed two kinds of value | `print(type(x))` for each side; use an f-string | `broken/type_error.py` |
| `IndexError` | `list index out of range` | The position does not exist | `print(len(items))`; remember indexes start at 0 | `broken/index_error.py` |
| `ValueError` | `operands could not be broadcast together with shapes (3,) (4,)` | Arrays do not line up | Print `.shape` of both sides before the operation | `broken/shape_error.py` |
| `FileNotFoundError` | `[Errno 2] No such file or directory` | Wrong path or wrong working folder | Print `Path(...).resolve()` and list the parent folder | `broken/file_not_found.py` |

## What the fixed versions add

| Solution | Fix |
|---|---|
| `name_error.py` | Returns a named `total_images(counts)` result and uses the same name. |
| `type_error.py` | Uses an f-string instead of concatenating a string and an int. |
| `index_error.py` | Checks `0 <= index < len(items)` and raises a clear message. |
| `shape_error.py` | Compares `.shape` and raises a `ValueError` that prints both shapes. |
| `file_not_found.py` | Checks `.exists()` and reports the resolved path with a fallback. |

## The checklist

1. Read the **last line** of the traceback: error type and message.
2. Find the **last line of your own file**: that is where to look.
3. Print types and shapes: `print(type(x), getattr(x, "shape", None))`.
4. Shrink the input: run the failing line on one tiny example.
5. Change one thing at a time. Re-run. Never change three things and hope.
6. Search the exact message only after steps 1–4.

The test file `tests/test_debugging.py` runs the broken scripts in child
processes and checks each documented error, then imports every solution and
checks its real behaviour.
