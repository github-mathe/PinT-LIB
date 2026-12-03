from collections.abc import Iterator, Mapping
from itertools import chain, takewhile
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, DTypeLike


def save_results(
    path: str | Path,
    *,
    metadata: Mapping[str, object] | None = None,
    datasets: Mapping[str, ArrayLike],
    headers: Mapping[str, str] | None = None,
    delimiter: str = "\t",
    fmt: str = "%.16e",
) -> Path:
    """Write selected numeric datasets and optional metadata to a text file.

    Datasets may be scalars, one-dimensional arrays, or two-dimensional tables.
    Complex values are preserved using NumPy's text representation.
    """
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    headers = headers or {}

    with output_path.open("w", encoding="utf-8") as output:
        for name, value in (metadata or {}).items():
            output.write(f"{name}: {value}\n")

        for name, values in datasets.items():
            array = np.asarray(values)
            if array.ndim > 2:
                raise ValueError(f"Dataset '{name}' must be at most two-dimensional; got shape {array.shape}.")
            if array.ndim == 0:
                array = array.reshape(1, 1)
            elif array.ndim == 1:
                array = array.reshape(-1, 1)

            output.write(f"\n[{name}]\n")
            header = headers.get(name)
            if header:
                output.write(f"{header}\n")
            np.savetxt(output, array, delimiter=delimiter, fmt=fmt)

    return output_path


def load_results(
    filepath: str | Path,
    dataset_name: str,
    *,
    delimiter: str | None = "\t",
    has_header: bool | None = None,
    dtype: DTypeLike | None = None,
) -> np.ndarray:
    """Stream a named section into a two-dimensional array.

    Use the delimiter supplied to ``save_results`` or ``None`` for whitespace.
    With ``has_header=None``, an unparseable first nonblank, non-comment line
    is treated as a column header. Set ``has_header=True`` to skip the first
    nonblank line explicitly or ``False`` to parse every data line.
    The default dtype is inferred as float or complex from the first data row.
    Empty sections return an array with shape ``(0, 0)``.
    """
    path = Path(filepath)
    section_name = f"[{dataset_name}]"
    separator = None if delimiter == " " else delimiter

    with path.open(encoding="utf-8") as source:
        for line in source:
            if line.rstrip("\n") == section_name:
                break
        else:
            raise ValueError(f"Dataset {dataset_name!r} was not found in {path}.")

        rows: Iterator[str] = takewhile(lambda line: not line.startswith("["), source)
        if delimiter and (len(delimiter) > 1 or delimiter == "#"):
            rows = (line.replace(delimiter, "\t") for line in rows)
            separator = "\t"

        for first_row in rows:
            content = first_row.lstrip()
            if not content:
                continue
            if has_header is True:
                has_header = False
                continue
            if content.startswith("#"):
                continue
            if has_header is None:
                try:
                    np.loadtxt([first_row], delimiter=separator, dtype=complex)
                except ValueError:
                    has_header = False
                    continue

            if dtype is None:
                dtype = complex if "j" in content.partition("#")[0].lower() else float
            return np.loadtxt(chain((first_row,), rows), delimiter=separator, dtype=dtype, ndmin=2)

    return np.empty((0, 0), dtype=dtype)
