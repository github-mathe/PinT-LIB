import numpy as np
import pytest

from batpint.results import load_results, save_results


def test_saved_datasets_round_trip(tmp_path):
    path = tmp_path / "output" / "results.txt"
    solution = [[0.0, 1.0], [0.5, 0.75], [1.0, 0.5]]
    error = 0.25

    saved_path = save_results(
        path,
        metadata={"problem": "Dahlquist"},
        datasets={"solution": solution, "error": error},
        headers={"solution": "time\tstate", "error": "absolute_error"},
    )

    assert saved_path == path
    contents = path.read_text(encoding="utf-8")
    assert "problem: Dahlquist\n" in contents
    assert "[solution]\ntime\tstate\n" in contents
    assert "[error]\nabsolute_error\n" in contents
    np.testing.assert_array_equal(load_results(path, "solution"), solution)
    np.testing.assert_array_equal(load_results(path, "error"), [[error]])


def test_save_results_rejects_three_dimensional_data(tmp_path):
    with pytest.raises(ValueError, match="at most two-dimensional"):
        save_results(tmp_path / "results.txt", datasets={"invalid": np.zeros((2, 2, 2))})


def test_load_headerless_column(tmp_path):
    path = save_results(tmp_path / "results.txt", datasets={"column": [1.0, 2.0, 3.0]})

    np.testing.assert_array_equal(load_results(path, "column"), [[1.0], [2.0], [3.0]])


@pytest.mark.parametrize("delimiter", [",", " ", " | ", "#"])
def test_load_complex_dataset_with_custom_delimiter(tmp_path, delimiter):
    values = np.array([[1 + 2j, 3 - 4j], [0j, -5 + 6j]])
    path = save_results(tmp_path / "results.txt", datasets={"values": values}, delimiter=delimiter)

    np.testing.assert_array_equal(load_results(path, "values", delimiter=delimiter), values)


def test_load_numeric_header_and_explicit_dtype(tmp_path):
    values = np.array([[2**53 + 1, 2**53 + 2]], dtype=np.int64)
    path = save_results(tmp_path / "results.txt", datasets={"values": values}, headers={"values": "0\t1"}, fmt="%d")

    loaded = load_results(path, "values", has_header=True, dtype=np.int64)
    np.testing.assert_array_equal(loaded, values)
    assert loaded.dtype == np.int64


def test_load_can_report_invalid_first_row(tmp_path):
    path = tmp_path / "results.txt"
    path.write_text("[values]\ninvalid\t1\n2\t3\n", encoding="utf-8")

    with pytest.raises(ValueError, match="invalid"):
        load_results(path, "values", has_header=False)


def test_load_empty_datasets(tmp_path):
    path = save_results(
        tmp_path / "results.txt",
        datasets={"empty": [], "header_only": []},
        headers={"header_only": "time"},
    )

    assert load_results(path, "empty").shape == (0, 0)
    assert load_results(path, "header_only").shape == (0, 0)


def test_load_missing_dataset(tmp_path):
    path = save_results(tmp_path / "results.txt", datasets={"values": 1})

    with pytest.raises(ValueError, match="Dataset 'missing' was not found"):
        load_results(path, "missing")
