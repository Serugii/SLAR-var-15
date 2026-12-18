"""Тести генератора варіанта, перевірки діагональної переваги, файлів, валідації."""
import json

import numpy as np
import pytest

from matrix import (DominanceKind, ValidationError, check_diagonal_dominance, generate_system,
                    load_system, save_system, validate_system, singularity_tolerance)


class TestGenerator:
    @pytest.mark.parametrize("n", (5, 10, 20))
    @pytest.mark.parametrize("d", (1.0, 0.1))
    def test_formulas(self, n, d):
        s = generate_system(n, d)
        assert s.A.shape == (n, n) and s.b.shape == (n,)
        np.testing.assert_allclose(s.A, s.A.T)
        for i in range(1, n + 1):
            for j in range(1, n + 1):
                if i != j:
                    assert s.A[i - 1, j - 1] == pytest.approx(0.8 ** abs(i - j))
            off = sum(abs(s.A[i - 1, j - 1]) for j in range(1, n + 1) if j != i)
            assert s.A[i - 1, i - 1] == pytest.approx(off + d)
        np.testing.assert_allclose(s.x_exact, 1.0 / np.arange(1, n + 1))
        np.testing.assert_allclose(s.b, s.A @ s.x_exact)

    @pytest.mark.parametrize("d", (1.0, 0.1))
    def test_strict_dominance_with_margin_d(self, d):
        rep = check_diagonal_dominance(generate_system(20, d).A)
        assert rep.kind is DominanceKind.STRICT
        assert rep.margin == pytest.approx(d)

    def test_known_values_n2(self):
        s = generate_system(2, 1.0)
        np.testing.assert_allclose(s.A, [[1.8, 0.8], [0.8, 1.8]])

    def test_invalid_parameters(self):
        with pytest.raises(ValidationError):
            generate_system(0, 1.0)
        with pytest.raises(ValidationError):
            generate_system(5, -1.0)


class TestDominance:
    def test_strict(self):
        assert check_diagonal_dominance([[3, 1], [1, 3]]).kind is DominanceKind.STRICT

    def test_weak(self):
        assert check_diagonal_dominance([[1, 1], [1, 3]]).kind is DominanceKind.WEAK

    def test_none(self):
        rep = check_diagonal_dominance([[1, 3], [3, 1]])
        assert rep.kind is DominanceKind.NONE and rep.margin == pytest.approx(-2)

    def test_zero_diagonal(self):
        rep = check_diagonal_dominance([[0, 1], [1, 2]])
        assert rep.kind is DominanceKind.ZERO_DIAGONAL and rep.row_status[0] == "zero"

    def test_d_zero_is_weak_or_none_not_strict(self):
        assert check_diagonal_dominance(generate_system(5, 0.0).A).kind is not DominanceKind.STRICT


class TestValidationAndFiles:
    def test_non_square(self):
        with pytest.raises(ValidationError):
            validate_system(np.ones((2, 3)), np.ones(2))

    def test_b_mismatch(self):
        with pytest.raises(ValidationError):
            validate_system(np.eye(3), np.ones(4))

    def test_nan_inf(self):
        with pytest.raises(ValidationError):
            validate_system([[1.0, np.nan], [0.0, 1.0]], [1.0, 1.0])
        with pytest.raises(ValidationError):
            validate_system(np.eye(2), [np.inf, 1.0])

    def test_non_numeric(self):
        with pytest.raises(ValidationError):
            validate_system([["a", "b"], ["c", "d"]], [1, 2])

    @pytest.mark.parametrize("ext", (".csv", ".txt", ".json"))
    def test_roundtrip(self, tmp_path, ext):
        s = generate_system(5, 1.0)
        p = tmp_path / f"sys{ext}"
        save_system(s, p)
        t = load_system(p)
        np.testing.assert_array_equal(t.A, s.A)
        np.testing.assert_array_equal(t.b, s.b)
        np.testing.assert_array_equal(t.x_exact, s.x_exact)
        assert t.source == "file" and t.n == 5

    def test_load_without_x_exact(self, tmp_path):
        p = tmp_path / "s.csv"
        p.write_text("2\n2 1\n1 3\n3 4\n")
        s = load_system(p)
        assert s.x_exact is None and s.n == 2

    def test_load_space_separated_with_comments(self, tmp_path):
        p = tmp_path / "s.txt"
        p.write_text("# коментар\n2\n2 1\n1 3\n3 4\n", encoding="utf-8")
        assert load_system(p).n == 2

    def test_load_errors(self, tmp_path):
        with pytest.raises(ValidationError):
            load_system(tmp_path / "missing.csv")
        bad = tmp_path / "bad.csv"
        bad.write_text("3\n1 2 3\n4 5 6\n1 2 3\n", encoding="utf-8")      # бракує рядка b
        with pytest.raises(ValidationError):
            load_system(bad)
        txt = tmp_path / "txt.csv"
        txt.write_text("2\n1 x\n3 4\n1 2\n", encoding="utf-8")
        with pytest.raises(ValidationError):
            load_system(txt)
        big = tmp_path / "big.json"
        n = 201
        big.write_text(json.dumps({"n": n, "A": np.eye(n).tolist(), "b": [1.0] * n}), encoding="utf-8")
        with pytest.raises(ValidationError):
            load_system(big)
        badjson = tmp_path / "b.json"
        badjson.write_text("{не json", encoding="utf-8")
        with pytest.raises(ValidationError):
            load_system(badjson)

    def test_singularity_tolerance_scales_with_norm(self):
        assert singularity_tolerance(np.eye(3) * 1e6) == pytest.approx(1e-6)
