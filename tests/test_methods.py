"""Модульні тести методів Гаусса, Якобі, Зейделя та ітераційного запуску.
numpy.linalg.solve використовується ТІЛЬКИ тут як еталон."""
import numpy as np
import pytest

from matrix import (SingularMatrixError, ValidationError, ZeroDiagonalError, generate_system)
from methods import (Status, error_inf, gauss_solve, jacobi_solve, residual_norm, run_methods,
                     seidel_solve)

SIZES = (5, 10, 20)
D_VALUES = (1.0, 0.1)


# ----------------------------- Гаусс ---------------------------------------- #
class TestGauss:
    @pytest.mark.parametrize("n", SIZES)
    @pytest.mark.parametrize("d", D_VALUES)
    def test_matches_exact_solution(self, n, d):
        s = generate_system(n, d)
        r = gauss_solve(s.A, s.b)
        assert error_inf(r.x, s.x_exact) < 1e-12
        assert r.status is Status.OK and r.converged
        assert r.iterations == 0 and r.time_s >= 0

    @pytest.mark.parametrize("n", SIZES)
    def test_matches_numpy_reference(self, n):
        s = generate_system(n, 1.0)
        np.testing.assert_allclose(gauss_solve(s.A, s.b).x, np.linalg.solve(s.A, s.b), atol=1e-12)

    def test_zero_leading_element_needs_pivoting(self):
        s = generate_system(5, 1.0)
        A = s.A.copy()
        A[0, 0] = 0.0                      # a11 = 0 — наївний метод тут дає NaN
        b = A @ s.x_exact
        r = gauss_solve(A, b)
        assert error_inf(r.x, s.x_exact) < 1e-12

    def test_tiny_leading_element(self):
        s = generate_system(5, 1.0)
        A = s.A.copy()
        A[0, 0] = 1e-17
        r = gauss_solve(A, A @ s.x_exact)
        assert error_inf(r.x, s.x_exact) < 1e-10

    def test_row_swap_is_recorded_when_needed(self):
        A = np.array([[0.0, 2.0], [3.0, 1.0]])
        r = gauss_solve(A, np.array([2.0, 4.0]), record_steps=True)
        assert any(st.kind == "swap" for st in r.steps)
        np.testing.assert_allclose(r.x, [1.0, 1.0])

    def test_singular_matrix_raises(self):
        A = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [1.0, 0.0, 1.0]])
        with pytest.raises(SingularMatrixError):
            gauss_solve(A, np.array([1.0, 2.0, 3.0]))

    def test_zero_matrix_raises(self):
        with pytest.raises(SingularMatrixError):
            gauss_solve(np.zeros((3, 3)), np.ones(3))

    def test_singular_from_variant_matrix(self):
        s = generate_system(5, 1.0)
        A = s.A.copy()
        A[4] = A[3]
        with pytest.raises(SingularMatrixError):
            gauss_solve(A, A @ s.x_exact)

    def test_steps_pivot_is_column_maximum(self):
        s = generate_system(5, 1.0)
        r = gauss_solve(s.A, s.b, record_steps=True)
        assert r.steps[0].kind == "start"
        for st in (st for st in r.steps if st.kind == "pivot"):
            col = np.abs(st.matrix[st.k:, st.k])
            assert abs(st.matrix[st.pivot_row, st.pivot_col]) == pytest.approx(col.max())
        assert sum(st.kind == "back" for st in r.steps) == 5
        assert r.steps[-1].x is not None

    def test_steps_empty_by_default(self):
        s = generate_system(5, 1.0)
        assert gauss_solve(s.A, s.b).steps == []

    def test_inputs_not_modified(self):
        s = generate_system(5, 1.0)
        A0, b0 = s.A.copy(), s.b.copy()
        gauss_solve(s.A, s.b, record_steps=True)
        np.testing.assert_array_equal(s.A, A0)
        np.testing.assert_array_equal(s.b, b0)

    def test_validation(self):
        with pytest.raises(ValidationError):
            gauss_solve(np.ones((2, 3)), np.ones(2))
        with pytest.raises(ValidationError):
            gauss_solve(np.eye(3), np.ones(2))
        with pytest.raises(ValidationError):
            gauss_solve(np.array([[1.0, np.nan], [0.0, 1.0]]), np.ones(2))


# ----------------------------- Якобі ---------------------------------------- #
class TestJacobi:
    @pytest.mark.parametrize("n", SIZES)
    @pytest.mark.parametrize("d", D_VALUES)
    def test_converges_to_exact(self, n, d):
        s = generate_system(n, d)
        r = jacobi_solve(s.A, s.b, eps=1e-8, max_iter=20000)
        assert r.converged and r.status is Status.CONVERGED
        assert error_inf(r.x, s.x_exact) < 1e-6
        assert r.residual_norm <= 1e-8 * np.linalg.norm(s.b)
        assert r.iterations > 0

    def test_history_consistent(self):
        s = generate_system(5, 1.0)
        r = jacobi_solve(s.A, s.b, record_steps=True)
        assert len(r.residual_history) == r.iterations + 1
        assert len(r.steps) == r.iterations + 1
        assert r.residual_history[-1] < r.residual_history[0]
        assert r.residual_norm == pytest.approx(residual_norm(s.A, r.x, s.b))

    def test_matches_numpy_reference(self):
        s = generate_system(10, 1.0)
        r = jacobi_solve(s.A, s.b, eps=1e-12)
        np.testing.assert_allclose(r.x, np.linalg.solve(s.A, s.b), atol=1e-9)

    def test_max_iter_limit(self):
        s = generate_system(5, 0.1)
        r = jacobi_solve(s.A, s.b, eps=1e-8, max_iter=3)
        assert not r.converged and r.status is Status.MAX_ITER and r.iterations == 3

    def test_zero_diagonal_raises(self):
        with pytest.raises(ZeroDiagonalError):
            jacobi_solve(np.array([[0.0, 1.0], [1.0, 2.0]]), np.ones(2))

    def test_divergence_detected(self):
        A = np.array([[1.0, 3.0], [3.0, 1.0]])         # ρ(Якобі) = 3 > 1
        r = jacobi_solve(A, np.array([4.0, 4.0]), max_iter=20000)
        assert r.status is Status.DIVERGED and not r.converged and r.iterations < 20000

    def test_exact_initial_guess_needs_no_iterations(self):
        s = generate_system(5, 1.0)
        r = jacobi_solve(s.A, s.b, x0=s.x_exact, eps=1e-8)
        assert r.iterations == 0 and r.converged

    def test_invalid_parameters(self):
        s = generate_system(5, 1.0)
        with pytest.raises(ValidationError):
            jacobi_solve(s.A, s.b, eps=0.0)
        with pytest.raises(ValidationError):
            jacobi_solve(s.A, s.b, max_iter=0)
        with pytest.raises(ValidationError):
            jacobi_solve(s.A, s.b, x0=np.zeros(3))

    def test_weaker_dominance_is_slower(self):
        it = {d: jacobi_solve(*(lambda s: (s.A, s.b))(generate_system(10, d))).iterations
              for d in D_VALUES}
        assert it[0.1] > it[1.0]


# ----------------------------- Зейдель -------------------------------------- #
class TestSeidel:
    @pytest.mark.parametrize("n", SIZES)
    @pytest.mark.parametrize("d", D_VALUES)
    def test_converges_to_exact(self, n, d):
        s = generate_system(n, d)
        r = seidel_solve(s.A, s.b, eps=1e-8, max_iter=20000)
        assert r.converged and r.status is Status.CONVERGED
        assert error_inf(r.x, s.x_exact) < 1e-6
        assert r.residual_norm <= 1e-8 * np.linalg.norm(s.b)

    @pytest.mark.parametrize("n", SIZES)
    @pytest.mark.parametrize("d", D_VALUES)
    def test_not_slower_than_jacobi(self, n, d):
        s = generate_system(n, d)
        assert seidel_solve(s.A, s.b).iterations <= jacobi_solve(s.A, s.b).iterations

    def test_history_consistent(self):
        s = generate_system(5, 1.0)
        r = seidel_solve(s.A, s.b, record_steps=True)
        assert len(r.residual_history) == r.iterations + 1 == len(r.steps)
        assert r.residual_history[-1] < r.residual_history[0]

    def test_uses_updated_components(self):
        # Один прохід Зейделя для 2×2 вручну: x1 = 4/4 = 1; x2 = (5 − 1·1)/3 = 4/3
        A = np.array([[4.0, 1.0], [1.0, 3.0]])
        r = seidel_solve(A, np.array([4.0, 5.0]), max_iter=1, eps=1e-30, record_steps=True)
        np.testing.assert_allclose(r.steps[1].x, [1.0, 4.0 / 3.0])

    def test_max_iter_limit(self):
        s = generate_system(5, 0.1)
        r = seidel_solve(s.A, s.b, eps=1e-14, max_iter=2)
        assert r.status is Status.MAX_ITER and r.iterations == 2

    def test_zero_diagonal_raises(self):
        with pytest.raises(ZeroDiagonalError):
            seidel_solve(np.array([[1.0, 1.0], [1.0, 0.0]]), np.ones(2))

    def test_divergence_detected(self):
        A = np.array([[1.0, 3.0], [3.0, 1.0]])
        r = seidel_solve(A, np.array([4.0, 4.0]))
        assert r.status is Status.DIVERGED


# ----------------------------- run_methods ---------------------------------- #
class TestRunMethods:
    def test_all_methods(self):
        s = generate_system(5, 1.0)
        res, err = run_methods(s.A, s.b)
        assert set(res) == {"gauss", "jacobi", "seidel"} and not err

    def test_errors_are_collected_not_raised(self):
        A = np.array([[0.0, 1.0], [1.0, 2.0]])
        res, err = run_methods(A, np.array([1.0, 3.0]))
        assert "gauss" in res and set(err) == {"jacobi", "seidel"}

    def test_singular_collected(self):
        res, err = run_methods(np.ones((3, 3)), np.ones(3), methods=("gauss",))
        assert "gauss" in err and not res
