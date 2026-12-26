#include "test_lin_alg.h"
#include "lin_alg_data.h"

TEST_CASE("Matrix-vector: multiplication", "[mat-vec][operation]") {
  lin_alg_sols_data_ptr data{generate_problem_lin_alg_sols_data()};

  // Import data
  OSQPMatrix_ptr  A{OSQPMatrix_new_from_csc(data->test_mat_vec_A, 0)};     //asymmetric
  OSQPMatrix_ptr  Pu{OSQPMatrix_new_from_csc(data->test_mat_vec_Pu, 1)};   //symmetric
  OSQPVectorf_ptr x{OSQPVectorf_new(data->test_mat_vec_x, data->test_mat_vec_n)};
  OSQPVectorf_ptr y{OSQPVectorf_new(data->test_mat_vec_y, data->test_mat_vec_m)};

  OSQPVectorf_ptr ref{nullptr};
  OSQPVectorf_ptr result{nullptr};

  // Matrix-vector multiplication:  y = Ax
  ref.reset(OSQPVectorf_new(data->test_mat_vec_Ax, data->test_mat_vec_m));
  result.reset(OSQPVectorf_malloc(data->test_mat_vec_m));

  OSQPMatrix_Axpy(A.get(), x.get(), result.get(), 1.0, 0.0);
  mu_assert(
    "Linear algebra tests: error in matrix-vector operation, matrix-vector multiplication",
    OSQPVectorf_norm_inf_diff(result.get(), ref.get()) < TESTS_TOL);

  // Cumulative matrix-vector multiplication:  y += Ax
  ref.reset(OSQPVectorf_new(data->test_mat_vec_Ax_cum, data->test_mat_vec_m));
  result.reset(OSQPVectorf_new(data->test_mat_vec_y, data->test_mat_vec_m));

  OSQPMatrix_Axpy(A.get(), x.get(), result.get(), 1.0, 1.0);
  mu_assert(
    "Linear algebra tests: error in matrix-vector operation, cumulative matrix-vector multiplication",
    OSQPVectorf_norm_inf_diff(result.get(), ref.get()) < TESTS_TOL);

  // Matrix-transpose-vector multiplication:  x = A'*y
  ref.reset(OSQPVectorf_new(data->test_mat_vec_ATy,data->test_mat_vec_n));
  result.reset(OSQPVectorf_malloc(data->test_mat_vec_n));

  OSQPMatrix_Atxpy(A.get(), y.get(), result.get(), 1.0, 0.0);
  mu_assert(
    "Linear algebra tests: error in matrix-vector operation, matrix-transpose-vector multiplication",
    OSQPVectorf_norm_inf_diff(result.get(), ref.get()) < TESTS_TOL);

  // Cumulative matrix-transpose-vector multiplication:  x += A'*y
  ref.reset(OSQPVectorf_new(data->test_mat_vec_ATy_cum, data->test_mat_vec_n));
  result.reset(OSQPVectorf_new(data->test_mat_vec_x, data->test_mat_vec_n));

  OSQPMatrix_Atxpy(A.get(), y.get(), result.get(), 1.0, 1.0);
  mu_assert(
    "Linear algebra tests: error in matrix-vector operation, cumulative matrix-transpose-vector multiplication",
    OSQPVectorf_norm_inf_diff(result.get(), ref.get()) < TESTS_TOL);

  // Symmetric-matrix-vector multiplication (only upper part is stored)
  ref.reset(OSQPVectorf_new(data->test_mat_vec_Px,data->test_mat_vec_n));
  result.reset(OSQPVectorf_malloc(data->test_mat_vec_n));

  OSQPMatrix_Axpy(Pu.get(), x.get(), result.get(), 1.0, 0.0);
  mu_assert(
    "Linear algebra tests: error in matrix-vector operation, symmetric matrix-vector multiplication",
  OSQPVectorf_norm_inf_diff(result.get(), ref.get()) < TESTS_TOL);

  // Cumulative symmetric-matrix-vector multiplication x += Px
  ref.reset(OSQPVectorf_new(data->test_mat_vec_Px_cum, data->test_mat_vec_n));
  result.reset(OSQPVectorf_new(data->test_mat_vec_x, data->test_mat_vec_n));
  OSQPMatrix_Axpy(Pu.get(), x.get(), result.get(), 1.0,1.0);

  mu_assert(
    "Linear algebra tests: error in matrix-vector operation, cumulative symmetric matrix-vector multiplication",
  OSQPVectorf_norm_inf_diff(result.get(), ref.get()) < TESTS_TOL);
}

TEST_CASE("Matrix-vector: Empty matrix multiplication", "[mat-vec][operation]") {
  lin_alg_sols_data_ptr data{generate_problem_lin_alg_sols_data()};

  // Import data
  OSQPMatrix_ptr  Aempty{OSQPMatrix_new_from_csc(data->test_mat_no_entries, 0)};     //asymmetric
  OSQPMatrix_ptr  Anorows{OSQPMatrix_new_from_csc(data->test_mat_no_rows, 0)};   //asymmetric
  OSQPMatrix_ptr  Anocols{OSQPMatrix_new_from_csc(data->test_mat_no_cols, 0)};   //asymmetric

  OSQPVectorf_ptr z{OSQPVectorf_new(data->test_vec_zeros, 2)};
  OSQPVectorf_ptr ee{OSQPVectorf_new(data->test_vec_empty, 0)};
  OSQPVectorf_ptr e2{OSQPVectorf_new(data->test_vec_mat_empty, 2)};

  // Ensure all the matrices/vectors could be created properly
  mu_assert(
    "Linear algebra tests: error with empty matrix, empty matrix creation",
    Aempty.get() != OSQP_NULL);

  mu_assert(
    "Linear algebra tests: error with empty matrix, matrix with no rows creation",
    Anorows.get() != OSQP_NULL);

  mu_assert(
    "Linear algebra tests: error with empty matrix, matrix with no columns creation",
    Anocols.get() != OSQP_NULL);

  mu_assert(
    "Linear algebra tests: error with empty matrix, empty vector creation",
    ee.get() != OSQP_NULL);

  OSQPVectorf_ptr result{nullptr};

  // Matrix-vector multiplication of empty matrix with vector:  y = Ax
  result.reset(OSQPVectorf_new(data->test_vec_zeros, 2));

  OSQPMatrix_Axpy(Aempty.get(), e2.get(), result.get(), 1.0, 0.0);
  mu_assert(
    "Linear algebra tests: error with empty matrix, matrix-vector multiplication",
    OSQPVectorf_norm_inf_diff(result.get(), z.get()) < TESTS_TOL);

  // Matrix-transpose-vector multiplication of empty matrix with vector:  x = A'*y
  result.reset(OSQPVectorf_new(data->test_vec_zeros, 2));

  OSQPMatrix_Atxpy(Aempty.get(), e2.get(), result.get(), 1.0, 0.0);
  mu_assert(
    "Linear algebra tests: error with empty matrix, matrix-transpose-vector multiplication",
    OSQPVectorf_norm_inf_diff(result.get(), z.get()) < TESTS_TOL);

  // Matrix-vector multiplication of matrix with no rows (2 columns) with vector:  y = Ax
  result.reset(OSQPVectorf_malloc(0));

  OSQPMatrix_Axpy(Anorows.get(), e2.get(), result.get(), 1.0, 0.0);
  mu_assert(
    "Linear algebra tests: error with no row matrix, matrix-vector multiplication",
    OSQPVectorf_norm_inf_diff(result.get(), ee.get()) < TESTS_TOL);

  // Matrix-transpose-vector multiplication of matrix with no rows (2 columns) with vector:  x = A'*y
  result.reset(OSQPVectorf_new(data->test_vec_zeros, 2));

  OSQPMatrix_Atxpy(Anorows.get(), ee.get(), result.get(), 1.0, 0.0);
  mu_assert(
    "Linear algebra tests: error with no row matrix, matrix-transpose-vector multiplication",
    OSQPVectorf_norm_inf_diff(result.get(), z.get()) < TESTS_TOL);

  // Matrix-vector multiplication of matrix with no columns (2 rows) with vector:  y = Ax
  result.reset(OSQPVectorf_new(data->test_vec_zeros, 2));

  OSQPMatrix_Axpy(Anocols.get(), ee.get(), result.get(), 1.0, 0.0);
  mu_assert(
    "Linear algebra tests: error with no column matrix, matrix-vector multiplication",
    OSQPVectorf_norm_inf_diff(result.get(), z.get()) < TESTS_TOL);

  // Matrix-transpose-vector multiplication of matrix with no columns (2 rows) with vector:  x = A'*y
  result.reset(OSQPVectorf_malloc(0));

  OSQPMatrix_Atxpy(Anocols.get(), e2.get(), result.get(), 1.0, 0.0);
  mu_assert(
    "Linear algebra tests: error with no column matrix, matrix-transpose-vector multiplication",
    OSQPVectorf_norm_inf_diff(result.get(), ee.get()) < TESTS_TOL);
}

TEST_CASE("Matrix-vector: Atxpy alpha/beta and column-length sweep", "[mat-vec][operation]") {
  // 18 columns with lengths 0..17 (covers empty columns, <4 scalar path, 4-way loop, and remainders 0..3)
  const OSQPInt m = 25;
  const OSQPInt n = 18;
  const OSQPInt nnz = (n * (n - 1)) / 2;

  OSQPInt   Ap[19];
  OSQPInt   Ai[153];
  OSQPFloat Ax[153];
  OSQPFloat x_vals[25];
  OSQPFloat y_init[18];
  OSQPFloat y_ref[18];

  OSQPInt pos = 0;
  for (OSQPInt j = 0; j < n; j++) {
    Ap[j] = pos;
    for (OSQPInt t = 0; t < j; t++) {
      Ai[pos] = (pos * 7 + 3) % m;
      Ax[pos] = (OSQPFloat)(((pos * 13) % 29) - 14) * (OSQPFloat)0.375;
      pos++;
    }
  }
  Ap[n] = pos;

  for (OSQPInt i = 0; i < m; i++) {
    x_vals[i] = (OSQPFloat)((i % 9) - 4) * (OSQPFloat)0.5 + (OSQPFloat)0.25;
  }
  for (OSQPInt j = 0; j < n; j++) {
    y_init[j] = (OSQPFloat)((j % 7) - 3) * (OSQPFloat)0.75;
  }

  OSQPCscMatrix A_csc;
  A_csc.m = m;
  A_csc.n = n;
  A_csc.p = Ap;
  A_csc.i = Ai;
  A_csc.x = Ax;
  A_csc.nzmax = nnz;
  A_csc.nz = -1;
  A_csc.owned = 0;

  OSQPMatrix_ptr  A{OSQPMatrix_new_from_csc(&A_csc, 0)};
  OSQPVectorf_ptr x{OSQPVectorf_new(x_vals, m)};

  const OSQPFloat alphas[] = { (OSQPFloat)0.0, (OSQPFloat)1.0, (OSQPFloat)-1.0, (OSQPFloat)2.5 };
  const OSQPFloat betas[]  = { (OSQPFloat)0.0, (OSQPFloat)1.0, (OSQPFloat)-1.0, (OSQPFloat)0.5 };

  for (size_t ia = 0; ia < sizeof(alphas) / sizeof(alphas[0]); ia++) {
    for (size_t ib = 0; ib < sizeof(betas) / sizeof(betas[0]); ib++) {
      OSQPFloat alpha = alphas[ia];
      OSQPFloat beta  = betas[ib];

      for (OSQPInt j = 0; j < n; j++) {
        double acc = (beta == (OSQPFloat)0.0) ? 0.0 : ((double)beta * (double)y_init[j]);
        if (alpha != (OSQPFloat)0.0) {
          double dot = 0.0;
          for (OSQPInt k = Ap[j]; k < Ap[j + 1]; k++) {
            dot += (double)Ax[k] * (double)x_vals[Ai[k]];
          }
          acc += (double)alpha * dot;
        }
        y_ref[j] = (OSQPFloat)acc;
      }

      OSQPVectorf_ptr ref{OSQPVectorf_new(y_ref, n)};
      OSQPVectorf_ptr result{OSQPVectorf_new(y_init, n)};

      OSQPMatrix_Atxpy(A.get(), x.get(), result.get(), alpha, beta);
      mu_assert(
        "Linear algebra tests: error in Atxpy alpha/beta and column-length sweep",
        OSQPVectorf_norm_inf_diff(result.get(), ref.get()) < TESTS_TOL);
    }
  }
}
