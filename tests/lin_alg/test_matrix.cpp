#include "test_lin_alg.h"
#include "lin_alg_data.h"

#ifndef OSQP_ALGEBRA_CUDA

TEST_CASE("Matrix: Sparse matrix construction", "[matrix][construction]") {

  OSQPFloat* Adns; // Conversion to dense matrix

  OSQPVectorf_ptr v1{nullptr};
  OSQPVectorf_ptr v2{nullptr};
  OSQPInt mn;

  lin_alg_sols_data_ptr data{generate_problem_lin_alg_sols_data()};

  mn = data->test_sp_matrix_A->m * data->test_sp_matrix_A->n;

  // Convert sparse to dense
  Adns = csc_to_dns(data->test_sp_matrix_A);

  //copy data into OSQPVectors
  v1.reset(OSQPVectorf_new(Adns, mn));
  v2.reset(OSQPVectorf_new(data->test_sp_matrix_Adns, mn));

  // Compute norm of the elementwise difference with
  mu_assert("Linear algebra tests: error in constructing sparse/dense matrix!",
            OSQPVectorf_norm_inf_diff(v1.get(), v2.get()) < TESTS_TOL);

  // Free memory
  c_free(Adns); // because of vars from file matrices.h
}

#endif /* ifndef OSQP_ALGEBRA_CUDA */


TEST_CASE("Matrix: Submatrix creation", "[matrix][creation") {
  lin_alg_sols_data_ptr data{generate_problem_lin_alg_sols_data()};

  OSQPMatrix_ptr lA{OSQPMatrix_new_from_csc(data->test_mat_vec_A,0)}; //asymmetric

  SECTION("submatrix: 4 rows") {
    OSQPInt        numInd = data->test_submat_A4_num;
    OSQPInt*       ind    = data->test_submat_A4_ind;
    OSQPCscMatrix* refCsc = data->test_submat_A4;

    // Reference matrix
    OSQPMatrix_ptr  refM{OSQPMatrix_new_from_csc(refCsc, 0)};

    // Extract submatrix
    OSQPVectori_ptr rows{OSQPVectori_new(ind, data->test_mat_vec_m)};
    OSQPMatrix_ptr  subM{OSQPMatrix_submatrix_byrows(lA.get(), rows.get())};

    mu_assert("Linear algebra tests: error in matrix operation, submatrix_by_rows has wrong column count",
              OSQPMatrix_get_n(subM.get()) == OSQPMatrix_get_n(lA.get()));

    mu_assert("Linear algebra tests: error in matrix operation, submatrix_by_rows has wrong row count",
              OSQPMatrix_get_m(subM.get()) == numInd);

    mu_assert("Linear algebra tests: error in matrix operation,submatrix_by_rows has wrong data",
              OSQPMatrix_is_eq(subM.get(), refM.get(), TESTS_TOL));
  }

  SECTION("submatrix: All (5) rows") {
    OSQPInt        numInd = data->test_submat_A5_num;
    OSQPInt*       ind    = data->test_submat_A5_ind;
    OSQPCscMatrix* refCsc = data->test_submat_A5;

    // Reference matrix
    OSQPMatrix_ptr  refM{OSQPMatrix_new_from_csc(refCsc, 0)};

    // Extract submatrix
    OSQPVectori_ptr rows{OSQPVectori_new(ind, data->test_mat_vec_m)};
    OSQPMatrix_ptr  subM{OSQPMatrix_submatrix_byrows(lA.get(), rows.get())};

    mu_assert("Linear algebra tests: error in matrix operation, submatrix_by_rows has wrong column count",
              OSQPMatrix_get_n(subM.get()) == OSQPMatrix_get_n(lA.get()));

    mu_assert("Linear algebra tests: error in matrix operation, submatrix_by_rows has wrong row count",
              OSQPMatrix_get_m(subM.get()) == numInd);

    mu_assert("Linear algebra tests: error in matrix operation,submatrix_by_rows has wrong data",
              OSQPMatrix_is_eq(subM.get(), refM.get(), TESTS_TOL));
  }

  SECTION("submatrix: Half (3) rows") {
    OSQPInt        numInd = data->test_submat_A3_num;
    OSQPInt*       ind    = data->test_submat_A3_ind;
    OSQPCscMatrix* refCsc = data->test_submat_A3;

    // Reference matrix
    OSQPMatrix_ptr  refM{OSQPMatrix_new_from_csc(refCsc, 0)};

    // Extract submatrix
    OSQPVectori_ptr rows{OSQPVectori_new(ind, data->test_mat_vec_m)};
    OSQPMatrix_ptr  subM{OSQPMatrix_submatrix_byrows(lA.get(), rows.get())};

    mu_assert("Linear algebra tests: error in matrix operation, submatrix_by_rows has wrong column count",
              OSQPMatrix_get_n(subM.get()) == OSQPMatrix_get_n(lA.get()));

    mu_assert("Linear algebra tests: error in matrix operation, submatrix_by_rows has wrong row count",
              OSQPMatrix_get_m(subM.get()) == numInd);

    mu_assert("Linear algebra tests: error in matrix operation,submatrix_by_rows has wrong data",
              OSQPMatrix_is_eq(subM.get(), refM.get(), TESTS_TOL));
  }

  SECTION("submatrix: No rows") {
    OSQPInt        numInd = data->test_submat_A0_num;
    OSQPInt*       ind    = data->test_submat_A0_ind;
    OSQPCscMatrix* refCsc = data->test_submat_A0;

    // Reference matrix
    OSQPMatrix_ptr  refM{OSQPMatrix_new_from_csc(refCsc, 0)};

    // Extract submatrix
    OSQPVectori_ptr rows{OSQPVectori_new(ind, data->test_mat_vec_m)};
    OSQPMatrix_ptr  subM{OSQPMatrix_submatrix_byrows(lA.get(), rows.get())};

    mu_assert("Linear algebra tests: error in matrix operation, submatrix_by_rows has wrong column count",
              OSQPMatrix_get_n(subM.get()) == OSQPMatrix_get_n(lA.get()));

    mu_assert("Linear algebra tests: error in matrix operation, submatrix_by_rows has wrong row count",
              OSQPMatrix_get_m(subM.get()) == numInd);

    mu_assert("Linear algebra tests: error in matrix operation,submatrix_by_rows has wrong data",
              OSQPMatrix_is_eq(subM.get(), refM.get(), TESTS_TOL));
  }
}

#ifndef OSQP_ALGEBRA_CUDA
TEST_CASE("Matrix: Diagonal extraction", "[matrix]") {
  lin_alg_sols_data_ptr data{generate_problem_lin_alg_sols_data()};

  SECTION("Square non-symmetric") {
    OSQPMatrix_ptr A{OSQPMatrix_new_from_csc(data->test_mat_ops_diag_A, 0)};
    OSQPVectorf_ptr ref{OSQPVectorf_new(data->test_mat_ops_diag_dA, data->test_mat_ops_diag_n)};

    OSQPVectorf_ptr res{OSQPVectorf_malloc(data->test_mat_ops_diag_n)};

    OSQPMatrix_extract_diag(A.get(), res.get());

    mu_assert("Error in extracted diagonal",
              OSQPVectorf_is_eq(ref.get(), res.get(), TESTS_TOL));
  }

  SECTION("Square symmetric, triangular") {
    OSQPMatrix_ptr P{OSQPMatrix_new_from_csc(data->test_mat_ops_diag_Pu, 1)};
    OSQPVectorf_ptr ref{OSQPVectorf_new(data->test_mat_ops_diag_dP, data->test_mat_ops_diag_n)};

    OSQPVectorf_ptr res{OSQPVectorf_malloc(data->test_mat_ops_diag_n)};

    OSQPMatrix_extract_diag(P.get(), res.get());

    mu_assert("Error in extracted diagonal",
              OSQPVectorf_is_eq(ref.get(), res.get(), TESTS_TOL));
  }
}
#endif

#ifndef OSQP_ALGEBRA_CUDA
TEST_CASE("Matrix: AtDA Diagonal extraction", "[matrix]") {
  lin_alg_sols_data_ptr data{generate_problem_lin_alg_sols_data()};

  OSQPInt m = data->test_mat_ops_diag_m;
  OSQPInt n = data->test_mat_ops_diag_n;

  // Matrix to use
  OSQPMatrix_ptr A{OSQPMatrix_new_from_csc(data->test_mat_ops_diag_Ar, 0)};

  // Result vector
  OSQPVectorf_ptr res{OSQPVectorf_malloc(n)};

  SECTION("Unity diagonal element") {
    OSQPVectorf_ptr D{OSQPVectorf_new(data->test_vec_ops_ones, m)};         // Diagonal
    OSQPVectorf_ptr ref{OSQPVectorf_new(data->test_mat_ops_diag_AtA, n)};   // Reference

    OSQPMatrix_AtDA_extract_diag(A.get(), D.get(), res.get());

    mu_assert("Error in extracted diagonal",
              OSQPVectorf_is_eq(ref.get(), res.get(), TESTS_TOL));
  }

  SECTION("Simple diagonal scaling") {
    OSQPVectorf_ptr D{OSQPVectorf_new(data->test_vec_ops_vn, m)};           // Diagonal
    OSQPVectorf_ptr ref{OSQPVectorf_new(data->test_mat_ops_diag_AtRnA, n)}; // Reference

    OSQPMatrix_AtDA_extract_diag(A.get(), D.get(), res.get());

    mu_assert("Error in extracted diagonal",
              OSQPVectorf_is_eq(ref.get(), res.get(), TESTS_TOL));
  }

  SECTION("Complicated diagonal scaling") {
    OSQPVectorf_ptr D{OSQPVectorf_new(data->test_vec_ops_v1, m)};          // Diagonal
    OSQPVectorf_ptr ref{OSQPVectorf_new(data->test_mat_ops_diag_AtRA, n)}; // Reference

    OSQPMatrix_AtDA_extract_diag(A.get(), D.get(), res.get());

    mu_assert("Error in extracted diagonal",
              OSQPVectorf_is_eq(ref.get(), res.get(), TESTS_TOL));
  }
}
#endif

TEST_CASE("Matrix: Equality test", "[matrix]") {
  lin_alg_sols_data_ptr data{generate_problem_lin_alg_sols_data()};

  // Import data matrices (4 copies) and vector data
  // Matrices used for tests
  OSQPMatrix_ptr A{OSQPMatrix_new_from_csc(data->test_mat_ops_A, 0)}; //asymmetric

  OSQPMatrix_ptr vA{OSQPMatrix_new_from_csc(data->test_mat_vec_A,0)}; //asymmetric
  OSQPMatrix_ptr A4{OSQPMatrix_new_from_csc(data->test_submat_A4,0)}; //asymmetric
  OSQPMatrix_ptr A5{OSQPMatrix_new_from_csc(data->test_submat_A5,0)}; //asymmetric

  SECTION("Matrix equality") {
    mu_assert("Linear algebra tests: error in matrix equality - same matrix not equal",
              OSQPMatrix_is_eq(vA.get(), vA.get(), TESTS_TOL));

    mu_assert("Linear algebra tests: error in matrix equality - similar matrices not equal",
              OSQPMatrix_is_eq(vA.get(), A5.get(), TESTS_TOL));
  }

  SECTION("Row/column count differents") {
    mu_assert("Linear algebra tests: error in matrix equality - different row count",
              OSQPMatrix_is_eq(vA.get(), A4.get(), TESTS_TOL) == 0);

    mu_assert("Linear algebra tests: error in matrix equality - different column count",
              OSQPMatrix_is_eq(vA.get(), A.get(), TESTS_TOL) == 0);
  }

  SECTION("All values different") {
    OSQPMatrix_mult_scalar(vA.get(), 3.0);

    mu_assert("Linear algebra tests: error in matrix equality - values changed",
              OSQPMatrix_is_eq(vA.get(), A5.get(), TESTS_TOL) == 0);
  }

  SECTION("Initial values different") {
    std::unique_ptr<OSQPFloat[]> mulval(new OSQPFloat[5]);
    mulval[0] = 4.0;
    mulval[1] = 1.0;
    mulval[2] = 1.0;
    mulval[3] = 1.0;
    mulval[4] = 1.0;

    OSQPVectorf_ptr mulvec{OSQPVectorf_new(mulval.get(), 5)};

    OSQPMatrix_lmult_diag(vA.get(), mulvec.get());

    mu_assert("Linear algebra tests: error in matrix equality - initial values changed",
              OSQPMatrix_is_eq(vA.get(), A5.get(), TESTS_TOL) == 0);
  }

  SECTION("Final values different") {
    std::unique_ptr<OSQPFloat[]> mulval(new OSQPFloat[5]);
    mulval[0] = 1.0;
    mulval[1] = 1.0;
    mulval[2] = 1.0;
    mulval[3] = 1.0;
    mulval[4] = 4.0;

    OSQPVectorf_ptr mulvec{OSQPVectorf_new(mulval.get(), 5)};

    OSQPMatrix_lmult_diag(vA.get(), mulvec.get());

    mu_assert("Linear algebra tests: error in matrix equality - final values changed",
              OSQPMatrix_is_eq(vA.get(), A5.get(), TESTS_TOL) == 0);
  }

}

TEST_CASE("Matrix: Operations", "[matrix][operation]")  {
  lin_alg_sols_data_ptr data{generate_problem_lin_alg_sols_data()};

  // Import data matrices (4 copies) and vector data
  // Matrices used for tests
  OSQPMatrix_ptr A{OSQPMatrix_new_from_csc(data->test_mat_ops_A, 0)}; //asymmetric
  OSQPMatrix_ptr Ad{OSQPMatrix_new_from_csc(data->test_mat_ops_A,0)}; //asymmetric
  OSQPMatrix_ptr dA{OSQPMatrix_new_from_csc(data->test_mat_ops_A,0)}; //asymmetric
  OSQPMatrix_ptr sA{OSQPMatrix_new_from_csc(data->test_mat_ops_A,0)}; //asymmetric

  OSQPVectorf_ptr d{OSQPVectorf_new(data->test_mat_ops_d, data->test_mat_ops_n)};

  // Result vectors
  OSQPMatrix_ptr  refM{nullptr};
  OSQPVectorf_ptr refv{nullptr};
  OSQPVectorf_ptr resultv{nullptr};

#ifndef OSQP_ALGEBRA_CUDA

  // Scalar multiply every element in A
  refM.reset(OSQPMatrix_new_from_csc(data->test_mat_ops_scaled, 0)); //asymmetric

  OSQPMatrix_mult_scalar(sA.get(), 2.0);
  mu_assert(
    "Linear algebra tests: error in matrix operation, scalar multiply",
    OSQPMatrix_is_eq(sA.get(), refM.get(), TESTS_TOL));

  // Premultiply matrix A
  refM.reset(OSQPMatrix_new_from_csc(data->test_mat_ops_prem_diag, 0)); //asymmetric

  OSQPMatrix_lmult_diag(dA.get(), d.get());
  mu_assert(
    "Linear algebra tests: error in matrix operation, premultiply diagonal",
    OSQPMatrix_is_eq(dA.get(), refM.get(), TESTS_TOL));

  // Postmultiply matrix A
  refM.reset(OSQPMatrix_new_from_csc(data->test_mat_ops_postm_diag, 0)); //asymmetric

  OSQPMatrix_rmult_diag(Ad.get(), d.get());
  mu_assert(
    "Linear algebra tests: error in matrix operation, postmultiply diagonal",
    OSQPMatrix_is_eq(Ad.get(), refM.get(), TESTS_TOL));

#endif /* ifndef OSQP_ALGEBRA_CUDA */

  // Maximum norm over columns
  refv.reset(OSQPVectorf_new(data->test_mat_ops_inf_norm_cols, data->test_mat_ops_n));
  resultv.reset(OSQPVectorf_malloc(data->test_mat_ops_n));

  OSQPMatrix_col_norm_inf(A.get(), resultv.get());
  mu_assert(
    "Linear algebra tests: error in matrix operation, max norm over columns",
    OSQPVectorf_norm_inf_diff(refv.get(), resultv.get()) < TESTS_TOL);

  // Maximum norm over rows
  refv.reset(OSQPVectorf_new(data->test_mat_ops_inf_norm_rows, data->test_mat_ops_n));
  resultv.reset(OSQPVectorf_malloc(data->test_mat_ops_n));

  OSQPMatrix_row_norm_inf(A.get(), resultv.get());
  mu_assert(
    "Linear algebra tests: error in matrix operation, max norm over rows",
    OSQPVectorf_norm_inf_diff(refv.get(), resultv.get()) < TESTS_TOL);
}

TEST_CASE("Matrix: Symmetric upper-triangular infinity norms", "[matrix][operation]") {
  lin_alg_sols_data_ptr data{generate_problem_lin_alg_sols_data()};

  SECTION("Generated symmetric matrix") {
    OSQPInt n = data->test_mat_extr_triu_n;
    OSQPMatrix_ptr Pu{OSQPMatrix_new_from_csc(data->test_mat_extr_triu_Pu, 1)};
    OSQPVectorf_ptr ref{OSQPVectorf_new(data->test_mat_extr_triu_P_inf_norm_cols, n)};
    OSQPVectorf_ptr col_norm{OSQPVectorf_malloc(n)};
    OSQPVectorf_ptr row_norm{OSQPVectorf_malloc(n)};

    OSQPMatrix_col_norm_inf(Pu.get(), col_norm.get());
    mu_assert(
      "Linear algebra tests: error in symmetric triu max norm over columns",
      OSQPVectorf_norm_inf_diff(ref.get(), col_norm.get()) < TESTS_TOL);

    OSQPMatrix_row_norm_inf(Pu.get(), row_norm.get());
    mu_assert(
      "Linear algebra tests: error in symmetric triu max norm over rows",
      OSQPVectorf_norm_inf_diff(ref.get(), row_norm.get()) < TESTS_TOL);
  }

  SECTION("Off-diagonal entries dominate column norms") {
    // Full matrix: [[1, 10], [10, 101]] -> norms [10, 101]
    OSQPFloat P_x[3] = { 1.0, 10.0, 101.0 };
    OSQPInt   P_i[3] = { 0, 0, 1 };
    OSQPInt   P_p[3] = { 0, 1, 3 };
    OSQPCscMatrix P_csc;
    OSQPCscMatrix_set_data(&P_csc, 2, 2, 3, P_x, P_i, P_p);

    OSQPFloat expected_P[2] = { 10.0, 101.0 };
    OSQPMatrix_ptr  P{OSQPMatrix_new_from_csc(&P_csc, 1)};
    OSQPVectorf_ptr ref{OSQPVectorf_new(expected_P, 2)};
    OSQPVectorf_ptr res{OSQPVectorf_malloc(2)};

    OSQPMatrix_col_norm_inf(P.get(), res.get());
    mu_assert(
      "Linear algebra tests: col_norm_inf ignored lower triangle of symmetric matrix",
      OSQPVectorf_norm_inf_diff(ref.get(), res.get()) < TESTS_TOL);

    OSQPMatrix_row_norm_inf(P.get(), res.get());
    mu_assert(
      "Linear algebra tests: row_norm_inf error on symmetric matrix",
      OSQPVectorf_norm_inf_diff(ref.get(), res.get()) < TESTS_TOL);

    // Swapped order: [[101, 10], [10, 1]] -> norms [101, 10]
    OSQPFloat Ps_x[3] = { 101.0, 10.0, 1.0 };
    OSQPCscMatrix Ps_csc;
    OSQPCscMatrix_set_data(&Ps_csc, 2, 2, 3, Ps_x, P_i, P_p);

    OSQPFloat expected_Ps[2] = { 101.0, 10.0 };
    OSQPMatrix_ptr  Ps{OSQPMatrix_new_from_csc(&Ps_csc, 1)};
    OSQPVectorf_ptr refs{OSQPVectorf_new(expected_Ps, 2)};

    OSQPMatrix_col_norm_inf(Ps.get(), res.get());
    mu_assert(
      "Linear algebra tests: col_norm_inf error on permuted symmetric matrix",
      OSQPVectorf_norm_inf_diff(refs.get(), res.get()) < TESTS_TOL);

    // Column 0 has no stored upper-triangular entries; negative off-diagonals dominate:
    // Full matrix: [[0, -15, 0], [-15, 2, -20], [0, -20, 3]] -> norms [15, 20, 20]
    OSQPFloat M_x[4] = { -15.0, 2.0, -20.0, 3.0 };
    OSQPInt   M_i[4] = { 0, 1, 1, 2 };
    OSQPInt   M_p[4] = { 0, 0, 2, 4 };
    OSQPCscMatrix M_csc;
    OSQPCscMatrix_set_data(&M_csc, 3, 3, 4, M_x, M_i, M_p);

    OSQPFloat expected_M[3] = { 15.0, 20.0, 20.0 };
    OSQPMatrix_ptr  M{OSQPMatrix_new_from_csc(&M_csc, 1)};
    OSQPVectorf_ptr refM{OSQPVectorf_new(expected_M, 3)};
    OSQPVectorf_ptr resM{OSQPVectorf_malloc(3)};

    OSQPMatrix_col_norm_inf(M.get(), resM.get());
    mu_assert(
      "Linear algebra tests: col_norm_inf error with empty stored column and negative off-diagonals",
      OSQPVectorf_norm_inf_diff(refM.get(), resM.get()) < TESTS_TOL);

    OSQPMatrix_row_norm_inf(M.get(), resM.get());
    mu_assert(
      "Linear algebra tests: row_norm_inf error with empty stored column and negative off-diagonals",
      OSQPVectorf_norm_inf_diff(refM.get(), resM.get()) < TESTS_TOL);
  }

  SECTION("Diagonal-only, zero column, and empty symmetric matrices") {
    // Zero row/col 1 with off-diagonal (0, 2) = -7:
    // Full matrix: [[2, 0, -7], [0, 0, 0], [-7, 0, 4]] -> norms [7, 0, 7]
    OSQPFloat Z_x[3] = { 2.0, -7.0, 4.0 };
    OSQPInt   Z_i[3] = { 0, 0, 2 };
    OSQPInt   Z_p[4] = { 0, 1, 1, 3 };
    OSQPCscMatrix Z_csc;
    OSQPCscMatrix_set_data(&Z_csc, 3, 3, 3, Z_x, Z_i, Z_p);

    OSQPFloat expected_Z[3] = { 7.0, 0.0, 7.0 };
    OSQPMatrix_ptr  Z{OSQPMatrix_new_from_csc(&Z_csc, 1)};
    OSQPVectorf_ptr refZ{OSQPVectorf_new(expected_Z, 3)};
    OSQPVectorf_ptr resZ{OSQPVectorf_malloc(3)};

    OSQPMatrix_col_norm_inf(Z.get(), resZ.get());
    mu_assert(
      "Linear algebra tests: col_norm_inf error with zero column",
      OSQPVectorf_norm_inf_diff(refZ.get(), resZ.get()) < TESTS_TOL);

    // Diagonal-only symmetric matrix: [[-3, 0], [0, 5]] -> norms [3, 5]
    OSQPFloat D_x[2] = { -3.0, 5.0 };
    OSQPInt   D_i[2] = { 0, 1 };
    OSQPInt   D_p[3] = { 0, 1, 2 };
    OSQPCscMatrix D_csc;
    OSQPCscMatrix_set_data(&D_csc, 2, 2, 2, D_x, D_i, D_p);

    OSQPFloat expected_D[2] = { 3.0, 5.0 };
    OSQPMatrix_ptr  D{OSQPMatrix_new_from_csc(&D_csc, 1)};
    OSQPVectorf_ptr refD{OSQPVectorf_new(expected_D, 2)};
    OSQPVectorf_ptr resD{OSQPVectorf_malloc(2)};

    OSQPMatrix_col_norm_inf(D.get(), resD.get());
    mu_assert(
      "Linear algebra tests: col_norm_inf error on diagonal symmetric matrix",
      OSQPVectorf_norm_inf_diff(refD.get(), resD.get()) < TESTS_TOL);

    // Empty (all-zero) symmetric matrix -> norms [0, 0]
    OSQPMatrix_ptr  E{OSQPMatrix_new_from_csc(data->test_mat_no_entries, 1)};
    OSQPVectorf_ptr refE{OSQPVectorf_new(data->test_vec_zeros, 2)};

    OSQPMatrix_col_norm_inf(E.get(), resD.get());
    mu_assert(
      "Linear algebra tests: col_norm_inf error on empty symmetric matrix",
      OSQPVectorf_norm_inf_diff(refE.get(), resD.get()) < TESTS_TOL);
  }
}
