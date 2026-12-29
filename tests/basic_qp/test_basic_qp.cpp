#include <catch2/catch.hpp>

#include "osqp_api.h"    /* OSQP API wrapper (public + some private) */
#include "osqp_tester.h" /* Tester helpers */
#include "test_utils.h"  /* Testing Helper functions */

#include "basic_qp_data.h"


TEST_CASE_METHOD(basic_qp_test_fixture, "Basic QP: Solve", "[solve][qp]")
{
  OSQPInt exitflag;

  // Test-specific options
  settings->polishing     = 1;
  settings->scaling       = 0;
  settings->warm_starting = 0;

  /* Test all possible linear system solvers in this test case */
  settings->linsys_solver = GENERATE(filter(&isLinsysSupported, values({OSQP_DIRECT_SOLVER, OSQP_INDIRECT_SOLVER})));

  CAPTURE(settings->linsys_solver);

  // Setup solver
  exitflag = osqp_setup(&tmpSolver, data->P, data->q,
                        data->A, data->l, data->u,
                        data->m, data->n, settings.get());
  solver.reset(tmpSolver);

  // Setup correct
  mu_assert("Basic QP test solve: Setup error!", exitflag == 0);

  // Solve Problem
  osqp_solve(solver.get());

  // Compare solver statuses
  mu_assert("Basic QP test solve: Error in solver status!",
      solver->info->status_val == sols_data->status_test);

  // Compare primal solutions
  mu_assert("Basic QP test solve: Error in primal solution!",
      vec_norm_inf_diff(solver->solution->x, sols_data->x_test,
            data->n) < TESTS_TOL);

  // Compare dual solutions
  mu_assert("Basic QP test solve: Error in dual solution!",
      vec_norm_inf_diff(solver->solution->y, sols_data->y_test,
            data->m) < TESTS_TOL);


  // Compare objective values
  mu_assert("Basic QP test solve: Error in objective value!",
      c_absval(solver->info->obj_val - sols_data->obj_value_test) <
      TESTS_TOL);
}

TEST_CASE_METHOD(basic_qp_test_fixture, "Basic QP: Settings", "[solve][qp]")
{
  OSQPInt        exitflag;
  OSQPInt        tmp_int;
  OSQPFloat      tmp_float;
  OSQPCscMatrix* tmp_mat;
  OSQPCscMatrix* P_tmp;

  // Define Solver settings as default
  settings->max_iter      = 2000;
  settings->alpha         = 1.6;
  settings->polishing     = 1;
  settings->scaling       = 0;
  settings->verbose       = 1;
  settings->warm_starting = 0;

  // Setup solver
  exitflag = osqp_setup(&tmpSolver, data->P, data->q,
                        data->A, data->l, data->u,
                        data->m, data->n, settings.get());
  solver.reset(tmpSolver);

  // Setup correct
  mu_assert("Basic QP test solve: Setup error!", exitflag == 0);


  // Solve Problem
  osqp_solve(solver.get());

  // Compare solver statuses
  mu_assert("Basic QP test solve: Error in solver status!",
	    solver->info->status_val == sols_data->status_test);

  // Compare primal solutions
  mu_assert("Basic QP test solve: Error in primal solution!",
	    vec_norm_inf_diff(solver->solution->x, sols_data->x_test,
			      data->n) < TESTS_TOL);

  // Compare dual solutions
  mu_assert("Basic QP test solve: Error in dual solution!",
	    vec_norm_inf_diff(solver->solution->y, sols_data->y_test,
			      data->m) < TESTS_TOL);


  // Compare objective values
  mu_assert("Basic QP test solve: Error in objective value!",
	    c_absval(solver->info->obj_val - sols_data->obj_value_test) <
	    TESTS_TOL);

  // Try to set wrong settings
  mu_assert("Basic QP test solve: Wrong value of rho not caught!",
	    osqp_update_rho(solver.get(), -0.1) == 1);

  settings->max_iter = -1;
  mu_assert("Basic QP test solve: Wrong value of max_iter not caught!",
	    osqp_update_settings(solver.get(), settings.get()) > 0);
  settings->max_iter = 2000;

  settings->eps_abs = -1.;
  mu_assert("Basic QP test solve: Wrong value of eps_abs not caught!",
	    osqp_update_settings(solver.get(), settings.get()) > 0);
  settings->eps_abs = OSQP_EPS_ABS;

  settings->eps_rel = -1.;
  mu_assert("Basic QP test solve: Wrong value of eps_rel not caught!",
	    osqp_update_settings(solver.get(), settings.get()) > 0);
  settings->eps_rel = OSQP_EPS_REL;

  settings->eps_prim_inf = -0.1;
  mu_assert("Basic QP test solve: Wrong value of eps_prim_inf not caught!",
	    osqp_update_settings(solver.get(), settings.get()) > 0);
  settings->eps_prim_inf = OSQP_EPS_PRIM_INF;

  settings->eps_dual_inf = -0.1;
  mu_assert("Basic QP test solve: Wrong value of eps_dual_inf not caught!",
	    osqp_update_settings(solver.get(), settings.get()) > 0);
  settings->eps_dual_inf = OSQP_EPS_DUAL_INF;

  settings->alpha = 2.0;
  mu_assert("Basic QP test solve: Wrong value of alpha not caught!",
	    osqp_update_settings(solver.get(), settings.get()) > 0);
  settings->alpha = OSQP_ALPHA;

  settings->warm_starting = -1;
  mu_assert("Basic QP test solve: Wrong value of warm_starting not caught!",
	    osqp_update_settings(solver.get(), settings.get()) > 0);
  settings->warm_starting = 0;

  settings->scaled_termination = 2;
  mu_assert("Basic QP test solve: Wrong value of scaled_termination not caught!",
	    osqp_update_settings(solver.get(), settings.get()) > 0);
  settings->scaled_termination = OSQP_SCALED_TERMINATION;

  settings->check_termination = -1;
  mu_assert("Basic QP test solve: Wrong value of check_termination not caught!",
	    osqp_update_settings(solver.get(), settings.get()) > 0);
  settings->check_termination = OSQP_CHECK_TERMINATION;

  settings->delta = 0.0;
  mu_assert("Basic QP test solve: Wrong value of delta not caught!",
	    osqp_update_settings(solver.get(), settings.get()) > 0);
  settings->delta = OSQP_DELTA;

  settings->polishing = 2;
  mu_assert("Basic QP test solve: Wrong value of polishing not caught!",
	    osqp_update_settings(solver.get(), settings.get()) > 0);
  settings->polishing = 1;

  settings->polish_refine_iter = -1;
  mu_assert("Basic QP test solve: Wrong value of polish_refine_iter not caught!",
	    osqp_update_settings(solver.get(), settings.get()) > 0);
  settings->polish_refine_iter = OSQP_POLISH_REFINE_ITER;

  settings->verbose = 2;
  mu_assert("Basic QP test solve: Wrong value of verbose not caught!",
	    osqp_update_settings(solver.get(), settings.get()) > 0);
  settings->verbose = 1;

  /* =============================
       SETUP WITH WRONG SETTINGS
     ============================= */
  tmpSolver = nullptr;

  // Setup solver with empty settings
  exitflag = osqp_setup(&tmpSolver, data->P, data->q,
                        data->A, data->l, data->u,
                        data->m, data->n, OSQP_NULL);
  solver.reset(tmpSolver);

  mu_assert("Basic QP test solve: Setup should result in error due to empty settings",
            exitflag == OSQP_SETTINGS_VALIDATION_ERROR);

  // Setup solver with a wrong number of scaling iterations
  tmp_int = settings->scaling;
  settings->scaling = -1;
  exitflag = osqp_setup(&tmpSolver, data->P, data->q,
                        data->A, data->l, data->u,
                        data->m, data->n, settings.get());
  solver.reset(tmpSolver);
  mu_assert("Basic QP test solve: Setup should result in error due to a negative number of scaling iterations",
            exitflag == OSQP_SETTINGS_VALIDATION_ERROR);
  settings->scaling = tmp_int;

  // Setup solver with wrong settings->adaptive_rho
  tmp_int = settings->adaptive_rho;
  settings->adaptive_rho = _OSQP_ADAPTIVE_RHO_UPDATE_LAST_VALUE+5;
  exitflag = osqp_setup(&tmpSolver, data->P, data->q,
                        data->A, data->l, data->u,
                        data->m, data->n, settings.get());
  solver.reset(tmpSolver);
  mu_assert("Basic QP test solve: Setup should result in error due to non-boolean settings->adaptive_rho",
            exitflag == OSQP_SETTINGS_VALIDATION_ERROR);
  settings->adaptive_rho = tmp_int;

  // Setup solver with wrong settings->adaptive_rho_interval
  tmp_int = settings->adaptive_rho_interval;
  settings->adaptive_rho_interval = -1;
  exitflag = osqp_setup(&tmpSolver, data->P, data->q,
                        data->A, data->l, data->u,
                        data->m, data->n, settings.get());
  solver.reset(tmpSolver);
  mu_assert("Basic QP test solve: Setup should result in error due to negative settings->adaptive_rho_interval",
            exitflag == OSQP_SETTINGS_VALIDATION_ERROR);
  settings->adaptive_rho_interval = tmp_int;

#ifdef OSQP_ENABLE_PROFILING
  // Setup solver with wrong settings->adaptive_rho_fraction
  tmp_float = settings->adaptive_rho_fraction;
  settings->adaptive_rho_fraction = -1.5;
  // Setup solver
  exitflag = osqp_setup(&tmpSolver, data->P, data->q,
                        data->A, data->l, data->u,
                        data->m, data->n, settings.get());
  solver.reset(tmpSolver);
  mu_assert("Basic QP test solve: Setup should result in error due to non-positive settings->adaptive_rho_fraction",
            exitflag == OSQP_SETTINGS_VALIDATION_ERROR);
  settings->adaptive_rho_fraction = tmp_float;
#endif

  // Setup solver with wrong settings->adaptive_rho_tolerance
  tmp_float = settings->adaptive_rho_tolerance;
  settings->adaptive_rho_tolerance = 0.5;
  exitflag = osqp_setup(&tmpSolver, data->P, data->q,
                        data->A, data->l, data->u,
                        data->m, data->n, settings.get());
  solver.reset(tmpSolver);
  mu_assert("Basic QP test solve: Setup should result in error due to wrong settings->adaptive_rho_tolerance",
            exitflag == OSQP_SETTINGS_VALIDATION_ERROR);
  settings->adaptive_rho_tolerance = tmp_float;

  // Setup solver with wrong settings->polish_refine_iter
  tmp_int = settings->polish_refine_iter;
  settings->polish_refine_iter = -3;
  exitflag = osqp_setup(&tmpSolver, data->P, data->q,
                        data->A, data->l, data->u,
                        data->m, data->n, settings.get());
  solver.reset(tmpSolver);
  mu_assert("Basic QP test solve: Setup should result in error due to negative settings->polish_refine_iter",
            exitflag == OSQP_SETTINGS_VALIDATION_ERROR);
  settings->polish_refine_iter = tmp_int;

  // Setup solver with wrong settings->rho
  tmp_float = settings->rho;
  settings->rho = 0.0;
  exitflag = osqp_setup(&tmpSolver, data->P, data->q,
                        data->A, data->l, data->u,
                        data->m, data->n, settings.get());
  solver.reset(tmpSolver);
  mu_assert("Basic QP test solve: Setup should result in error due to non-positive settings->rho",
            exitflag == OSQP_SETTINGS_VALIDATION_ERROR);
  settings->rho = tmp_float;

  // Setup solver with wrong settings->sigma
  tmp_float = settings->sigma;
  settings->sigma = -0.1;
  exitflag = osqp_setup(&tmpSolver, data->P, data->q,
                        data->A, data->l, data->u,
                        data->m, data->n, settings.get());
  solver.reset(tmpSolver);
  mu_assert("Basic QP test solve: Setup should result in error due to non-positive settings->sigma",
            exitflag == OSQP_SETTINGS_VALIDATION_ERROR);
  settings->sigma = tmp_float;

  // Setup solver with wrong settings->delta
  tmp_float = settings->delta;
  settings->delta = -1.1;
  exitflag = osqp_setup(&tmpSolver, data->P, data->q,
                        data->A, data->l, data->u,
                        data->m, data->n, settings.get());
  solver.reset(tmpSolver);
  mu_assert("Basic QP test solve: Setup should result in error due to non-positive settings->delta",
            exitflag == OSQP_SETTINGS_VALIDATION_ERROR);
  settings->delta = tmp_float;

  // Setup solver with wrong settings->max_iter
  tmp_int = settings->max_iter;
  settings->max_iter = 0;
  exitflag = osqp_setup(&tmpSolver, data->P, data->q,
                        data->A, data->l, data->u,
                        data->m, data->n, settings.get());
  solver.reset(tmpSolver);
  mu_assert("Basic QP test solve: Setup should result in error due to non-positive settings->max_iter",
            exitflag == OSQP_SETTINGS_VALIDATION_ERROR);
  settings->max_iter = tmp_int;

  // Setup solver with wrong settings->eps_abs
  tmp_float = settings->eps_abs;
  settings->eps_abs = -1.1;
  exitflag = osqp_setup(&tmpSolver, data->P, data->q,
                        data->A, data->l, data->u,
                        data->m, data->n, settings.get());
  solver.reset(tmpSolver);
  mu_assert("Basic QP test solve: Setup should result in error due to negative settings->eps_abs",
            exitflag == OSQP_SETTINGS_VALIDATION_ERROR);
  settings->eps_abs = tmp_float;

  // Setup solver with wrong settings->eps_rel
  tmp_float = settings->eps_rel;
  settings->eps_rel = -0.1;
  exitflag = osqp_setup(&tmpSolver, data->P, data->q,
                        data->A, data->l, data->u,
                        data->m, data->n, settings.get());
  solver.reset(tmpSolver);
  mu_assert("Basic QP test solve: Setup should result in error due to negative settings->eps_rel",
            exitflag == OSQP_SETTINGS_VALIDATION_ERROR);
  settings->eps_rel = tmp_float;

  // Setup solver with wrong settings->eps_prim_inf
  tmp_float = settings->eps_prim_inf;
  settings->eps_prim_inf = -0.1;
  exitflag = osqp_setup(&tmpSolver, data->P, data->q,
                        data->A, data->l, data->u,
                        data->m, data->n, settings.get());
  solver.reset(tmpSolver);
  mu_assert("Basic QP test solve: Setup should result in error due to non-positive settings->eps_prim_inf",
            exitflag == OSQP_SETTINGS_VALIDATION_ERROR);
  settings->eps_prim_inf = tmp_float;

  // Setup solver with wrong settings->eps_dual_inf
  tmp_float = settings->eps_dual_inf;
  settings->eps_dual_inf = 0.0;
  exitflag = osqp_setup(&tmpSolver, data->P, data->q,
                        data->A, data->l, data->u,
                        data->m, data->n, settings.get());
  solver.reset(tmpSolver);
  mu_assert("Basic QP test solve: Setup should result in error due to non-positive settings->eps_dual_inf",
            exitflag == OSQP_SETTINGS_VALIDATION_ERROR);
  settings->eps_dual_inf = tmp_float;

  // Setup solver with wrong settings->alpha
  tmp_float = settings->alpha;
  settings->alpha = 2.0;
  exitflag = osqp_setup(&tmpSolver, data->P, data->q,
                        data->A, data->l, data->u,
                        data->m, data->n, settings.get());
  solver.reset(tmpSolver);
  mu_assert("Basic QP test solve: Setup should result in error due to wrong settings->alpha",
            exitflag == OSQP_SETTINGS_VALIDATION_ERROR);
  settings->alpha = tmp_float;

  // Setup solver with wrong settings->linsys_solver
  enum osqp_linsys_solver_type tmp_solver_type = settings->linsys_solver;
  settings->linsys_solver = OSQP_UNKNOWN_SOLVER;
  exitflag = osqp_setup(&tmpSolver, data->P, data->q,
                        data->A, data->l, data->u,
                        data->m, data->n, settings.get());
  solver.reset(tmpSolver);
  mu_assert("Basic QP test solve: Setup should result in error due to wrong settings->linsys_solver",
            exitflag == OSQP_SETTINGS_VALIDATION_ERROR);
  settings->linsys_solver = tmp_solver_type;

  // Setup solver with wrong settings->verbose
  tmp_int = settings->verbose;
  settings->verbose = 2;
  exitflag = osqp_setup(&tmpSolver, data->P, data->q,
                        data->A, data->l, data->u,
                        data->m, data->n, settings.get());
  solver.reset(tmpSolver);
  mu_assert("Basic QP test solve: Setup should result in error due to non-boolean settings->verbose",
            exitflag == OSQP_SETTINGS_VALIDATION_ERROR);
  settings->verbose = tmp_int;

  // Setup solver with wrong settings->scaled_termination
  tmp_int = settings->scaled_termination;
  settings->scaled_termination = 2;
  exitflag = osqp_setup(&tmpSolver, data->P, data->q,
                        data->A, data->l, data->u,
                        data->m, data->n, settings.get());
  solver.reset(tmpSolver);
  mu_assert("Basic QP test solve: Setup should result in error due to non-boolean settings->scaled_termination",
            exitflag == OSQP_SETTINGS_VALIDATION_ERROR);
  settings->scaled_termination = tmp_int;

  // Setup solver with wrong settings->check_termination
  tmp_int = settings->check_termination;
  settings->check_termination = -1;
  exitflag = osqp_setup(&tmpSolver, data->P, data->q,
                        data->A, data->l, data->u,
                        data->m, data->n, settings.get());
  solver.reset(tmpSolver);
  mu_assert("Basic QP test solve: Setup should result in error due to non-boolean settings->check_termination",
            exitflag == OSQP_SETTINGS_VALIDATION_ERROR);
  settings->check_termination = tmp_int;

  // Setup solver with wrong settings->warm_starting
  tmp_int = settings->warm_starting;
  settings->warm_starting = 5;
  exitflag = osqp_setup(&tmpSolver, data->P, data->q,
                        data->A, data->l, data->u,
                        data->m, data->n, settings.get());
  solver.reset(tmpSolver);
  mu_assert("Basic QP test solve: Setup should result in error due to non-boolean settings->warm_starting",
            exitflag == OSQP_SETTINGS_VALIDATION_ERROR);
  settings->warm_starting = tmp_int;

#ifdef OSQP_ENABLE_PROFILING
  // Setup solver with wrong settings->time_limit
  tmp_float = settings->time_limit;
  settings->time_limit = -0.2;
  exitflag = osqp_setup(&tmpSolver, data->P, data->q,
                        data->A, data->l, data->u,
                        data->m, data->n, settings.get());
  solver.reset(tmpSolver);
  mu_assert("Basic QP test solve: Setup should result in error due to wrong settings->time_limit",
            exitflag == OSQP_SETTINGS_VALIDATION_ERROR);
  settings->time_limit = tmp_float;
#endif


  /* =========================
       SETUP WITH WRONG DATA
     ========================= */

  // Setup solver with empty data
  exitflag = osqp_setup(&tmpSolver, OSQP_NULL, OSQP_NULL,
                        OSQP_NULL, OSQP_NULL, OSQP_NULL,
                        data->m, data->n, settings.get());
  solver.reset(tmpSolver);
  mu_assert("Basic QP test solve: Setup should result in error due to empty data",
            exitflag == OSQP_DATA_VALIDATION_ERROR);

  // Setup solver with wrong data->m
  tmp_int = data->m;
  data->m = data->m - 1;
  exitflag = osqp_setup(&tmpSolver, data->P, data->q,
                        data->A, data->l, data->u,
                        data->m, data->n, settings.get());
  solver.reset(tmpSolver);
  mu_assert("Basic QP test solve: Setup should result in error due to wrong data->m",
            exitflag == OSQP_DATA_VALIDATION_ERROR);
  data->m = tmp_int;

  // Setup solver with wrong data->n
  tmp_int = data->n;
  data->n = data->n + 1;
  exitflag = osqp_setup(&tmpSolver, data->P, data->q,
                        data->A, data->l, data->u,
                        data->m, data->n, settings.get());
  solver.reset(tmpSolver);
  mu_assert("Basic QP test solve: Setup should result in error due to wrong data->n",
            exitflag == OSQP_DATA_VALIDATION_ERROR);

  // Setup solver with zero data->n
  data->n = 0;
  exitflag = osqp_setup(&tmpSolver, data->P, data->q,
                        data->A, data->l, data->u,
                        data->m, data->n, settings.get());
  solver.reset(tmpSolver);
  mu_assert("Basic QP test solve: Setup should result in error due to zero data->n",
            exitflag == OSQP_DATA_VALIDATION_ERROR);
  data->n = tmp_int;

  // Setup solver with wrong P->m
  tmp_int = data->P->m;
  data->P->m = data->n + 1;
  exitflag = osqp_setup(&tmpSolver, data->P, data->q,
                        data->A, data->l, data->u,
                        data->m, data->n, settings.get());
  solver.reset(tmpSolver);
  mu_assert("Basic QP test solve: Setup should result in error due to wrong P->m",
            exitflag == OSQP_DATA_VALIDATION_ERROR);
  data->P->m = tmp_int;

  // Setup solver with wrong P->n
  tmp_int = data->P->n;
  data->P->n = data->n + 1;
  exitflag = osqp_setup(&tmpSolver, data->P, data->q,
                        data->A, data->l, data->u,
                        data->m, data->n, settings.get());
  solver.reset(tmpSolver);
  mu_assert("Basic QP test solve: Setup should result in error due to wrong P->n",
            exitflag == OSQP_DATA_VALIDATION_ERROR);
  data->P->n = tmp_int;

  // Setup solver with non-upper-triangular P
  P_tmp = (OSQPCscMatrix*) c_malloc(sizeof(OSQPCscMatrix));
  P_tmp->m = 2;
  P_tmp->n = 2;
  P_tmp->nz = -1;
  P_tmp->nzmax = 4;
  P_tmp->x = (OSQPFloat*) c_malloc(4 * sizeof(OSQPFloat));
  P_tmp->x[0] = 4.0;
  P_tmp->x[1] = 1.0;
  P_tmp->x[2] = 1.0;
  P_tmp->x[3] = 2.0;
  P_tmp->i = (OSQPInt*) c_malloc(4 * sizeof(OSQPInt));
  P_tmp->i[0] = 0;
  P_tmp->i[1] = 1;
  P_tmp->i[2] = 0;
  P_tmp->i[3] = 1;
  P_tmp->p = (OSQPInt*) c_malloc((2 + 1) * sizeof(OSQPInt));
  P_tmp->p[0] = 0;
  P_tmp->p[1] = 2;
  P_tmp->p[2] = 4;

  exitflag = osqp_setup(&tmpSolver, P_tmp, data->q,
                        data->A, data->l, data->u,
                        data->m, data->n, settings.get());
  solver.reset(tmpSolver);
  mu_assert("Basic QP test solve: Setup should result in error due to non-triu structure of P",
            exitflag == OSQP_DATA_VALIDATION_ERROR);

  // Setup solver with non-consistent bounds
  data->l[0] = data->u[0] + 1.0;
  exitflag = osqp_setup(&tmpSolver, data->P, data->q,
                        data->A, data->l, data->u,
                        data->m, data->n, settings.get());
  solver.reset(tmpSolver);
  mu_assert("Basic QP test solve: Setup should result in error due to non-consistent bounds",
            exitflag == OSQP_DATA_VALIDATION_ERROR);

  // Cleanup
  c_free(P_tmp->x);
  c_free(P_tmp->i);
  c_free(P_tmp->p);
  c_free(P_tmp);
}

TEST_CASE_METHOD(basic_qp_test_fixture, "Basic QP: Data update", "[solve][qp][data][update]")
{
  OSQPInt      exitflag;
  OSQPVectorf* q_new;
  OSQPVectorf* l_new;
  OSQPVectorf* u_new;

  // Define Solver settings as default
  settings->max_iter      = 200;
  settings->polishing     = 1;
  settings->scaling       = 0;
  settings->warm_starting = 0;

  // Setup solver
  exitflag = osqp_setup(&tmpSolver, data->P, data->q,
                        data->A, data->l, data->u,
                        data->m, data->n, settings.get());
  solver.reset(tmpSolver);

  // Setup correct
  mu_assert("Basic QP test update: Setup error!", exitflag == 0);


  // ====================================================================
  //  Update data
  // ====================================================================
  SECTION( "QP Updates: linear cost" ) {
    OSQPInt    retval   = OSQP_NO_ERROR;
    OSQPFloat* new_data = sols_data->q_new;

    OSQPVectorf_ptr new_vec{OSQPVectorf_new(new_data, data->n)};

    retval = osqp_update_data_vec(solver.get(), new_data, NULL, NULL);

    mu_assert("QP vector updates: Error in return flag updating linear cost",
              retval == OSQP_NO_ERROR);

    mu_assert("QP vector updates: Error in solver data after updating linear cost",
              OSQPVectorf_norm_inf_diff(solver->work->data->q, new_vec.get()) < TESTS_TOL);
  }

  SECTION( "QP Updates: lower bounds" ) {
    OSQPInt    retval   = OSQP_NO_ERROR;
    OSQPFloat* new_data = sols_data->l_new;

    OSQPVectorf_ptr new_vec{OSQPVectorf_new(new_data, data->m)};

    retval = osqp_update_data_vec(solver.get(), NULL, new_data, data->u);

    mu_assert("QP vector updates: Error in return flag updating lower bounds",
              retval == OSQP_NO_ERROR);

    mu_assert("QP vector updates: Error in solver data after updating lower bounds",
              OSQPVectorf_norm_inf_diff(solver->work->data->l, new_vec.get()) < TESTS_TOL);
  }

  SECTION( "QP Updates: upper bounds" ) {
    OSQPInt    retval   = OSQP_NO_ERROR;
    OSQPFloat* new_data = sols_data->u_new;

    OSQPVectorf_ptr new_vec{OSQPVectorf_new(new_data, data->m)};

    retval = osqp_update_data_vec(solver.get(), NULL, data->l, new_data);

    mu_assert("QP vector updates: Error in return flag updating upper bounds",
              retval == OSQP_NO_ERROR);

    mu_assert("QP vector updates: Error in solver data after updating upper bounds",
              OSQPVectorf_norm_inf_diff(solver->work->data->u, new_vec.get()) < TESTS_TOL);
  }
}


TEST_CASE_METHOD(basic_qp_test_fixture, "Basic QP: Data update validation", "[solve][qp][data][update]")
{
  OSQPInt      exitflag;
  OSQPVectorf* q_new;
  OSQPVectorf* l_new;
  OSQPVectorf* u_new;

  // Define Solver settings as default
  settings->max_iter      = 200;
  settings->polishing     = 1;
  settings->scaling       = 0;
  settings->warm_starting = 0;

  // Setup solver
  exitflag = osqp_setup(&tmpSolver, data->P, data->q,
                        data->A, data->l, data->u,
                        data->m, data->n, settings.get());
  solver.reset(tmpSolver);

  // Setup correct
  mu_assert("Basic QP test update: Setup error!", exitflag == 0);

  // ====================================================================
  //  Update data
  // ====================================================================
  SECTION( "QP Updates: Flipped upper and lower bounds" ) {
    OSQPFloat* new_l_data = sols_data->u_new;
    OSQPFloat* exp_l_data = data->l;
    OSQPFloat* new_u_data = sols_data->l_new;
    OSQPFloat* exp_u_data = data->u;

    OSQPVectorf_ptr exp_l_vec{OSQPVectorf_new(exp_l_data, data->m)};
    OSQPVectorf_ptr exp_u_vec{OSQPVectorf_new(exp_u_data, data->m)};

    OSQPInt retval = osqp_update_data_vec(solver.get(), NULL, new_l_data, new_u_data);

    mu_assert("QP vector updates: Error in return flag updating upper both bounds",
              retval == OSQP_DATA_VALIDATION_ERROR);

    mu_assert("QP vector updates: Error in solver upper bound data after updating both bounds",
              OSQPVectorf_norm_inf_diff(solver->work->data->u, exp_u_vec.get()) < TESTS_TOL);

    mu_assert("QP vector updates: Error in solver lower bound data after updating both bounds",
              OSQPVectorf_norm_inf_diff(solver->work->data->l, exp_l_vec.get()) < TESTS_TOL);
  }

  SECTION( "QP Updates: Write lower bound with incorrect data" ) {
    OSQPFloat* new_l_data = sols_data->u_new;
    OSQPFloat* exp_l_data = data->l;
    OSQPFloat* new_u_data = OSQP_NULL;
    OSQPFloat* exp_u_data = data->u;

    OSQPVectorf_ptr exp_l_vec{OSQPVectorf_new(exp_l_data, data->m)};
    OSQPVectorf_ptr exp_u_vec{OSQPVectorf_new(exp_u_data, data->m)};

    OSQPInt retval = osqp_update_data_vec(solver.get(), NULL, new_l_data, new_u_data);

    mu_assert("QP vector updates: Error in return flag updating upper both bounds",
              retval == OSQP_DATA_VALIDATION_ERROR);

    mu_assert("QP vector updates: Error in solver upper bound data after updating both bounds",
              OSQPVectorf_norm_inf_diff(solver->work->data->u, exp_u_vec.get()) < TESTS_TOL);

    mu_assert("QP vector updates: Error in solver lower bound data after updating both bounds",
              OSQPVectorf_norm_inf_diff(solver->work->data->l, exp_l_vec.get()) < TESTS_TOL);
  }

  SECTION( "QP Updates: Write upper bound with incorrect data" ) {
    OSQPFloat* new_l_data = OSQP_NULL;
    OSQPFloat* exp_l_data = data->l;
    OSQPFloat* new_u_data = sols_data->l_new;
    OSQPFloat* exp_u_data = data->u;

    OSQPVectorf_ptr exp_l_vec{OSQPVectorf_new(exp_l_data, data->m)};
    OSQPVectorf_ptr exp_u_vec{OSQPVectorf_new(exp_u_data, data->m)};

    OSQPInt retval = osqp_update_data_vec(solver.get(), NULL, new_l_data, new_u_data);

    mu_assert("QP vector updates: Error in return flag updating upper both bounds",
              retval == OSQP_DATA_VALIDATION_ERROR);

    mu_assert("QP vector updates: Error in solver upper bound data after updating both bounds",
              OSQPVectorf_norm_inf_diff(solver->work->data->u, exp_u_vec.get()) < TESTS_TOL);

    mu_assert("QP vector updates: Error in solver lower bound data after updating both bounds",
              OSQPVectorf_norm_inf_diff(solver->work->data->l, exp_l_vec.get()) < TESTS_TOL);
  }

  SECTION( "QP Updates: Correct data" ) {
    OSQPFloat* new_l_data = sols_data->l_new;
    OSQPFloat* exp_l_data = sols_data->l_new;
    OSQPFloat* new_u_data = sols_data->u_new;
    OSQPFloat* exp_u_data = sols_data->u_new;

    OSQPVectorf_ptr exp_l_vec{OSQPVectorf_new(exp_l_data, data->m)};
    OSQPVectorf_ptr exp_u_vec{OSQPVectorf_new(exp_u_data, data->m)};

    OSQPInt retval = osqp_update_data_vec(solver.get(), NULL, new_l_data, new_u_data);

    mu_assert("QP vector updates: Error in return flag updating upper both bounds",
              retval == OSQP_NO_ERROR);

    mu_assert("QP vector updates: Error in solver upper bound data after updating both bounds",
              OSQPVectorf_norm_inf_diff(solver->work->data->u, exp_u_vec.get()) < TESTS_TOL);

    mu_assert("QP vector updates: Error in solver lower bound data after updating both bounds",
              OSQPVectorf_norm_inf_diff(solver->work->data->l, exp_l_vec.get()) < TESTS_TOL);
  }
}

TEST_CASE_METHOD(basic_qp_test_fixture, "Basic QP: Termination", "[solve][qp]")
{
  OSQPInt exitflag;

  // Problem-specific settings
  osqp_set_default_settings(settings.get());
  settings->max_iter          = 400;
  settings->alpha             = 1.6;
  settings->polishing         = 0;
  settings->scaling           = 0;
  settings->verbose           = 1;
  settings->check_termination = 0;
  settings->warm_starting     = 0;

  /* Test all possible linear system solvers in this test case */
  settings->linsys_solver = GENERATE(filter(&isLinsysSupported, values({OSQP_DIRECT_SOLVER, OSQP_INDIRECT_SOLVER})));

  CAPTURE(settings->linsys_solver, settings->polishing);

  // Setup solver
  exitflag = osqp_setup(&tmpSolver, data->P, data->q,
                        data->A, data->l, data->u,
                        data->m, data->n, settings.get());
  solver.reset(tmpSolver);

  // Setup correct
  mu_assert("Basic QP test solve: Setup error!", exitflag == 0);

  // Solve Problem
  osqp_solve(solver.get());

  // Check if iter == max_iter
  mu_assert(
    "Basic QP test check termination: Error in number of iterations taken!",
    solver->info->iter == solver->settings->max_iter);

  // Compare solver statuses
  mu_assert("Basic QP test check termination: Error in solver status!",
            solver->info->status_val == sols_data->status_test);

  // Compare primal solutions
  mu_assert("Basic QP test check termination: Error in primal solution!",
            vec_norm_inf_diff(solver->solution->x, sols_data->x_test,
                              data->n) < TESTS_TOL);

  // Compare dual solutions
  // print_vec(work->solution->y, data->m, "y_sol");
  // print_vec(sols_data->y_test, data->m, "y_test");
  mu_assert("Basic QP test check termination: Error in dual solution!",
            vec_norm_inf_diff(solver->solution->y, sols_data->y_test,
                              data->m) < TESTS_TOL);

  // Compare objective values
  mu_assert("Basic QP test check termination: Error in objective value!",
            c_absval(solver->info->obj_val - sols_data->obj_value_test) <
            TESTS_TOL);
}

TEST_CASE_METHOD(basic_qp_test_fixture, "Basic QP: Update rho", "[update][qp]")
{
  // Exitflag
  OSQPInt exitflag;

  // rho to use
  OSQPFloat rho;

  /* Test all possible linear system solvers in this test case */
  osqp_linsys_solver_type linsys = GENERATE(filter(&isLinsysSupported, values({OSQP_DIRECT_SOLVER, OSQP_INDIRECT_SOLVER})));

  // Define number of iterations to compare
  OSQPInt n_iter_new_solver;
  OSQPInt n_iter_update_rho;

  // Define Solver settings as default
  rho = 0.7;
  osqp_set_default_settings(settings.get());
  settings->rho               = rho;
  settings->adaptive_rho      = OSQP_ADAPTIVE_RHO_UPDATE_DISABLED; // Disable adaptive rho for this test
  settings->eps_abs           = 5e-05;
  settings->eps_rel           = 5e-05;
  settings->check_termination = 1;
  settings->linsys_solver     = linsys;

  // Setup solver
  exitflag = osqp_setup(&tmpSolver, data->P, data->q,
                        data->A, data->l, data->u,
                        data->m, data->n, settings.get());
  solver.reset(tmpSolver);

  // Setup correct
  mu_assert("Basic QP test update rho: Setup error!", exitflag == 0);

  // Solve Problem
  osqp_solve(solver.get());

  // Store number of iterations
  n_iter_new_solver = solver->info->iter;

  // Compare solver statuses
  mu_assert("Update rho test solve: Error in solver status!",
            solver->info->status_val == sols_data->status_test);

  // Compare primal solutions
  mu_assert("Update rho test solve: Error in primal solution!",
            vec_norm_inf_diff(solver->solution->x, sols_data->x_test,
                              data->n)/vec_norm_inf(sols_data->x_test, data->n) < TESTS_TOL);

  // Compare dual solutions
  mu_assert("Update rho test solve: Error in dual solution!",
            vec_norm_inf_diff(solver->solution->y, sols_data->y_test,
                              data->m)/vec_norm_inf(sols_data->y_test, data->m) < TESTS_TOL);

  // Compare objective values
  mu_assert("Update rho test solve: Error in objective value!",
            c_absval(solver->info->obj_val - sols_data->obj_value_test) <
            TESTS_TOL);

  // Create new problem with different rho and update it
  osqp_set_default_settings(settings.get());
  settings->rho               = 0.1;
  settings->adaptive_rho      = OSQP_ADAPTIVE_RHO_UPDATE_DISABLED;
  settings->check_termination = 1;
  settings->eps_abs           = 5e-05;
  settings->eps_rel           = 5e-05;
  settings->linsys_solver     = linsys;

  // Setup solver
  solver.reset(nullptr);  // TODO (CUDA): Needed until CUDA supports multiple instances
  exitflag = osqp_setup(&tmpSolver, data->P, data->q,
                        data->A, data->l, data->u,
                        data->m, data->n, settings.get());
  solver.reset(tmpSolver);

  // Setup correct
  mu_assert("Basic QP test update rho: Setup error!", exitflag == 0);

  // Update rho
  exitflag = osqp_update_rho(solver.get(), rho);
  mu_assert("Basic QP test update rho: Error update rho!", exitflag == 0);

  // Solve Problem
  osqp_solve(solver.get());

  // Compare solver statuses
  mu_assert("Basic QP test update rho: Error in solver status!",
            solver->info->status_val == sols_data->status_test);

  // Compare primal solutions
  mu_assert("Basic QP test update rho: Error in primal solution!",
            vec_norm_inf_diff(solver->solution->x, sols_data->x_test,
                              data->n)/vec_norm_inf(sols_data->x_test, data->n) < TESTS_TOL);

  // Compare dual solutions
  mu_assert("Basic QP test update rho: Error in dual solution!",
            vec_norm_inf_diff(solver->solution->y, sols_data->y_test,
                              data->m)/vec_norm_inf(sols_data->y_test, data->m)< TESTS_TOL);

  // Compare objective values
  mu_assert("Basic QP test update rho: Error in objective value!",
            c_absval(solver->info->obj_val - sols_data->obj_value_test) <
            TESTS_TOL);

  // Get number of iterations
  n_iter_update_rho = solver->info->iter;

  // Assert same number of iterations
  mu_assert("Basic QP test update rho: Error in number of iterations!",
            n_iter_new_solver == n_iter_update_rho);
}

#ifdef OSQP_ENABLE_PROFILING
TEST_CASE_METHOD(basic_qp_test_fixture, "Basic QP: Time limit", "[solve][qp]")
{
  OSQPInt exitflag;

  // Define Solver settings as default
  osqp_set_default_settings(settings.get());
  settings->rho = 20;
  settings->adaptive_rho = OSQP_ADAPTIVE_RHO_UPDATE_DISABLED;

  // Check default time limit
  mu_assert("Basic QP test time limit: Default not correct",
            settings->time_limit == OSQP_TIME_LIMIT);

  // Setup solver
  exitflag = osqp_setup(&tmpSolver, data->P, data->q,
                        data->A, data->l, data->u,
                        data->m, data->n, settings.get());
  solver.reset(tmpSolver);

  // Setup correct
  mu_assert("Basic QP test time limit: Setup error!", exitflag == 0);

  // Solve Problem
  osqp_solve(solver.get());

  // Compare solver statuses
  mu_assert("Basic QP test time limit: Error in no time limit solver status!",
	    solver->info->status_val == sols_data->status_test);

  // Update time limit
# ifdef OSQP_ENABLE_PRINTING
  settings->time_limit = 1e-5;
  settings->eps_rel = 1e-9;
  settings->eps_abs = 1e-9;
# else
  // Not printing makes the code run a lot faster, so we need to make it work harder
  // to fail by time limit exceeded
  settings->time_limit = 1e-7;
  settings->eps_rel = 1e-12;
  settings->eps_abs = 1e-12;
# endif
  settings->max_iter = (OSQPInt)2e9;
  settings->check_termination = 0;
  osqp_update_settings(solver.get(), settings.get());

  // Solve Problem
  osqp_cold_start(solver.get());
  osqp_solve(solver.get());

  // Compare solver statuses
  mu_assert("Basic QP test time limit: Error in timed out solver status!",
	    solver->info->status_val == OSQP_TIME_LIMIT_REACHED);
}
#endif // OSQP_ENABLE_PROFILING


TEST_CASE_METHOD(basic_qp_test_fixture, "Basic QP: Warm start", "[solve][qp][warm-start]")
{
  OSQPInt exitflag;
  OSQPInt iter;

  // Cold started variables
  OSQPFloat x0[2] = { 0.0, 0.0, };
  OSQPFloat y0[4] = { 0.0, 0.0, 0.0, 0.0, };

  // Optimal solution
  OSQPFloat xopt[2] = { 0.3, 0.7, };
  OSQPFloat yopt[4] = {-2.9, 0.0, 0.2, 0.0, };

  // Setup problem-specific setting
  settings->check_termination = 1;
  settings->adaptive_rho = OSQP_ADAPTIVE_RHO_UPDATE_DISABLED;

  // Setup solver
  exitflag = osqp_setup(&tmpSolver, data->P, data->q,
                        data->A, data->l, data->u,
                        data->m, data->n, settings.get());
  solver.reset(tmpSolver);

  // Setup correct
  mu_assert("Basic QP test warm start: Setup error!", exitflag == 0);

  // Solve Problem initially
  osqp_solve(solver.get());
  iter = solver->info->iter;

  SECTION( "Cold start from original start point" ) {
    // Cold start and solve again
    osqp_warm_start(solver.get(), x0, y0);
    osqp_solve(solver.get());

    // Check if the number of iterations is the same
    mu_assert("Basic QP test warm start: Cold start error!", solver->info->iter == iter);
  }

  SECTION( "Warm start from solution" ) {
    // Warm start from the solution and solve again
    osqp_warm_start(solver.get(), xopt, OSQP_NULL);
    osqp_warm_start(solver.get(), OSQP_NULL, yopt);
    osqp_solve(solver.get());

    // Check that the number of iterations equals 1
    mu_assert("Basic QP test warm start: Warm start error!", solver->info->iter == 1);
  }
}

TEST_CASE_METHOD(OSQPTestFixture, "Basic QP: CSC matrix validation", "[setup][qp][validation][csc]")
{
  OSQPInt n = 2;
  OSQPInt m = 2;

  OSQPFloat q[2] = { -1.0, -1.0 };
  OSQPFloat l[2] = { -1.0, -1.0 };
  OSQPFloat u[2] = {  1.0,  1.0 };

  OSQPInt   A_p[3] = { 0, 2, 4 };
  OSQPInt   A_i[4] = { 0, 1, 0, 1 };
  OSQPFloat A_x[4] = { 1.0, 0.75, 0.5, 1.0 };

  OSQPInt   P_p[3] = { 0, 1, 3 };
  OSQPInt   P_i[3] = { 0, 0, 1 };
  OSQPFloat P_x[3] = { 2.0, 0.25, 3.0 };

  OSQPCscMatrix P;
  OSQPCscMatrix A;
  OSQPCscMatrix_set_data(&P, n, n, 3, P_x, P_i, P_p);
  OSQPCscMatrix_set_data(&A, m, n, 4, A_x, A_i, A_p);

  osqp_set_default_settings(settings.get());
  settings->device       = deviceNumber;
  settings->scaling      = 0;
  settings->adaptive_rho = OSQP_ADAPTIVE_RHO_UPDATE_DISABLED;
  settings->polishing    = 0;
  settings->verbose      = 0;
#ifdef OSQP_USE_FLOAT
  settings->eps_abs      = (OSQPFloat)1e-4;
  settings->eps_rel      = (OSQPFloat)1e-4;
#else
  settings->eps_abs      = 1e-8;
  settings->eps_rel      = 1e-8;
#endif
  settings->max_iter     = 4000;

  OSQPInt exitflag;
  tmpSolver = OSQP_NULL;

  SECTION( "Sorted upper-triangular P and A solve cleanly" ) {
    exitflag = osqp_setup(&tmpSolver, &P, q, &A, l, u, m, n, settings.get());
    solver.reset(tmpSolver);
    mu_assert("CSC validation: sorted P and A should succeed in setup",
              exitflag == OSQP_NO_ERROR);

    osqp_solve(solver.get());
    mu_assert("CSC validation: sorted strictly convex QP should solve",
              solver->info->status_val == OSQP_SOLVED);
  }

  SECTION( "Unsorted upper-triangular P is rejected" ) {
    OSQPInt   P_unsorted_i[3] = { 0, 1, 0 };
    OSQPFloat P_unsorted_x[3] = { 2.0, 3.0, 0.25 };
    OSQPCscMatrix P_unsorted;
    OSQPCscMatrix_set_data(&P_unsorted, n, n, 3, P_unsorted_x, P_unsorted_i, P_p);

    exitflag = osqp_setup(&tmpSolver, &P_unsorted, q, &A, l, u, m, n, settings.get());
    solver.reset(tmpSolver);
    mu_assert("CSC validation: unsorted P should fail data validation",
              exitflag == OSQP_DATA_VALIDATION_ERROR);
  }

  SECTION( "Duplicate off-diagonal row indices in P are rejected" ) {
    OSQPInt   P_dup_p[3] = { 0, 1, 4 };
    OSQPInt   P_dup_i[4] = { 0, 0, 0, 1 };
    OSQPFloat P_dup_x[4] = { 2.0, 0.125, 0.125, 3.0 };
    OSQPCscMatrix P_dup;
    OSQPCscMatrix_set_data(&P_dup, n, n, 4, P_dup_x, P_dup_i, P_dup_p);

    exitflag = osqp_setup(&tmpSolver, &P_dup, q, &A, l, u, m, n, settings.get());
    solver.reset(tmpSolver);
    mu_assert("CSC validation: duplicate entries in P should fail data validation",
              exitflag == OSQP_DATA_VALIDATION_ERROR);
  }

  SECTION( "Duplicate diagonal row indices in P are rejected" ) {
    OSQPInt   P_dup_i[3] = { 0, 1, 1 };
    OSQPFloat P_dup_x[3] = { 2.0, 1.5, 1.5 };
    OSQPCscMatrix P_dup;
    OSQPCscMatrix_set_data(&P_dup, n, n, 3, P_dup_x, P_dup_i, P_p);

    exitflag = osqp_setup(&tmpSolver, &P_dup, q, &A, l, u, m, n, settings.get());
    solver.reset(tmpSolver);
    mu_assert("CSC validation: duplicate diagonal in P should fail data validation",
              exitflag == OSQP_DATA_VALIDATION_ERROR);
  }

  SECTION( "Unsorted row indices in A are rejected" ) {
    OSQPInt   A_unsorted_i[4] = { 1, 0, 0, 1 };
    OSQPFloat A_unsorted_x[4] = { 0.75, 1.0, 0.5, 1.0 };
    OSQPCscMatrix A_unsorted;
    OSQPCscMatrix_set_data(&A_unsorted, m, n, 4, A_unsorted_x, A_unsorted_i, A_p);

    exitflag = osqp_setup(&tmpSolver, &P, q, &A_unsorted, l, u, m, n, settings.get());
    solver.reset(tmpSolver);
    mu_assert("CSC validation: unsorted A should fail data validation",
              exitflag == OSQP_DATA_VALIDATION_ERROR);
  }

  SECTION( "Duplicate row indices in A are rejected" ) {
    OSQPInt   A_dup_i[4] = { 0, 0, 0, 1 };
    OSQPFloat A_dup_x[4] = { 0.5, 0.5, 0.5, 1.0 };
    OSQPCscMatrix A_dup;
    OSQPCscMatrix_set_data(&A_dup, m, n, 4, A_dup_x, A_dup_i, A_p);

    exitflag = osqp_setup(&tmpSolver, &P, q, &A_dup, l, u, m, n, settings.get());
    solver.reset(tmpSolver);
    mu_assert("CSC validation: duplicate entries in A should fail data validation",
              exitflag == OSQP_DATA_VALIDATION_ERROR);
  }

  SECTION( "Out-of-bounds row indices in P and A are rejected" ) {
    OSQPInt P_neg_i[3] = { -1, 0, 1 };
    OSQPCscMatrix P_bad;
    OSQPCscMatrix_set_data(&P_bad, n, n, 3, P_x, P_neg_i, P_p);

    exitflag = osqp_setup(&tmpSolver, &P_bad, q, &A, l, u, m, n, settings.get());
    solver.reset(tmpSolver);
    mu_assert("CSC validation: negative row index in P should fail data validation",
              exitflag == OSQP_DATA_VALIDATION_ERROR);

    OSQPInt A_neg_i[4] = { -1, 1, 0, 1 };
    OSQPCscMatrix A_bad;
    OSQPCscMatrix_set_data(&A_bad, m, n, 4, A_x, A_neg_i, A_p);

    tmpSolver = OSQP_NULL;
    exitflag = osqp_setup(&tmpSolver, &P, q, &A_bad, l, u, m, n, settings.get());
    solver.reset(tmpSolver);
    mu_assert("CSC validation: negative row index in A should fail data validation",
              exitflag == OSQP_DATA_VALIDATION_ERROR);

    OSQPInt A_oob_i[4] = { 0, 2, 0, 1 };
    OSQPCscMatrix_set_data(&A_bad, m, n, 4, A_x, A_oob_i, A_p);

    tmpSolver = OSQP_NULL;
    exitflag = osqp_setup(&tmpSolver, &P, q, &A_bad, l, u, m, n, settings.get());
    solver.reset(tmpSolver);
    mu_assert("CSC validation: row index >= m in A should fail data validation",
              exitflag == OSQP_DATA_VALIDATION_ERROR);
  }

  SECTION( "Malformed column pointers and null buffers are rejected" ) {
    OSQPCscMatrix bad;

    // Null p array
    OSQPCscMatrix_set_data(&bad, n, n, 3, P_x, P_i, OSQP_NULL);
    exitflag = osqp_setup(&tmpSolver, &bad, q, &A, l, u, m, n, settings.get());
    solver.reset(tmpSolver);
    mu_assert("CSC validation: null P->p should fail data validation",
              exitflag == OSQP_DATA_VALIDATION_ERROR);

    OSQPCscMatrix_set_data(&bad, m, n, 4, A_x, A_i, OSQP_NULL);
    tmpSolver = OSQP_NULL;
    exitflag = osqp_setup(&tmpSolver, &P, q, &bad, l, u, m, n, settings.get());
    solver.reset(tmpSolver);
    mu_assert("CSC validation: null A->p should fail data validation",
              exitflag == OSQP_DATA_VALIDATION_ERROR);

    // Non-zero p[0]
    OSQPInt bad_p0[3] = { 1, 1, 3 };
    OSQPCscMatrix_set_data(&bad, n, n, 3, P_x, P_i, bad_p0);
    tmpSolver = OSQP_NULL;
    exitflag = osqp_setup(&tmpSolver, &bad, q, &A, l, u, m, n, settings.get());
    solver.reset(tmpSolver);
    mu_assert("CSC validation: P->p[0] != 0 should fail data validation",
              exitflag == OSQP_DATA_VALIDATION_ERROR);

    OSQPInt bad_Ap0[3] = { 1, 2, 4 };
    OSQPCscMatrix_set_data(&bad, m, n, 4, A_x, A_i, bad_Ap0);
    tmpSolver = OSQP_NULL;
    exitflag = osqp_setup(&tmpSolver, &P, q, &bad, l, u, m, n, settings.get());
    solver.reset(tmpSolver);
    mu_assert("CSC validation: A->p[0] != 0 should fail data validation",
              exitflag == OSQP_DATA_VALIDATION_ERROR);

    // Decreasing column pointers
    OSQPInt bad_dec_p[3] = { 0, 2, 1 };
    OSQPCscMatrix_set_data(&bad, n, n, 3, P_x, P_i, bad_dec_p);
    tmpSolver = OSQP_NULL;
    exitflag = osqp_setup(&tmpSolver, &bad, q, &A, l, u, m, n, settings.get());
    solver.reset(tmpSolver);
    mu_assert("CSC validation: decreasing P->p should fail data validation",
              exitflag == OSQP_DATA_VALIDATION_ERROR);

    OSQPCscMatrix_set_data(&bad, m, n, 4, A_x, A_i, bad_dec_p);
    tmpSolver = OSQP_NULL;
    exitflag = osqp_setup(&tmpSolver, &P, q, &bad, l, u, m, n, settings.get());
    solver.reset(tmpSolver);
    mu_assert("CSC validation: decreasing A->p should fail data validation",
              exitflag == OSQP_DATA_VALIDATION_ERROR);

    // Non-empty matrix with null i or x
    OSQPCscMatrix_set_data(&bad, n, n, 3, P_x, OSQP_NULL, P_p);
    tmpSolver = OSQP_NULL;
    exitflag = osqp_setup(&tmpSolver, &bad, q, &A, l, u, m, n, settings.get());
    solver.reset(tmpSolver);
    mu_assert("CSC validation: null P->i with nnz > 0 should fail data validation",
              exitflag == OSQP_DATA_VALIDATION_ERROR);

    OSQPCscMatrix_set_data(&bad, n, n, 3, OSQP_NULL, P_i, P_p);
    tmpSolver = OSQP_NULL;
    exitflag = osqp_setup(&tmpSolver, &bad, q, &A, l, u, m, n, settings.get());
    solver.reset(tmpSolver);
    mu_assert("CSC validation: null P->x with nnz > 0 should fail data validation",
              exitflag == OSQP_DATA_VALIDATION_ERROR);

    OSQPCscMatrix_set_data(&bad, m, n, 4, A_x, OSQP_NULL, A_p);
    tmpSolver = OSQP_NULL;
    exitflag = osqp_setup(&tmpSolver, &P, q, &bad, l, u, m, n, settings.get());
    solver.reset(tmpSolver);
    mu_assert("CSC validation: null A->i with nnz > 0 should fail data validation",
              exitflag == OSQP_DATA_VALIDATION_ERROR);

    OSQPCscMatrix_set_data(&bad, m, n, 4, OSQP_NULL, A_i, A_p);
    tmpSolver = OSQP_NULL;
    exitflag = osqp_setup(&tmpSolver, &P, q, &bad, l, u, m, n, settings.get());
    solver.reset(tmpSolver);
    mu_assert("CSC validation: null A->x with nnz > 0 should fail data validation",
              exitflag == OSQP_DATA_VALIDATION_ERROR);

    // nzmax smaller than p[n] (or negative) must be rejected before reading i
    OSQPInt   short_i[2] = { 0, 1 };
    OSQPFloat short_x[2] = { 1.0, 1.0 };
    OSQPCscMatrix_set_data(&bad, n, n, 2, short_x, short_i, P_p);
    tmpSolver = OSQP_NULL;
    exitflag = osqp_setup(&tmpSolver, &bad, q, &A, l, u, m, n, settings.get());
    solver.reset(tmpSolver);
    mu_assert("CSC validation: P->nzmax < P->p[n] should fail data validation",
              exitflag == OSQP_DATA_VALIDATION_ERROR);

    OSQPCscMatrix_set_data(&bad, m, n, -1, A_x, A_i, A_p);
    tmpSolver = OSQP_NULL;
    exitflag = osqp_setup(&tmpSolver, &P, q, &bad, l, u, m, n, settings.get());
    solver.reset(tmpSolver);
    mu_assert("CSC validation: negative A->nzmax should fail data validation",
              exitflag == OSQP_DATA_VALIDATION_ERROR);

    // Zero-nnz matrix with positive nzmax but null i/x must be rejected (MKL safety)
    OSQPInt zero_p[3] = { 0, 0, 0 };
    OSQPCscMatrix_set_data(&bad, m, n, 2, OSQP_NULL, OSQP_NULL, zero_p);
    tmpSolver = OSQP_NULL;
    exitflag = osqp_setup(&tmpSolver, &P, q, &bad, l, u, m, n, settings.get());
    solver.reset(tmpSolver);
    mu_assert("CSC validation: A->nzmax > 0 with null i/x should fail data validation",
              exitflag == OSQP_DATA_VALIDATION_ERROR);

    // Column claiming more entries than possible rows must be rejected before reading i past end
    OSQPInt bad_span_p[3] = { 0, 3, 3 };
    OSQPCscMatrix_set_data(&bad, m, n, 3, short_x, short_i, bad_span_p);
    tmpSolver = OSQP_NULL;
    exitflag = osqp_setup(&tmpSolver, &P, q, &bad, l, u, m, n, settings.get());
    solver.reset(tmpSolver);
    mu_assert("CSC validation: column span > m should fail before reading i",
              exitflag == OSQP_DATA_VALIDATION_ERROR);

    OSQPInt bad_triu_span_p[3] = { 0, 2, 2 };
    OSQPCscMatrix_set_data(&bad, n, n, 2, short_x, short_i, bad_triu_span_p);
    tmpSolver = OSQP_NULL;
    exitflag = osqp_setup(&tmpSolver, &bad, q, &A, l, u, m, n, settings.get());
    solver.reset(tmpSolver);
    mu_assert("CSC validation: upper-triangular column span > j + 1 should fail before reading i",
              exitflag == OSQP_DATA_VALIDATION_ERROR);
  }

  SECTION( "Empty zero-nnz CSC matrices with null i and x remain valid" ) {
    OSQPInt zero_p[3] = { 0, 0, 0 };
    OSQPCscMatrix P_zero;
    OSQPCscMatrix_set_data(&P_zero, n, n, 0, OSQP_NULL, OSQP_NULL, zero_p);

    exitflag = osqp_setup(&tmpSolver, &P_zero, q, &A, l, u, m, n, settings.get());
    solver.reset(tmpSolver);
    mu_assert("CSC validation: zero-nnz P with null i/x should succeed",
              exitflag == OSQP_NO_ERROR);

    // Free first solver before creating the next one (CUDA single-instance constraint)
    solver.reset(nullptr);

    OSQPCscMatrix A_empty;
    OSQPCscMatrix_set_data(&A_empty, 0, n, 0, OSQP_NULL, OSQP_NULL, zero_p);

    tmpSolver = OSQP_NULL;
    exitflag = osqp_setup(&tmpSolver, &P, q, &A_empty, OSQP_NULL, OSQP_NULL, 0, n, settings.get());
    solver.reset(tmpSolver);
    mu_assert("CSC validation: 0-row unconstrained A with null i/x should succeed",
              exitflag == OSQP_NO_ERROR);

    solver.reset(nullptr);

    // 0-row A claiming nnz > 0 must still be rejected
    OSQPInt   A_nonempty_p[3] = { 0, 1, 1 };
    OSQPInt   A_nonempty_i[1] = { 0 };
    OSQPFloat A_nonempty_x[1] = { 1.0 };
    OSQPCscMatrix A_bad_empty;
    OSQPCscMatrix_set_data(&A_bad_empty, 0, n, 1, A_nonempty_x, A_nonempty_i, A_nonempty_p);

    tmpSolver = OSQP_NULL;
    exitflag = osqp_setup(&tmpSolver, &P, q, &A_bad_empty, OSQP_NULL, OSQP_NULL, 0, n, settings.get());
    solver.reset(tmpSolver);
    mu_assert("CSC validation: 0-row A with nnz > 0 should fail data validation",
              exitflag == OSQP_DATA_VALIDATION_ERROR);
  }
}
