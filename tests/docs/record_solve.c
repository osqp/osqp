/* GNU ld --wrap lets us observe each solve before the example updates or
 * cleans up the solver, without rewriting the example or parsing its log. */
#include <stdio.h>
#include "osqp.h"

OSQPInt __real_osqp_solve(OSQPSolver *solver);

OSQPInt __wrap_osqp_solve(OSQPSolver *solver) {
    OSQPInt error = __real_osqp_solve(solver);
    OSQPInt m, n;
    if (error) return error;

    osqp_get_dimensions(solver, &m, &n);
    if (n != 2 || m != 3 || !solver->solution || !solver->solution->x) return 1;

    printf("RESULT %d %.17g %.17g %.17g\n", (int)solver->info->status_val,
           solver->solution->x[0], solver->solution->x[1], solver->info->obj_val);
    return 0;
}
