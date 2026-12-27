# C unittests

Run

```python
python generate_tests_data.py
```

to generate the tests data for each unit test.

# Documentation examples

The [examples workflow](../.github/workflows/doc-examples.yml) builds the C
library and the pinned Python binding from source. Run its build commands
from the repository root in a fresh Python environment on Linux with GCC
and GNU ld, setting `GITHUB_WORKSPACE=$PWD` and `RUNNER_TEMP=$(mktemp -d)`.
Then run:

```sh
python -m pip install 'docutils>=0.18' pytest
OSQP_ALGEBRA_BACKEND=builtin python -m pytest -v tests/docs
```

Installing a published OSQP wheel would test a different solver. The
`FETCHCONTENT_SOURCE_DIR_OSQP` override makes the binding compile this
checkout instead. To cover another example with two variables and three
constraints, add its page name and the expected problems in solve order to `CASES` in
[`test_examples.py`](docs/test_examples.py). The tests extract the actual
Python and C blocks and check each solve, including before updates.
