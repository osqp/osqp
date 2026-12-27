"""Run the C and Python examples as written, including both solves of each update."""

import subprocess
from pathlib import Path

from docutils import nodes
from docutils.core import publish_doctree
import numpy as np
import osqp
import pytest


ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "docs" / "examples"
BUILD = ROOT / "build-docs"
# Allow for the examples' default absolute and relative tolerances (1e-3).
TOL = 3e-3

# Reference problems from the equations above the code, not from the running
# examples: an incorrect update can still produce a perfectly solvable QP.
INITIAL = dict(
    P=[[4, 1], [1, 2]], q=[1, 1], A=[[1, 1], [1, 0], [0, 1]],
    lower=[1, 0, 0], upper=[1, 0.7, 0.7], x=[0.3, 0.7], obj=1.88,
)
VECTORS = dict(
    INITIAL, q=[2, 3], lower=[2, -1, -1], upper=[2, 2.5, 2.5],
    x=[0.75, 1.25], obj=8.875,
)
MATRICES = dict(
    INITIAL, P=[[5, 1.5], [1.5, 1]], A=[[1.2, 1.1], [1.5, 0], [0, 0.8]],
    x=[1 / 32, 7 / 8], obj=2729 / 2048,
)
CASES = {
    "setup-and-solve": [INITIAL],
    "update-vectors": [INITIAL, VECTORS],
    "update-matrices": [INITIAL, MATRICES],
}


def example_code(path, language):
    document = publish_doctree(
        path.read_text(encoding="utf-8"),
        source_path=str(path),
        settings_overrides={
            "syntax_highlight": "none",
            "file_insertion_enabled": False,
            "raw_enabled": False,
            "halt_level": 2,
        },
    )
    blocks = [
        node.astext()
        for node in document.findall(nodes.literal_block)
        if {"code", language}.issubset(node["classes"])
    ]
    assert len(blocks) == 1, f"{path}: expected one {language} block, got {len(blocks)}"
    return blocks[0]


def check_results(results, problems):
    assert len(results) == len(problems), "unexpected number of solves"
    for (status, x, obj), problem in zip(results, problems):
        assert status == osqp.SolverStatus.OSQP_SOLVED
        np.testing.assert_allclose(x, problem["x"], atol=TOL, rtol=0)
        ax = problem["A"] @ x
        assert np.all(ax >= np.array(problem["lower"]) - TOL), ax
        assert np.all(ax <= np.array(problem["upper"]) + TOL), ax
        assert obj == pytest.approx(problem["obj"], rel=2e-3)
        value = 0.5 * x @ problem["P"] @ x + problem["q"] @ x
        assert obj == pytest.approx(value, abs=1e-7)


@pytest.mark.parametrize("name", CASES)
def test_python_example(name, monkeypatch):
    path = EXAMPLES / f"{name}.rst"
    results = []
    solve = osqp.OSQP.solve

    # The update examples overwrite res, so record the first solution now.
    def record_solve(*args, **kwargs):
        result = solve(*args, **kwargs)
        results.append((result.info.status_val, result.x.copy(), result.info.obj_val))
        return result

    monkeypatch.setattr(osqp.OSQP, "solve", record_solve)
    code = compile(example_code(path, "python"), f"{path}:python", "exec")
    exec(code, {"__name__": "__main__"})
    check_results(results, CASES[name])


@pytest.mark.parametrize("name", CASES)
def test_c_example(name, tmp_path):
    source = tmp_path / f"{name}.c"
    source.write_text(example_code(EXAMPLES / f"{name}.rst", "c") + "\n", encoding="utf-8")
    executable = tmp_path / name
    subprocess.run([
        "gcc", "-I", ROOT / "include/public", "-I", BUILD / "include/public",
        source, Path(__file__).with_name("record_solve.c"), BUILD / "out/libosqpstatic.a",
        "-Wl,--wrap=osqp_solve", "-lm", "-o", executable,
    ], check=True)
    output = subprocess.check_output([executable], text=True, timeout=30)
    results = []
    for line in output.splitlines():
        if line.startswith("RESULT "):
            _, status, x1, x2, obj = line.split()
            results.append((int(status), np.array([float(x1), float(x2)]), float(obj)))
    check_results(results, CASES[name])
