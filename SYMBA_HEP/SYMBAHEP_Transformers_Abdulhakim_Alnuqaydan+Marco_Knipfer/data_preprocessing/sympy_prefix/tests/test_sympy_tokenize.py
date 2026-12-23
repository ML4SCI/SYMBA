"""Regression tests for both copies of the symbolic tokenizer."""
import importlib.util
from pathlib import Path

import pytest
import sympy as sp

PREFIX = Path(__file__).resolve().parents[1]
HEP = PREFIX / "source" / "SympyPrefix.py"
REG = PREFIX.parents[3] / "SYMBA_REG" / "SYMBREG_GP_Aryamaan_Thakur" / "utils" / "sympy_prefix.py"


@pytest.fixture(params=[HEP, REG], ids=["hep", "reg"])
def tokenize(request):
    spec = importlib.util.spec_from_file_location("tokenizer", request.param)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.sympy_tokenize


def test_independent_calls(tokenize):
    x, y = sp.symbols("x y")
    first = tokenize(x)
    second = tokenize(y)
    assert first == [x]
    assert second == [y]
    assert first is not second


def test_recursive_and_explicit_accumulator(tokenize):
    x, y = sp.symbols("x y")
    expression = x + 2 * y
    expected = [sp.Add, x, sp.Mul, sp.Integer(2), y]
    assert tokenize(expression) == expected
    acc = ["existing"]
    assert tokenize(expression, acc) is acc
    assert acc == ["existing", *expected]
    empty = []
    assert tokenize(expression, empty) is empty
    assert empty == expected
