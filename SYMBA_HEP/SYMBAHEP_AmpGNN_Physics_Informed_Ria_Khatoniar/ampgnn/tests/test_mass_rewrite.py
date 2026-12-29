import pytest

from ampgnn.diagram_parser import BaseDiagram, External
from ampgnn.mass_rewrite import canonicalize_masses, decanonicalize_masses


def _sample_diagram() -> BaseDiagram:
    return BaseDiagram(
        vertices={},
        externals={
            1: External(x_id=1, particle="e", antiparticle=False, at_vertex=1),
            2: External(x_id=2, particle="mu", antiparticle=False, at_vertex=2),
            3: External(x_id=3, particle="e", antiparticle=True, at_vertex=1),
        },
        offshell_by_type={"A": [1]},
        internal_edges=[],
    )


def test_decanonicalize_masses_empty_slot_map_returns_expr_unchanged():
    assert decanonicalize_masses("s_12 + 1", {}) == "s_12 + 1"


def test_decanonicalize_masses_ignores_empty_slot_value():
    assert decanonicalize_masses("s_12 + 1", {"e": ""}) == "s_12 + 1"


def test_species_mode_round_trip_with_internal_and_fallback_masses():
    bd = _sample_diagram()
    expr = "2*m_e^2 + m_mu^2 - m_A^2 + m_tau^2 - s_12"

    rewritten, slot_map = canonicalize_masses(expr, bd, mode="species")

    assert slot_map == {"e": "M1", "mu": "M2", "A": "Mi1", "tau": "Mx1"}
    assert rewritten == "2*M1^2 + M2^2 - Mi1^2 + Mx1^2 - s_12"
    assert decanonicalize_masses(rewritten, slot_map) == expr


def test_leg_sets_mode_round_trip_with_internal_and_fallback_masses():
    bd = _sample_diagram()
    expr = "m_e^2 - m_mu^2 + m_A^2 + m_tau^2"

    rewritten, slot_map = canonicalize_masses(expr, bd, mode="leg_sets")

    assert slot_map == {"e": "MAC", "mu": "MB", "A": "MiA", "tau": "MxA"}
    assert rewritten == "MAC^2 - MB^2 + MiA^2 + MxA^2"
    assert decanonicalize_masses(rewritten, slot_map) == expr


def test_decanonicalize_masses_respects_word_boundaries_and_longest_slot_first():
    slot_map = {"e": "M1", "t": "M10", "A": "Mi1"}
    expr = "M1^2 + M10^2 + Mi1^2 + M1_extra"

    assert decanonicalize_masses(expr, slot_map) == "m_e^2 + m_t^2 + m_A^2 + M1_extra"


def test_canonicalize_masses_rejects_unknown_mode():
    with pytest.raises(ValueError, match="Unknown mass rewrite mode"):
        canonicalize_masses("m_e^2", _sample_diagram(), mode="invalid")  # type: ignore[arg-type]
