# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Tests that methods deriving a network keep its piecewise curves."""

from __future__ import annotations

import pandas as pd
import pytest

import pypsa

MARGINAL_COST = {0: 0, 0.5: 10, 1: 50}
LINK_MARGINAL_COST = {0: 0, 0.5: 1, 1: 2}
# 3 snapshots with 60 MW, for the generator (50 * 10 + 10 * 50) and the link
# (50 * 1 + 10 * 2). The backup at 200 per MWh stays off.
OBJECTIVE = 3 * (1000 + 70)
IDENTITY = pd.Series({"a": "a", "b": "b"})


def _network(prefix: str = "") -> pypsa.Network:
    """Two buses, a generator and a link with curves, and a costly backup."""
    n = pypsa.Network(snapshots=range(3))
    n.add("Carrier", [f"{prefix}gas", f"{prefix}oil"])
    n.add("Bus", [f"{prefix}a", f"{prefix}b"], x=[0, 1], y=[0, 1])
    n.add(
        "Generator",
        f"{prefix}g",
        bus=f"{prefix}a",
        carrier=f"{prefix}gas",
        p_nom=100,
        marginal_cost=MARGINAL_COST,
    )
    n.add(
        "Generator",
        f"{prefix}backup",
        bus=f"{prefix}b",
        carrier=f"{prefix}oil",
        p_nom=100,
        marginal_cost=200,
    )
    n.add(
        "Link",
        f"{prefix}link",
        bus0=f"{prefix}a",
        bus1=f"{prefix}b",
        p_nom=100,
        marginal_cost=LINK_MARGINAL_COST,
    )
    n.add("Load", f"{prefix}load", bus=f"{prefix}b", p_set=60)
    return n


def _curve(n: pypsa.Network, component: str, attr: str, name: str) -> dict:
    """Return the curve of one component as ``{x: y}``."""
    df = n.c[component].piecewise[attr][name].dropna()
    x_attr = df.columns.drop(attr)[0]
    return dict(zip(df[x_attr], df[attr], strict=True))


def _curve_names(n: pypsa.Network, component: str, attr: str) -> set:
    return set(n.c[component].piecewise[attr].columns.unique("name"))


def _objective(n: pypsa.Network) -> float:
    status, condition = n.optimize(solver_name="highs", log_to_console=False)
    assert (status, condition) == ("ok", "optimal")
    assert n.objective is not None
    return n.objective


@pytest.mark.parametrize(
    ("derive", "solve"),
    [
        pytest.param(lambda n: n.copy(snapshots=n.snapshots), True, id="snapshots"),
        pytest.param(
            lambda n: n.copy(investment_periods=[2020]), False, id="investment_periods"
        ),
        pytest.param(
            lambda n: n.copy(ignore_standard_types=True), True, id="standard_types"
        ),
        pytest.param(lambda n: n.slice_network(buses=["a", "b"]), True, id="slice"),
        pytest.param(lambda n: n[["a", "b"]], False, id="getitem"),
        pytest.param(
            lambda n: n.cluster.spatial.cluster_by_busmap(IDENTITY), True, id="cluster"
        ),
    ],
)
def test_derived_network_keeps_curves(derive, solve, request):
    n = _network()
    if "investment_periods" in request.node.callspec.id:
        n.set_investment_periods([2020, 2030])

    derived = derive(n)

    for component in ["Generator", "Link"]:
        pd.testing.assert_frame_equal(
            derived.c[component].piecewise["marginal_cost"],
            n.c[component].piecewise["marginal_cost"],
        )
    assert _curve(derived, "Generator", "marginal_cost", "g") == MARGINAL_COST
    if solve:
        assert _objective(derived) == pytest.approx(OBJECTIVE)


def test_partial_copy_keeps_curve_of_additional_port():
    n = _network()
    n.add("Bus", "heat")
    curve = {0: 0, 0.5: 0.4, 1: 0.3}
    n.add("Link", "chp", bus0="a", bus1="b", bus2="heat", p_nom=10, efficiency2=curve)

    derived = n.copy(snapshots=n.snapshots[:1])

    assert _curve(derived, "Link", "efficiency2", "chp") == curve


def test_slice_leaves_out_curves_of_dropped_components():
    n = _network()
    n.add("Generator", "g_b", bus="b", p_nom=1, marginal_cost={0: 0, 0.2: 3, 1: 4})

    derived = n[["b"]]

    assert _curve_names(derived, "Generator", "marginal_cost") == {"g_b"}
    assert _curve_names(derived, "Link", "marginal_cost") == set()


def test_slice_without_the_longest_curve_solves():
    n = _network()
    n.add("Bus", "c")
    longest = {0: 0, 0.2: 1, 0.4: 2, 0.6: 3, 1: 4}
    n.add("Generator", "g_c", bus="c", p_nom=1, marginal_cost=longest)

    derived = n[["a", "b"]]

    assert len(derived.c.generators.piecewise["marginal_cost"]) == len(MARGINAL_COST)
    assert _objective(derived) == pytest.approx(OBJECTIVE)


@pytest.mark.parametrize("with_time", [True, False])
def test_merge_keeps_curves_of_both_networks(with_time):
    n = _network()
    other = _network("other_")
    # Has more breakpoints than the other curves and is too costly to run
    other_curve = {0: 0, 0.25: 300, 0.5: 400, 1: 500}
    other.add("Generator", "extra", bus="other_a", p_nom=1, marginal_cost=other_curve)

    merged = n.merge(other, with_time=with_time)

    assert _curve(merged, "Generator", "marginal_cost", "g") == MARGINAL_COST
    assert _curve(merged, "Generator", "marginal_cost", "other_g") == MARGINAL_COST
    assert _curve(merged, "Generator", "marginal_cost", "extra") == other_curve
    assert _curve(merged, "Link", "marginal_cost", "link") == LINK_MARGINAL_COST
    assert _curve(merged, "Link", "marginal_cost", "other_link") == LINK_MARGINAL_COST
    if with_time:
        assert _objective(merged) == pytest.approx(2 * OBJECTIVE)


def test_merge_skips_curves_of_skipped_components():
    merged = _network().merge(_network("other_"), components_to_skip=["Generator"])

    assert _curve_names(merged, "Generator", "marginal_cost") == {"g"}
    assert _curve_names(merged, "Link", "marginal_cost") == {"link", "other_link"}


def test_merge_of_curves_into_stochastic_network_raises():
    n = pypsa.Network(snapshots=range(3))
    n.add("Bus", "z")
    n.set_scenarios({"low": 0.5, "high": 0.5})

    with pytest.raises(NotImplementedError, match="Generator has piecewise"):
        n.merge(_network(), inplace=True)
    assert n.c.buses.static.index.unique("name").tolist() == ["z"]

    merged = n.merge(_network(), components_to_skip=["Generator", "Link"])
    assert merged.c.buses.static.index.unique("name").tolist() == ["z", "a", "b"]


@pytest.mark.parametrize("via_component", [True, False])
def test_rename_moves_curve(via_component):
    n = _network()

    # "p_pu" is also the label of the curve's x-axis, which must not be renamed
    for old, new in [("g", "p_pu"), ("p_pu", "g2")]:
        if via_component:
            n.c.generators.rename_component_names(**{old: new})
        else:
            n.rename_component_names("Generator", **{old: new})

    assert _curve_names(n, "Generator", "marginal_cost") == {"g2"}
    assert _curve(n, "Generator", "marginal_cost", "g2") == MARGINAL_COST
    assert _objective(n) == pytest.approx(OBJECTIVE)

    n.add("Generator", "g", bus="a", p_nom=1, marginal_cost=5)
    assert _curve_names(n, "Generator", "marginal_cost") == {"g2"}


@pytest.mark.parametrize(
    "derive",
    [
        lambda n: n.copy(snapshots=n.snapshots),
        lambda n: n[["a", "b"]],
        lambda n: pypsa.Network(snapshots=n.snapshots).merge(n),
    ],
    ids=["copy", "slice", "merge"],
)
def test_derived_curves_are_independent(derive):
    n = _network()
    derived = derive(n)

    derived.c.generators.piecewise["marginal_cost"].iloc[:, :] = 7.0

    assert _curve(n, "Generator", "marginal_cost", "g") == MARGINAL_COST


def test_clustering_without_time_keeps_curves():
    clustered = _network().cluster.spatial.cluster_by_busmap(IDENTITY, with_time=False)

    assert _curve(clustered, "Generator", "marginal_cost", "g") == MARGINAL_COST
    assert _curve(clustered, "Link", "marginal_cost", "link") == LINK_MARGINAL_COST


@pytest.mark.parametrize("scale", [True, False])
def test_clustering_scales_link_capital_cost_curves_like_scalars(scale):
    n = _network()
    links = {"bus0": "a", "bus1": "b", "length": 50, "p_nom_extendable": True}
    n.add("Link", "scalar", capital_cost=10, **links)
    n.add("Link", "curve", capital_cost={0: 0, 40: 10, 100: 30}, **links)
    # The first is dropped by the clustering, the second has no length to scale by
    n.add("Bus", "a2", x=0, y=0)
    n.add("Link", "inside", bus0="a", bus1="a2", capital_cost={0: 0, 9: 1})
    n.add("Link", "no_length", bus0="a", bus1="b", capital_cost={0: 0, 9: 1})

    clustered = n.cluster.spatial.cluster_by_busmap(
        pd.Series({"a": "a", "a2": "a", "b": "b"}), scale_link_capital_costs=scale
    )

    factor = clustered.c.links.static.at["scalar", "capital_cost"] / 10
    # The buses are about 157 km apart
    assert factor == pytest.approx(157.2 / 50 if scale else 1, rel=1e-2)
    curve = _curve(clustered, "Link", "capital_cost", "curve")
    assert curve == pytest.approx({0: 0, 40: 10 * factor, 100: 30 * factor})
    assert _curve(clustered, "Link", "capital_cost", "no_length") == {0: 0, 9: 1}
    assert _curve_names(clustered, "Link", "capital_cost") == {"curve", "no_length"}
    assert _curve(clustered, "Link", "marginal_cost", "link") == LINK_MARGINAL_COST
    assert _curve(n, "Link", "capital_cost", "curve") == {0: 0, 40: 10, 100: 30}


@pytest.mark.parametrize(
    "selection",
    [
        {},
        {"aggregate_generators_carriers": ["gas"]},
        {
            "aggregate_generators_carriers": ["oil"],
            "aggregate_generators_buses": ["a"],
        },
    ],
    ids=["all", "carrier", "bus"],
)
def test_clustering_raises_for_aggregated_generator_with_curve(selection):
    with pytest.raises(NotImplementedError, match=r"Generator.*marginal_cost.*\['g'\]"):
        _network().cluster.spatial.cluster_by_busmap(
            IDENTITY, aggregate_generators_weighted=True, **selection
        )


def test_clustering_keeps_curve_of_generator_excluded_by_carrier():
    clustered = _network().cluster.spatial.cluster_by_busmap(
        IDENTITY,
        aggregate_generators_weighted=True,
        aggregate_generators_carriers=["oil"],
    )

    assert set(clustered.c.generators.static.index) == {"g", "b oil"}
    assert _curve(clustered, "Generator", "marginal_cost", "g") == MARGINAL_COST
    assert _objective(clustered) == pytest.approx(OBJECTIVE)


def test_clustering_raises_for_aggregated_one_port_with_curve():
    n = _network()
    n.add("Store", "plain", bus="a", e_nom=1)
    n.add("Store", "tank", bus="b", capital_cost={0: 0, 5: 2}, e_nom_extendable=True)

    with pytest.raises(NotImplementedError, match=r"Store.*capital_cost.*\['tank'\]"):
        n.cluster.spatial.cluster_by_busmap(IDENTITY, aggregate_one_ports=["Store"])


def test_clustering_raises_only_for_lines_between_clusters():
    n = _network()
    n.add("Bus", "c", x=2, y=2)
    n.add("Line", "ab", bus0="a", bus1="b", x=0.1, s_nom=10, length=1)
    n.add(
        "Line",
        "bc",
        bus0="b",
        bus1="c",
        x=0.1,
        length=1,
        s_nom_extendable=True,
        capital_cost={0: 0, 5: 2},
    )

    with pytest.raises(NotImplementedError, match=r"Line.*capital_cost.*\['bc'\]"):
        n.cluster.spatial.cluster_by_busmap(pd.Series({"a": "a", "b": "b", "c": "c"}))

    clustered = n.cluster.spatial.cluster_by_busmap(
        pd.Series({"a": "a", "b": "b", "c": "b"})
    )
    assert len(clustered.c.lines.static) == 1
    assert _curve_names(clustered, "Line", "capital_cost") == set()
