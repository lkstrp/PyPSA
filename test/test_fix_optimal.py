# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Tests that `fix_optimal_*` and `*_nom_set` only touch optimised assets."""

import pandas as pd
import pytest

import pypsa


@pytest.fixture
def partially_solved():
    n = pypsa.Network()
    n.set_snapshots(range(4))
    n.add("Bus", "b")
    n.add("Load", "d", bus="b", p_set=pd.Series([10, 20, 30, 40.0]))
    n.add(
        "Generator",
        "g",
        bus="b",
        p_nom_extendable=True,
        capital_cost=1,
        marginal_cost=1,
    )
    n.add(
        "Generator",
        "future",
        bus="b",
        p_nom_extendable=True,
        capital_cost=1,
        active=False,
    )
    n.optimize(n.snapshots[:2])
    return n


def test_fix_optimal_dispatch_keeps_loads_and_unsolved_snapshots(partially_solved):
    n = partially_solved
    n.optimize.fix_optimal_dispatch()

    assert n.c.loads.dynamic.p_set["d"].tolist() == [10, 20, 30, 40]
    p_set = n.c.generators.dynamic.p_set
    p = n.c.generators.dynamic.p
    assert p_set is not p
    pd.testing.assert_series_equal(
        p_set["g"].iloc[:2], p["g"].iloc[:2], check_names=False
    )


def test_fix_optimal_capacities_keeps_inactive_assets_extendable(partially_solved):
    n = partially_solved
    n.optimize.fix_optimal_capacities()

    assert n.c.generators.static.p_nom_extendable.to_dict() == {
        "g": False,
        "future": True,
    }


def test_p_nom_set_skips_inactive_assets():
    n = pypsa.Network()
    n.set_snapshots(range(2))
    n.add("Bus", "b")
    n.add("Load", "d", bus="b", p_set=1.0)
    n.add("Generator", "g", bus="b", p_nom=10, marginal_cost=1)
    n.add(
        "Generator",
        "x",
        bus="b",
        p_nom_extendable=True,
        capital_cost=1,
        active=False,
        p_nom_set=5,
    )
    status, _ = n.optimize()
    assert status == "ok"


def test_p_nom_set_skips_non_extendable_assets():
    n = pypsa.Network()
    n.set_snapshots(range(2))
    n.add("Bus", "b")
    n.add("Load", "d", bus="b", p_set=1.0)
    n.add("Generator", "g", bus="b", p_nom=10, marginal_cost=1, p_nom_set=5)
    n.add(
        "Generator",
        "e",
        bus="b",
        p_nom_extendable=True,
        capital_cost=1,
        marginal_cost=2,
    )
    status, _ = n.optimize()
    assert status == "ok"
    assert n.c.generators.static.p_nom_opt["g"] == 10


def test_fix_optimal_dispatch_covers_all_solved_windows(partially_solved):
    n = partially_solved
    n.optimize(n.snapshots[2:])
    n.optimize.fix_optimal_dispatch()

    p = n.c.generators.dynamic.p
    pd.testing.assert_series_equal(
        n.c.generators.dynamic.p_set["g"], p["g"], check_names=False
    )


def test_fix_optimal_dispatch_after_rolling_horizon():
    n = pypsa.Network()
    n.set_snapshots(range(4))
    n.add("Bus", "b")
    n.add("Load", "d", bus="b", p_set=pd.Series([10, 20, 30, 40.0]))
    n.add("Generator", "g", bus="b", p_nom=100, marginal_cost=1)
    n.optimize.optimize_with_rolling_horizon(horizon=2, overlap=0)
    n.optimize.fix_optimal_dispatch()

    assert n.c.generators.dynamic.p_set["g"].tolist() == [10, 20, 30, 40]


def test_fix_optimal_dispatch_keeps_p_set_of_inactive_assets(partially_solved):
    n = partially_solved
    n.c.generators.dynamic.p_set["future"] = [5.0, 6.0, 7.0, 8.0]
    n.optimize.fix_optimal_dispatch()

    assert n.c.generators.dynamic.p_set["future"].tolist() == [5, 6, 7, 8]
