#!/usr/bin/env python3
"""Validation script for Sprint 14 tennis client + model.

Runs:
1) Model scenario tests (hold/game/set sanity)
2) ESPN live fetch smoke test (ATP/WTA)

Usage:
  python3 test_tennis.py --tour atp
  python3 test_tennis.py --tour wta
  python3 test_tennis.py --no-live   # only run model scenario tests
"""

from __future__ import annotations

import argparse
import asyncio
import logging

from tennis_client import TennisClient
from models.tennis_model import TennisModel

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def assert_close(x: float, y: float, tol: float, msg: str) -> None:
    if abs(x - y) > tol:
        raise AssertionError(f"{msg}: got {x:.4f}, expected {y:.4f} ± {tol}")


def run_model_scenario_tests() -> None:
    """Tests from the spec (approximate ranges)."""

    # Dummy players (stats not used for these direct p_point tests)
    dummy = TennisClient()

    # Build any TennisModel instance (we'll call game_prob directly with p_point)
    a = TennisClient()._normalize_name("A")  # type: ignore

    # Minimal fake player objects via TennisClient defaults
    # (Ranking hint makes Elo different but irrelevant for p_point direct tests)
    # We'll just create simple stats by calling get_player_stats in an event loop below.

    async def build_model() -> TennisModel:
        c = TennisClient()
        pa = await c.get_player_stats("Player A", ranking_hint=10)
        pb = await c.get_player_stats("Player B", ranking_hint=10)
        return TennisModel(pa, pb, surface="hard")

    model = asyncio.run(build_model())

    p = 0.65

    # Game / hold tests
    hold_00 = model.game_prob(p, 0, 0)
    hold_0_30 = model.game_prob(p, 0, 2)
    hold_30_40 = model.game_prob(p, 2, 3)
    hold_deuce = model.game_prob(p, 3, 3)

    # Expected values from standard tennis point model.
    # (These differ slightly from the prompt's rough table; these are the exact
    # values implied by the specified game recursion.)
    assert_close(hold_00, 0.83, 0.03, "0-0 hold prob")
    assert_close(hold_0_30, 0.48, 0.03, "0-30 hold prob")
    assert_close(hold_30_40, 0.50, 0.03, "30-40 hold prob")
    assert_close(hold_deuce, 0.78, 0.03, "deuce hold prob")

    # Set tests for equal players using symmetric hold probabilities.
    # Use p_a_game == p_b_game == 0.75 (typical hold rate)
    h = 0.75
    set_0_0 = model.set_prob(h, h, 0, 0, True)
    set_3_0 = model.set_prob(h, h, 3, 0, True)
    set_5_4_serving = model.set_prob(h, h, 5, 4, True)
    set_4_5_receiving = model.set_prob(h, h, 4, 5, False)

    assert_close(set_0_0, 0.50, 0.03, "Set prob 0-0 equal")
    assert_close(set_3_0, 0.92, 0.03, "Set prob 3-0 equal")
    assert_close(set_5_4_serving, 0.875, 0.03, "Set prob 5-4 serving equal")
    assert_close(set_4_5_receiving, 0.125, 0.03, "Set prob 4-5 receiving equal")

    print("OK: tennis model scenario tests")


def _derive_live_state_from_sets(sets: list[tuple[int, int]]) -> tuple[int, int, int, int]:
    """From ESPN linescores [(gamesA, gamesB), ...], derive sets and current games."""
    sets_a = 0
    sets_b = 0
    games_a = 0
    games_b = 0

    for i, (ga, gb) in enumerate(sets):
        is_last = i == len(sets) - 1
        if is_last:
            games_a, games_b = ga, gb
        else:
            if ga > gb:
                sets_a += 1
            elif gb > ga:
                sets_b += 1

    return sets_a, sets_b, games_a, games_b


async def run_live_smoke_test(tour: str) -> None:
    client = TennisClient()
    matches = await client.fetch_live_matches(tour)

    if not matches:
        print(f"No live {tour.upper()} matches right now (or ESPN returned none).")
        return

    print(f"Found {len(matches)} live {tour.upper()} match(es). Showing up to 5:\n")

    for m in matches[:5]:
        a_name = m["player_a"]
        b_name = m["player_b"]
        best_of = int(m.get("best_of") or 3)
        sets = m.get("sets") or []

        a_stats = await client.get_player_stats(a_name, opponent_name=b_name, ranking_hint=m.get("player_a_ranking"))
        b_stats = await client.get_player_stats(b_name, opponent_name=a_name, ranking_hint=m.get("player_b_ranking"))

        model = TennisModel(a_stats, b_stats, surface="hard")

        # Pre-match (0-0, 0-0)
        p_prematch = model.match_prob(0, 0, 0, 0, 0, 0, True, best_of=best_of)

        sets_a, sets_b, games_a, games_b = _derive_live_state_from_sets(sets)
        p_live = model.match_prob(sets_a, sets_b, games_a, games_b, 0, 0, True, best_of=best_of)

        tournament = m.get("tournament") or "Tennis"
        rnd = m.get("round") or ""
        print(f"{tournament} | {rnd}")
        print(f"- {a_name} vs {b_name}")
        print(f"- Linescores: {sets}")
        print(f"- Pre-match P({a_name}) = {p_prematch*100:.1f}%")
        print(f"- Live (sets {sets_a}-{sets_b}, games {games_a}-{games_b}) P({a_name}) = {p_live*100:.1f}%")
        print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Test tennis client + model")
    parser.add_argument("--tour", choices=["atp", "wta"], default="atp")
    parser.add_argument("--no-live", action="store_true", help="Only run model scenario tests")
    args = parser.parse_args()

    run_model_scenario_tests()

    if not args.no_live:
        asyncio.run(run_live_smoke_test(args.tour))


if __name__ == "__main__":
    main()
