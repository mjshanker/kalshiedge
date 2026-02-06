#!/usr/bin/env python3
"""Sanity checks for CBB/March Madness model.

Run:
  python3 test_cbb.py

No pytest dependency.
"""

import math

from models.cbb_model import CBBTeamRatings, cbb_win_probability
from march_madness import tournament_win_probability


def between(x: float, lo: float, hi: float) -> bool:
    return lo <= x <= hi


def check(name: str, ok: bool, details: str = "") -> bool:
    print(("✓ PASS" if ok else "✗ FAIL") + f": {name}" + (f" | {details}" if details else ""))
    return ok


def main() -> int:
    results = []

    print("=" * 72)
    print("CBB / March Madness model sanity")
    print("=" * 72)

    # ------------------------------------------------------------------
    # Part 9: pregame probability criteria
    # ------------------------------------------------------------------
    elite = CBBTeamRatings(team="Elite", adj_em=25.0, adj_t=67.5)
    avg = CBBTeamRatings(team="Avg", adj_em=5.0, adj_t=67.5)
    p = cbb_win_probability(elite, avg)
    results.append(check("+25 vs +5 ~85%", between(p, 0.80, 0.90), f"got {p:.3f}"))

    a15 = CBBTeamRatings(team="A15", adj_em=15.0, adj_t=67.5)
    b10 = CBBTeamRatings(team="B10", adj_em=10.0, adj_t=67.5)
    p = cbb_win_probability(a15, b10)
    results.append(check("+15 vs +10 ~60%", between(p, 0.55, 0.65), f"got {p:.3f}"))

    a20 = CBBTeamRatings(team="A20", adj_em=20.0, adj_t=67.5)
    b18 = CBBTeamRatings(team="B18", adj_em=18.0, adj_t=67.5)
    p = cbb_win_probability(a20, b18)
    results.append(check("+20 vs +18 ~55%", between(p, 0.52, 0.58), f"got {p:.3f}"))

    eq1 = CBBTeamRatings(team="Eq1", adj_em=10.0, adj_t=67.5)
    eq2 = CBBTeamRatings(team="Eq2", adj_em=10.0, adj_t=67.5)
    p = cbb_win_probability(eq1, eq2)
    results.append(check("+10 vs +10 ~50%", between(p, 0.48, 0.52), f"got {p:.3f}"))

    # ------------------------------------------------------------------
    # Part 9: seed matchup ranges
    # ------------------------------------------------------------------
    # For these, we only validate *range* not exact, because underlying rating
    # gaps vary by season. We use synthetic ratings to hit reasonable values.

    s1 = CBBTeamRatings(team="#1", adj_em=40.0, adj_t=67.5)
    s16 = CBBTeamRatings(team="#16", adj_em=0.0, adj_t=67.5)
    p_1v16 = tournament_win_probability(s1, s16, 1, 16)
    results.append(check("1 vs 16 is 95-99%", between(p_1v16, 0.95, 0.99), f"got {p_1v16:.3f}"))

    s5 = CBBTeamRatings(team="#5", adj_em=22.0, adj_t=67.5)
    s12 = CBBTeamRatings(team="#12", adj_em=16.0, adj_t=67.5)
    p_5v12 = tournament_win_probability(s5, s12, 5, 12)
    results.append(check("5 vs 12 is 60-70%", between(p_5v12, 0.60, 0.70), f"got {p_5v12:.3f}"))

    s8 = CBBTeamRatings(team="#8", adj_em=18.0, adj_t=67.5)
    s9 = CBBTeamRatings(team="#9", adj_em=17.5, adj_t=67.5)
    p_8v9 = tournament_win_probability(s8, s9, 8, 9)
    results.append(check("8 vs 9 is 48-52%", between(p_8v9, 0.48, 0.52), f"got {p_8v9:.3f}"))

    # Basic symmetry check
    p_ab = cbb_win_probability(a15, b10)
    p_ba = cbb_win_probability(b10, a15)
    results.append(check("symmetry-ish p(a,b)+p(b,a)~1", math.isclose(p_ab + p_ba, 1.0, abs_tol=0.05), f"sum {p_ab+p_ba:.3f}"))

    passed = all(results)
    print("=" * 72)
    print("OVERALL: " + ("✓ PASS" if passed else "✗ FAIL"))
    print("=" * 72)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
