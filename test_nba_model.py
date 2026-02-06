#!/usr/bin/env python3
"""Test script for NBA win probability model."""

from models.nba_model import nba_win_probability, parse_game_clock


def test_scenario(
    name: str,
    score_diff: int,
    seconds_remaining: int,
    home: bool,
    expected: float,
    tolerance: float,
    has_possession: bool = False,
) -> bool:
    """Run a single test scenario."""
    actual = nba_win_probability(
        score_diff=score_diff,
        seconds_remaining=seconds_remaining,
        home=home,
        has_possession=has_possession,
    )
    
    lower = expected - tolerance
    upper = expected + tolerance
    passed = lower <= actual <= upper
    
    status = "✓ PASS" if passed else "✗ FAIL"
    
    print(f"{status}: {name}")
    print(f"       Expected: {expected*100:.0f}% ± {tolerance*100:.0f}%")
    print(f"       Actual:   {actual*100:.1f}%")
    if not passed:
        diff = (actual - expected) * 100
        print(f"       Off by:   {diff:+.1f}%")
    print()
    
    return passed


def main():
    print("=" * 60)
    print("NBA Win Probability Model Tests")
    print("=" * 60)
    print()
    
    results = []
    
    # Test 1: Tie game, start, home team ~53%
    results.append(test_scenario(
        name="Tie game, start, home team",
        score_diff=0,
        seconds_remaining=2880,  # Full game
        home=True,
        expected=0.53,
        tolerance=0.03,
    ))
    
    # Test 2: Tie game, halftime, home ~53%
    results.append(test_scenario(
        name="Tie game, halftime, home",
        score_diff=0,
        seconds_remaining=1440,  # 24 min left
        home=True,
        expected=0.53,
        tolerance=0.03,
    ))
    
    # Test 3: Home up 10, 2:00 left ~95%
    results.append(test_scenario(
        name="Home up 10, 2:00 left",
        score_diff=10,
        seconds_remaining=120,
        home=True,
        expected=0.95,
        tolerance=0.03,
    ))
    
    # Test 4: Home down 10, 2:00 left ~5%
    results.append(test_scenario(
        name="Home down 10, 2:00 left",
        score_diff=-10,
        seconds_remaining=120,
        home=True,
        expected=0.05,
        tolerance=0.03,
    ))
    
    # Test 5: Home up 5, halftime ~65%
    results.append(test_scenario(
        name="Home up 5, halftime",
        score_diff=5,
        seconds_remaining=1440,
        home=True,
        expected=0.65,
        tolerance=0.05,
    ))
    
    # Test 6: Home down 5, halftime ~35%
    results.append(test_scenario(
        name="Home down 5, halftime",
        score_diff=-5,
        seconds_remaining=1440,
        home=True,
        expected=0.35,
        tolerance=0.05,
    ))
    
    # Test 7: Home up 3, 0:30 left ~85%
    results.append(test_scenario(
        name="Home up 3, 0:30 left",
        score_diff=3,
        seconds_remaining=30,
        home=True,
        expected=0.85,
        tolerance=0.05,
    ))
    
    # Test 8: Home down 3, 0:30 left ~15%
    results.append(test_scenario(
        name="Home down 3, 0:30 left",
        score_diff=-3,
        seconds_remaining=30,
        home=True,
        expected=0.15,
        tolerance=0.05,
    ))
    
    # Test 9: Home up 1, 0:05 left, has ball ~92%
    results.append(test_scenario(
        name="Home up 1, 0:05 left, has ball",
        score_diff=1,
        seconds_remaining=5,
        home=True,
        has_possession=True,
        expected=0.92,
        tolerance=0.05,
    ))
    
    # Test 10: Blowout: up 25, Q3 ~99%
    results.append(test_scenario(
        name="Blowout: up 25, Q3",
        score_diff=25,
        seconds_remaining=12*60 + 6*60,  # Q3 with 6 min left = 18 min total
        home=True,
        expected=0.99,
        tolerance=0.01,
    ))
    
    # Summary
    print("=" * 60)
    passed = sum(results)
    total = len(results)
    print(f"Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed!")
    else:
        print(f"⚠️  {total - passed} test(s) failed")
    print("=" * 60)
    
    # Test edge cases
    print()
    print("Edge case tests:")
    
    # Zero time
    p = nba_win_probability(5, 0, home=True)
    print(f"  Up 5, time=0: {p*100:.1f}% (should be ~99%)")
    
    # Negative time (shouldn't happen)
    p = nba_win_probability(5, -10, home=True)
    print(f"  Up 5, time=-10: {p*100:.1f}% (should handle gracefully)")
    
    # Tie at end
    p = nba_win_probability(0, 0, home=True)
    print(f"  Tied, time=0: {p*100:.1f}% (should be ~50%, OT)")
    
    # Extreme blowout
    p = nba_win_probability(50, 600, home=True)
    print(f"  Up 50, 10 min left: {p*100:.1f}% (should be ~99%)")
    
    # Test parse_game_clock
    print()
    print("Game clock parsing tests:")
    for q, t in [("Q1", "10:00"), ("Q2", "6:30"), ("Q3", "0:45"), ("Q4", "2:00"), ("OT", "3:00")]:
        secs = parse_game_clock(q, t)
        print(f"  {q} {t} -> {secs} seconds remaining")
    
    return passed == total


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
