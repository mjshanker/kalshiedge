#!/usr/bin/env python3
"""Test script for NFL win probability model."""

from models.nfl_model import nfl_win_probability


def test_scenario(
    name: str,
    expected: float,
    tolerance: float,
    **kwargs,
) -> bool:
    """Run a single test scenario."""
    actual = nfl_win_probability(**kwargs)
    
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
    print("NFL Win Probability Model Tests")
    print("=" * 60)
    print()
    
    results = []
    
    # Test 1: Kickoff, home team, pick'em (spread 0) ~52%
    results.append(test_scenario(
        name="Kickoff, home team, pick'em (spread 0)",
        expected=0.52,
        tolerance=0.03,
        score_diff=0,
        seconds_remaining=3600,
        home=True,
        spread=0,
    ))
    
    # Test 2: Kickoff, home -7 favorite ~72%
    results.append(test_scenario(
        name="Kickoff, home -7 favorite",
        expected=0.72,
        tolerance=0.05,
        score_diff=0,
        seconds_remaining=3600,
        home=True,
        spread=-7,
    ))
    
    # Test 3: Halftime, tied, home +3 underdog ~45%
    results.append(test_scenario(
        name="Halftime, tied, home +3 underdog",
        expected=0.45,
        tolerance=0.05,
        score_diff=0,
        seconds_remaining=1800,
        home=True,
        spread=3,  # +3 = underdog
    ))
    
    # Test 4: Up 7, 2:00 left, opp has ball own 25, no timeouts ~92%
    # From perspective of team that's up 7
    results.append(test_scenario(
        name="Up 7, 2:00 left, opp has ball own 25, no TOs",
        expected=0.92,
        tolerance=0.05,
        score_diff=7,
        seconds_remaining=120,
        home=True,
        spread=0,
        down=1,
        distance=10,
        yard_line=25,  # Opponent has ball at their own 25 (far from scoring)
        home_timeouts=0,
        away_timeouts=0,
    ))
    
    # Test 5: Down 7, 2:00 left, have ball opp 40, 3 timeouts ~20%
    results.append(test_scenario(
        name="Down 7, 2:00 left, have ball opp 40, 3 TOs",
        expected=0.20,
        tolerance=0.05,
        score_diff=-7,
        seconds_remaining=120,
        home=True,
        spread=0,
        down=1,
        distance=10,
        yard_line=60,  # At opponent's 40 (60 yards from own end zone)
        home_timeouts=3,
        away_timeouts=0,
    ))
    
    # Test 6: Up 3, 0:30 left, opp ball opp 35, 1 timeout ~75%
    results.append(test_scenario(
        name="Up 3, 0:30 left, opp ball opp 35, 1 TO",
        expected=0.75,
        tolerance=0.10,
        score_diff=3,
        seconds_remaining=30,
        home=True,
        spread=0,
        down=1,
        distance=10,
        yard_line=35,  # Opponent at their 35 (65 yards to go)
        home_timeouts=1,
        away_timeouts=1,
    ))
    
    # Test 7: Down 14, halftime, home +7 underdog ~18%
    results.append(test_scenario(
        name="Down 14, halftime, home +7 underdog",
        expected=0.18,
        tolerance=0.05,
        score_diff=-14,
        seconds_remaining=1800,
        home=True,
        spread=7,  # +7 underdog
    ))
    
    # Test 8: 4th & goal from 2, down 4, 0:10 left ~45%
    # This is a high-variance situation
    results.append(test_scenario(
        name="4th & goal from 2, down 4, 0:10 left",
        expected=0.45,
        tolerance=0.10,
        score_diff=-4,
        seconds_remaining=10,
        home=True,
        spread=0,
        down=4,
        distance=2,
        yard_line=98,  # At opponent's 2
        home_timeouts=0,
        away_timeouts=0,
    ))
    
    # Summary
    print("=" * 60)
    passed = sum(results)
    total = len(results)
    print(f"Results: {passed}/{total} tests passed")
    
    if passed >= 7:
        print("🎉 Target met (7/8+)!")
    else:
        print(f"⚠️  Need {7 - passed} more test(s) to pass")
    print("=" * 60)
    
    # Edge case tests
    print()
    print("Edge case tests:")
    
    # Zero time, winning
    p = nfl_win_probability(7, 0, home=True)
    print(f"  Up 7, time=0: {p*100:.1f}% (should be ~99%)")
    
    # Zero time, tied
    p = nfl_win_probability(0, 0, home=True)
    print(f"  Tied, time=0: {p*100:.1f}% (should be ~50%, OT)")
    
    # Big underdog covers
    p = nfl_win_probability(0, 3600, home=True, spread=14)
    print(f"  Home +14 underdog at kickoff: {p*100:.1f}% (should be ~25%)")
    
    # Garbage time blowout
    p = nfl_win_probability(28, 900, home=True)
    print(f"  Up 28, Q4 start: {p*100:.1f}% (should be ~99%)")
    
    return passed >= 7


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
