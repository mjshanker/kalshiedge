#!/usr/bin/env python3
"""Test script for edge calculator."""

from edge_calculator import calculate_edge, calculate_position_size


def test_edge_scenario(
    name: str,
    model_prob: float,
    kalshi_ask: float,
    kalshi_bid: float,
    expected_action: str,
    expected_edge_min: float,
    expected_edge_max: float,
) -> bool:
    """Run a single edge calculation test."""
    result = calculate_edge(model_prob, kalshi_ask, kalshi_bid)
    
    action_match = result["action"] == expected_action
    edge_in_range = expected_edge_min <= result["edge_pct"] <= expected_edge_max
    
    passed = action_match and edge_in_range
    status = "✓ PASS" if passed else "✗ FAIL"
    
    print(f"{status}: {name}")
    print(f"       Model: {model_prob*100:.0f}% | Ask: {kalshi_ask*100:.0f}¢ | Bid: {kalshi_bid*100:.0f}¢")
    print(f"       Expected: {expected_action}, edge {expected_edge_min:.1f}-{expected_edge_max:.1f}%")
    print(f"       Actual:   {result['action']}, edge {result['edge_pct']:.1f}%")
    if result["entry_price"]:
        print(f"       Entry: ${result['entry_price']:.2f}, EV: {result['expected_value']*100:.1f}%")
    print()
    
    return passed


def test_position_sizing():
    """Test Kelly criterion position sizing."""
    print("Position Sizing Tests:")
    print("-" * 40)
    
    # Test 1: Good edge
    result = calculate_position_size(
        edge=0.10,  # 10% edge
        entry_price=0.50,
        bankroll=1000,
        kelly_fraction=0.25,
        max_pct=0.05,
    )
    print(f"10% edge @ $0.50:")
    print(f"  Kelly suggests: {result['contracts']} contracts, ${result['dollars']}")
    print(f"  {result['pct_bankroll']}% of bankroll")
    
    # Test 2: Small edge
    result = calculate_position_size(
        edge=0.05,
        entry_price=0.60,
        bankroll=1000,
        kelly_fraction=0.25,
        max_pct=0.05,
    )
    print(f"5% edge @ $0.60:")
    print(f"  {result['contracts']} contracts, ${result['dollars']}")
    
    # Test 3: Large edge (should cap at max)
    result = calculate_position_size(
        edge=0.20,
        entry_price=0.40,
        bankroll=1000,
        kelly_fraction=0.25,
        max_pct=0.05,
    )
    print(f"20% edge @ $0.40 (should cap at 5%):")
    print(f"  {result['contracts']} contracts, ${result['dollars']}")
    print(f"  Capped at {result['pct_bankroll']}% of bankroll")
    
    # Test 4: No edge
    result = calculate_position_size(
        edge=-0.05,
        entry_price=0.50,
        bankroll=1000,
    )
    print(f"Negative edge (should be 0):")
    print(f"  {result['contracts']} contracts")
    
    print()
    return True


def main():
    print("=" * 60)
    print("Edge Calculator Tests")
    print("=" * 60)
    print()
    
    results = []
    
    # Test 1: Model 60%, Ask 50 → BUY_YES ~8.5%
    # Edge = 0.60 - 0.50 - 0.015 = 0.085 = 8.5%
    results.append(test_edge_scenario(
        name="Model bullish (60% vs 50¢ ask)",
        model_prob=0.60,
        kalshi_ask=0.50,
        kalshi_bid=0.48,
        expected_action="BUY_YES",
        expected_edge_min=8.0,
        expected_edge_max=9.0,
    ))
    
    # Test 2: Model 40%, Ask 50 → BUY_NO ~6.5%
    # NO edge = (1 - 0.40) - (1 - 0.48) - 0.015 = 0.60 - 0.52 - 0.015 = 0.065 = 6.5%
    results.append(test_edge_scenario(
        name="Model bearish (40% vs 50¢ ask)",
        model_prob=0.40,
        kalshi_ask=0.50,
        kalshi_bid=0.48,
        expected_action="BUY_NO",
        expected_edge_min=6.0,
        expected_edge_max=7.0,
    ))
    
    # Test 3: Model 52%, Ask 50 → NO_TRADE (edge < fee)
    # YES edge = 0.52 - 0.50 - 0.015 = 0.005 = 0.5%
    # NO edge = 0.48 - 0.52 - 0.015 = -0.055 = -5.5%
    results.append(test_edge_scenario(
        name="Model neutral (52% vs 50¢ ask)",
        model_prob=0.52,
        kalshi_ask=0.50,
        kalshi_bid=0.48,
        expected_action="NO_TRADE",
        expected_edge_min=-6.0,
        expected_edge_max=2.0,
    ))
    
    # Test 4: Strong edge - Model 75%, Ask 60 → BUY_YES ~13.5%
    # Edge = 0.75 - 0.60 - 0.015 = 0.135 = 13.5%
    results.append(test_edge_scenario(
        name="Strong bullish (75% vs 60¢ ask)",
        model_prob=0.75,
        kalshi_ask=0.60,
        kalshi_bid=0.58,
        expected_action="BUY_YES",
        expected_edge_min=13.0,
        expected_edge_max=14.0,
    ))
    
    # Test 5: Model 25%, Bid 33 → BUY_NO ~6.5%
    # NO edge = (1 - 0.25) - (1 - 0.33) - 0.015 = 0.75 - 0.67 - 0.015 = 0.065 = 6.5%
    results.append(test_edge_scenario(
        name="Underdog scenario (25% vs 35¢ ask)",
        model_prob=0.25,
        kalshi_ask=0.35,
        kalshi_bid=0.33,
        expected_action="BUY_NO",
        expected_edge_min=6.0,
        expected_edge_max=7.0,
    ))
    
    # Summary
    print("=" * 60)
    passed = sum(results)
    total = len(results)
    print(f"Edge Tests: {passed}/{total} passed")
    print("=" * 60)
    print()
    
    # Position sizing tests
    test_position_sizing()
    
    if passed == total:
        print("🎉 All edge calculation tests passed!")
        return True
    else:
        print(f"⚠️  {total - passed} test(s) failed")
        return False


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
