#!/usr/bin/env python3
"""Test script for Telegram alerter.

This script tests the alert formatting and optionally sends a test message.
When running under Clawdbot, alerts are sent via the agent's message tool.
"""

from alerter import format_alert_message, should_send_alert, print_alert


def test_formatting():
    """Test alert message formatting."""
    print("=" * 60)
    print("Alert Formatting Test")
    print("=" * 60)
    print()
    
    # Test NBA alert
    message = format_alert_message(
        sport="NBA",
        matchup="Lakers vs Celtics",
        model_prob=0.65,
        market_price=0.52,
        edge_pct=11.5,
        action="BUY_YES",
        contracts=25,
        dollars=13.00,
        game_state="Q3 4:32 | 78-81 | Lakers ball",
        ev_pct=22.1,
    )
    print("NBA Alert:")
    print("-" * 40)
    print(message)
    print()
    
    # Test NFL alert
    message = format_alert_message(
        sport="NFL",
        matchup="Chiefs vs Eagles",
        model_prob=0.72,
        market_price=0.58,
        edge_pct=12.5,
        action="BUY_YES",
        contracts=18,
        dollars=10.44,
        game_state="Q2 8:32 | 14-10 | 2nd & 7 at KC 35",
        ev_pct=19.8,
    )
    print("NFL Alert:")
    print("-" * 40)
    print(message)
    print()
    
    return True


def test_cooldown():
    """Test alert deduplication."""
    print("=" * 60)
    print("Alert Cooldown Test")
    print("=" * 60)
    print()
    
    market_id = "TEST-MARKET-123"
    action = "BUY_YES"
    
    # First alert should send
    first = should_send_alert(market_id, action, cooldown_seconds=5)
    print(f"First alert: {'SEND' if first else 'SKIP'} (expected: SEND)")
    
    # Immediate repeat should skip
    second = should_send_alert(market_id, action, cooldown_seconds=5)
    print(f"Immediate repeat: {'SEND' if second else 'SKIP'} (expected: SKIP)")
    
    # Different action should send
    third = should_send_alert(market_id, "BUY_NO", cooldown_seconds=5)
    print(f"Different action: {'SEND' if third else 'SKIP'} (expected: SEND)")
    
    print()
    passed = first and not second and third
    print(f"Cooldown test: {'✓ PASS' if passed else '✗ FAIL'}")
    print()
    
    return passed


def test_print_alert():
    """Test console alert printing."""
    print("=" * 60)
    print("Console Alert Test")
    print("=" * 60)
    
    print_alert(
        sport="NBA",
        matchup="Heat vs Bucks",
        model_prob=0.58,
        market_price=0.48,
        edge_pct=8.5,
        action="BUY_YES",
        contracts=15,
        dollars=7.20,
        game_state="Q4 2:15 | 102-98",
        ev_pct=16.2,
    )
    
    return True


def main():
    """Run all alert tests."""
    results = []
    
    results.append(test_formatting())
    results.append(test_cooldown())
    results.append(test_print_alert())
    
    print("=" * 60)
    passed = sum(results)
    total = len(results)
    print(f"Alert Tests: {passed}/{total} passed")
    
    if passed == total:
        print("🎉 All alert tests passed!")
        print()
        print("To send a live test alert, run this script under Clawdbot")
        print("or set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID environment variables.")
    print("=" * 60)
    
    return passed == total


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
