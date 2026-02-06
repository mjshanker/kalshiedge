#!/usr/bin/env python3
"""Test script for soccer model and ESPN integration."""

import asyncio
from models.soccer_model import soccer_win_probability
from espn_client import ESPNClient


def test_model_scenario(
    name: str,
    home_score: int,
    away_score: int,
    minute: int,
    expected_home: tuple,  # (min, max)
    expected_draw: tuple,  # (min, max)
    expected_away: tuple,  # (min, max)
    home_red_cards: int = 0,
    away_red_cards: int = 0,
) -> bool:
    """Test a single model scenario."""
    result = soccer_win_probability(
        home_score=home_score,
        away_score=away_score,
        minute=minute,
        home_red_cards=home_red_cards,
        away_red_cards=away_red_cards,
    )
    
    home_ok = expected_home[0] <= result["home_win"] <= expected_home[1]
    draw_ok = expected_draw[0] <= result["draw_win"] if "draw_win" in result else expected_draw[0] <= result["draw"] <= expected_draw[1]
    away_ok = expected_away[0] <= result["away_win"] <= expected_away[1]
    
    passed = home_ok and draw_ok and away_ok
    status = "✓ PASS" if passed else "✗ FAIL"
    
    print(f"{status}: {name}")
    print(f"       Score: {home_score}-{away_score}, Minute: {minute}")
    if home_red_cards or away_red_cards:
        print(f"       Red cards: Home {home_red_cards}, Away {away_red_cards}")
    print(f"       Expected: H {expected_home[0]*100:.0f}-{expected_home[1]*100:.0f}% | D {expected_draw[0]*100:.0f}-{expected_draw[1]*100:.0f}% | A {expected_away[0]*100:.0f}-{expected_away[1]*100:.0f}%")
    print(f"       Actual:   H {result['home_win']*100:.1f}% | D {result['draw']*100:.1f}% | A {result['away_win']*100:.1f}%")
    print()
    
    return passed


def test_model():
    """Test soccer model scenarios."""
    print("=" * 60)
    print("Soccer Model Tests")
    print("=" * 60)
    print()
    
    results = []
    
    # Test 1: 0-0, minute 0 → Home ~45%, Draw ~25%, Away ~30%
    results.append(test_model_scenario(
        name="0-0, kickoff",
        home_score=0, away_score=0, minute=0,
        expected_home=(0.40, 0.50),
        expected_draw=(0.22, 0.30),
        expected_away=(0.25, 0.35),
    ))
    
    # Test 2: 0-0, minute 45 (halftime) - draw becomes more likely
    results.append(test_model_scenario(
        name="0-0, halftime",
        home_score=0, away_score=0, minute=45,
        expected_home=(0.32, 0.42),
        expected_draw=(0.32, 0.45),
        expected_away=(0.22, 0.32),
    ))
    
    # Test 3: 1-0, minute 60 → Home dominant
    results.append(test_model_scenario(
        name="1-0, minute 60",
        home_score=1, away_score=0, minute=60,
        expected_home=(0.70, 0.85),
        expected_draw=(0.12, 0.22),
        expected_away=(0.02, 0.10),
    ))
    
    # Test 4: 0-1, minute 80 → Away strong
    results.append(test_model_scenario(
        name="0-1, minute 80",
        home_score=0, away_score=1, minute=80,
        expected_home=(0.01, 0.08),
        expected_draw=(0.10, 0.22),
        expected_away=(0.75, 0.90),
    ))
    
    # Test 5: 2-0, minute 70 → Home very strong
    results.append(test_model_scenario(
        name="2-0, minute 70",
        home_score=2, away_score=0, minute=70,
        expected_home=(0.93, 0.99),
        expected_draw=(0.01, 0.05),
        expected_away=(0.00, 0.02),
    ))
    
    # Test 6: 1-1, minute 85 → Draw heavy
    results.append(test_model_scenario(
        name="1-1, minute 85",
        home_score=1, away_score=1, minute=85,
        expected_home=(0.08, 0.18),
        expected_draw=(0.68, 0.82),
        expected_away=(0.08, 0.18),
    ))
    
    # Test 7: Red card - 0-0, min 30, away has red
    results.append(test_model_scenario(
        name="0-0, min 30, away red card",
        home_score=0, away_score=0, minute=30,
        away_red_cards=1,
        expected_home=(0.48, 0.60),  # Should be higher than normal
        expected_draw=(0.22, 0.35),
        expected_away=(0.12, 0.22),  # Should be lower
    ))
    
    # Summary
    print("=" * 60)
    passed = sum(results)
    total = len(results)
    print(f"Model Tests: {passed}/{total} passed")
    print("=" * 60)
    
    return passed >= 6  # Target: 6/7+


async def test_espn_soccer():
    """Test ESPN soccer data fetching."""
    print()
    print("=" * 60)
    print("ESPN Soccer API Test")
    print("=" * 60)
    print()
    
    client = ESPNClient()
    
    # Test fetching from each league
    leagues = ["epl", "laliga", "bundesliga", "seriea", "ucl"]
    
    for league in leagues:
        games = await client.fetch_live_soccer_games([league])
        print(f"{league.upper()}: {len(games)} live games")
        for game in games[:2]:  # Show max 2 per league
            print(f"  {game['away_team']} @ {game['home_team']}: {game['away_score']}-{game['home_score']} ({game['minute']}')")
    
    # Fetch all
    all_games = await client.fetch_live_soccer_games()
    print(f"\nTotal live soccer games: {len(all_games)}")
    
    return True


async def test_kalshi_soccer():
    """Check if Kalshi has soccer markets."""
    print()
    print("=" * 60)
    print("Kalshi Soccer Markets Check")
    print("=" * 60)
    print()
    
    from kalshi_client import KalshiClient
    
    client = KalshiClient()
    
    # Check for soccer-related series
    import aiohttp
    
    url = "https://api.elections.kalshi.com/trade-api/v2/series"
    
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(url) as response:
                if response.status == 200:
                    data = await response.json()
                    soccer_series = []
                    for s in data.get("series", []):
                        ticker = s.get("ticker", "").lower()
                        title = s.get("title", "").lower()
                        if any(kw in ticker or kw in title for kw in ["soccer", "football", "epl", "premier", "champions", "uefa", "laliga", "bundesliga"]):
                            soccer_series.append(s)
                    
                    if soccer_series:
                        print(f"Found {len(soccer_series)} soccer-related series:")
                        for s in soccer_series[:10]:
                            print(f"  {s.get('ticker')} | {s.get('title')}")
                    else:
                        print("No soccer markets found on Kalshi.")
                        print("(This is expected - Kalshi focuses on US sports and events)")
                    
                    return True
    except Exception as e:
        print(f"Error checking Kalshi: {e}")
        return False


def main():
    """Run all soccer tests."""
    # Model tests (synchronous)
    model_ok = test_model()
    
    # ESPN and Kalshi tests (async)
    async def async_tests():
        await test_espn_soccer()
        await test_kalshi_soccer()
    
    asyncio.run(async_tests())
    
    print()
    print("=" * 60)
    if model_ok:
        print("🎉 Soccer model tests passed!")
    else:
        print("⚠️ Some model tests failed")
    print("=" * 60)
    
    return model_ok


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
