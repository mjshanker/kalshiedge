"""UFC model sanity checks (UPDATED SPRINT 13 spec)."""

from ufc_client import FighterStats
from models.ufc_model import ufc_win_probability


def _base(name: str, *, age: int = 30, reach: int = 70) -> FighterStats:
    return FighterStats(
        name=name,
        record="10-2-0",
        wins=10,
        losses=2,
        ko_wins=3,
        sub_wins=2,
        dec_wins=5,
        sig_strikes_landed_pm=4.0,
        sig_strikes_absorbed_pm=3.5,
        sig_strike_accuracy=0.50,
        sig_strike_defense=0.55,
        takedown_avg=2.0,
        takedown_accuracy=0.40,
        takedown_defense=0.60,
        submission_avg=0.5,
        reach_inches=reach,
        height_inches=70,
        age=age,
        last_5_results=["W", "W", "W", "W", "W"],
        avg_fight_time=12.0,
    )


def test_close_ranked_matchup():
    a = _base("A")
    b = _base("B")
    p = ufc_win_probability(a, b)
    assert 0.45 <= p <= 0.55


def test_reach_advantage_plus_5():
    a = _base("A", reach=75)
    b = _base("B", reach=70)
    p = ufc_win_probability(a, b)
    assert 0.58 <= p <= 0.62  # +8-12% absolute


def test_age_38_vs_28():
    older = _base("Old", age=38)
    prime = _base("Prime", age=28)
    p_old = ufc_win_probability(older, prime)
    assert 0.35 <= p_old <= 0.42  # -10-15% absolute from 50/50 baseline


def test_champion_vs_unranked_proxy():
    champ = _base("Champ", reach=74, age=30)
    champ.last_5_results = ["W", "W", "W", "W", "W"]
    champ.sig_strikes_landed_pm = 5.5
    champ.sig_strikes_absorbed_pm = 2.8
    champ.takedown_avg = 3.0
    champ.takedown_accuracy = 0.55
    champ.takedown_defense = 0.75

    unk = _base("Unranked", reach=70, age=30)
    unk.last_5_results = ["L", "L", "W", "L", "L"]
    unk.sig_strikes_landed_pm = 3.0
    unk.sig_strikes_absorbed_pm = 4.2
    unk.takedown_avg = 0.8
    unk.takedown_accuracy = 0.30
    unk.takedown_defense = 0.45

    p = ufc_win_probability(champ, unk)
    assert 0.75 <= p <= 0.90


if __name__ == "__main__":
    test_close_ranked_matchup()
    test_reach_advantage_plus_5()
    test_age_38_vs_28()
    test_champion_vs_unranked_proxy()
    print("test_ufc.py OK")
