"""Tennis model (Sprint 14).

Implements the spec provided by user:
- Serve point probability from player serve/return stats (+ surface adjustment)
- Exact game probability with deuce closed-form
- Set probability with recursive DP and 6-6 tiebreak
- Full match probability from arbitrary live state (sets/games/points/serving)

Also provides a helper to detect "high leverage" moments for alerting.

Notes
-----
- This is a *modeling core*. ESPN tennis scoreboard does not reliably include
  point-level state; when points are unknown, call match_prob() with a_points=b_points=0.
- Tiebreak modeling supports extended tiebreaks (win by 2), with stable recursion.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Literal, Optional

from tennis_client import TennisPlayerStats

Surface = Literal["hard", "clay", "grass"]


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


@dataclass(frozen=True)
class LeverageSignal:
    kind: str  # e.g., "BREAK_POINT", "SET_POINT", "MATCH_POINT", "COMEBACK", "FIFTH_SET_FATIGUE"
    detail: str


class TennisModel:
    def __init__(self, player_a: TennisPlayerStats, player_b: TennisPlayerStats, surface: Surface = "hard"):
        self.a = player_a
        self.b = player_b
        self.surface: Surface = surface
        self.p_a_serve = self._serve_point_prob(player_a, player_b, surface)
        self.p_b_serve = self._serve_point_prob(player_b, player_a, surface)

    def _serve_point_prob(self, server: TennisPlayerStats, returner: TennisPlayerStats, surface: Surface) -> float:
        first_in = server.first_serve_pct
        first_won = (server.first_serve_won_pct + (1 - returner.first_return_won_pct)) / 2
        second_won = (server.second_serve_won_pct + (1 - returner.second_return_won_pct)) / 2
        p_serve = first_in * first_won + (1 - first_in) * second_won
        if surface == "clay":
            p_serve -= 0.02
        elif surface == "grass":
            p_serve += 0.02
        return _clamp(p_serve, 0.50, 0.85)

    # ---------------------------
    # Game
    # ---------------------------

    @lru_cache(maxsize=1000)
    def game_prob(self, p_point: float, server_points: int, returner_points: int) -> float:
        """Probability server wins the current game.

        Uses the spec-provided deuce closed form.
        """
        if server_points >= 4 and server_points - returner_points >= 2:
            return 1.0
        if returner_points >= 4 and returner_points - server_points >= 2:
            return 0.0
        if server_points >= 3 and returner_points >= 3:
            p = p_point
            p_deuce = (p * p) / (p * p + (1 - p) * (1 - p))

            # Handle deuce/advantage explicitly to avoid infinite recursion.
            if server_points == returner_points:
                return p_deuce
            if server_points == returner_points + 1:
                # Server has advantage
                return p + (1 - p) * p_deuce
            if returner_points == server_points + 1:
                # Returner has advantage
                return p * p_deuce

            # Any other diff>=2 should have been terminal above.

        p_win_point = p_point
        return (
            p_win_point * self.game_prob(p_point, server_points + 1, returner_points)
            + (1 - p_win_point) * self.game_prob(p_point, server_points, returner_points + 1)
        )

    def hold_prob(self, p_point: float) -> float:
        return self.game_prob(p_point, 0, 0)

    # ---------------------------
    # Tiebreak
    # ---------------------------

    @lru_cache(maxsize=20000)
    def tiebreak_prob(
        self,
        a_points: int,
        b_points: int,
        first_server: Literal["A", "B"],
    ) -> float:
        """Probability A wins a 7-point tiebreak (win by 2), from current points.

        Serve order:
          - 1 point by first_server
          - then 2 points by the other
          - then 2 points by first_server
          - ... alternating in 2-point blocks

        This recursion is stable for typical tiebreak scores.
        """

        # Terminal
        if a_points >= 7 and a_points - b_points >= 2:
            return 1.0
        if b_points >= 7 and b_points - a_points >= 2:
            return 0.0

        n_played = a_points + b_points

        def server_for_point(n: int) -> Literal["A", "B"]:
            if n == 0:
                return first_server
            block = (n - 1) // 2
            other = "B" if first_server == "A" else "A"
            return other if (block % 2 == 0) else first_server

        def p_a_wins_point(n: int) -> float:
            srv = server_for_point(n)
            return self.p_a_serve if srv == "A" else (1.0 - self.p_b_serve)

        # Deuce-like region: at 6-6 and beyond, tiebreak can extend indefinitely.
        # Use a stable closed-form approximation based on the repeating serve cycle.
        if a_points >= 6 and b_points >= 6:
            ps = [p_a_wins_point(n_played + i) for i in range(4)]
            p_bar = sum(ps) / 4.0
            q_bar = 1.0 - p_bar
            denom = p_bar * p_bar + q_bar * q_bar
            p_deuce = (p_bar * p_bar) / denom if denom > 0 else 0.5

            if a_points == b_points:
                return p_deuce
            if a_points == b_points + 1:
                return p_bar + (1.0 - p_bar) * p_deuce
            if b_points == a_points + 1:
                return p_bar * p_deuce

        p_next = p_a_wins_point(n_played)
        return p_next * self.tiebreak_prob(a_points + 1, b_points, first_server) + (1.0 - p_next) * self.tiebreak_prob(a_points, b_points + 1, first_server)

    def _tiebreak_prob_with_point_probs(
        self,
        a_points: int,
        b_points: int,
        first_server: Literal["A", "B"],
        p_a_serve: float,
        p_b_serve: float,
    ) -> float:
        """Compute tiebreak probability using explicit serve point probabilities.

        This is used for fifth-set fatigue tweaks without mutating cached state.
        """

        @lru_cache(maxsize=None)
        def dp(a: int, b: int) -> float:
            if a >= 7 and a - b >= 2:
                return 1.0
            if b >= 7 and b - a >= 2:
                return 0.0

            n_played = a + b

            def server_for_point(n: int) -> Literal["A", "B"]:
                if n == 0:
                    return first_server
                block = (n - 1) // 2
                other = "B" if first_server == "A" else "A"
                return other if (block % 2 == 0) else first_server

            def p_a_wins_point(n: int) -> float:
                srv = server_for_point(n)
                return p_a_serve if srv == "A" else (1.0 - p_b_serve)

            # Deuce-like region (>=6-6): stable closed form.
            if a >= 6 and b >= 6:
                ps = [p_a_wins_point(n_played + i) for i in range(4)]
                p_bar = sum(ps) / 4.0
                q_bar = 1.0 - p_bar
                denom = p_bar * p_bar + q_bar * q_bar
                p_deuce = (p_bar * p_bar) / denom if denom > 0 else 0.5

                if a == b:
                    return p_deuce
                if a == b + 1:
                    return p_bar + (1.0 - p_bar) * p_deuce
                if b == a + 1:
                    return p_bar * p_deuce

            p_next = p_a_wins_point(n_played)
            return p_next * dp(a + 1, b) + (1.0 - p_next) * dp(a, b + 1)

        return dp(a_points, b_points)

    # ---------------------------
    # Set
    # ---------------------------

    @lru_cache(maxsize=10000)
    def set_prob(self, p_a_game: float, p_b_game: float, a_games: int, b_games: int, a_serving: bool) -> float:
        """Probability A wins the set from current games and who serves next game.

        - Terminal states: win by 2, first to 6.
        - Tiebreak at 6-6.
        """

        # Terminal (win by 2)
        if a_games >= 6 and a_games - b_games >= 2:
            return 1.0
        if b_games >= 6 and b_games - a_games >= 2:
            return 0.0

        # Tiebreak at 6-6
        if a_games == 6 and b_games == 6:
            first = "A" if a_serving else "B"
            return self.tiebreak_prob(0, 0, first)

        if a_serving:
            p_a_wins_game = p_a_game
        else:
            # If B serves next, A wins the game by breaking.
            p_a_wins_game = 1.0 - p_b_game

        return p_a_wins_game * self.set_prob(p_a_game, p_b_game, a_games + 1, b_games, not a_serving) + (1.0 - p_a_wins_game) * self.set_prob(
            p_a_game, p_b_game, a_games, b_games + 1, not a_serving
        )

    # ---------------------------
    # Match
    # ---------------------------

    def match_prob(
        self,
        a_sets: int,
        b_sets: int,
        a_games: int,
        b_games: int,
        a_points: int,
        b_points: int,
        a_serving: bool,
        best_of: int = 3,
    ) -> float:
        """Full match win probability for A from any state.

        This is a thin wrapper over a cached dynamic program to keep live updates fast.
        """
        return self._match_dp(a_sets, b_sets, a_games, b_games, a_points, b_points, a_serving, best_of)

    @lru_cache(maxsize=200000)
    def _match_dp(
        self,
        a_sets: int,
        b_sets: int,
        a_games: int,
        b_games: int,
        a_points: int,
        b_points: int,
        a_serving: bool,
        best_of: int,
    ) -> float:
        """Cached recursion for match probability."""

        sets_to_win = 3 if best_of >= 5 else 2

        if a_sets >= sets_to_win:
            return 1.0
        if b_sets >= sets_to_win:
            return 0.0

        # Fifth set fatigue adjustment (symmetric, conservative)
        p_a_serve = self.p_a_serve
        p_b_serve = self.p_b_serve
        if best_of >= 5 and a_sets == 2 and b_sets == 2:
            p_a_serve = _clamp(p_a_serve - 0.01, 0.50, 0.85)
            p_b_serve = _clamp(p_b_serve - 0.01, 0.50, 0.85)

        # Tiebreak at 6-6
        if a_games == 6 and b_games == 6:
            first = "A" if a_serving else "B"
            p_tb = self._tiebreak_prob_with_point_probs(a_points, b_points, first, p_a_serve, p_b_serve)
            next_set_a_serves = not a_serving
            return p_tb * self._match_dp(a_sets + 1, b_sets, 0, 0, 0, 0, next_set_a_serves, best_of) + (1.0 - p_tb) * self._match_dp(
                a_sets, b_sets + 1, 0, 0, 0, 0, next_set_a_serves, best_of
            )

        # Normal game
        if a_serving:
            p_game_a = self.game_prob(p_a_serve, a_points, b_points)
        else:
            p_b_holds = self.game_prob(p_b_serve, b_points, a_points)
            p_game_a = 1.0 - p_b_holds

        return p_game_a * self._after_game_dp(a_sets, b_sets, a_games + 1, b_games, not a_serving, best_of) + (1.0 - p_game_a) * self._after_game_dp(
            a_sets, b_sets, a_games, b_games + 1, not a_serving, best_of
        )

    def _after_game_dp(self, a_sets: int, b_sets: int, a_games: int, b_games: int, next_a_serving: bool, best_of: int) -> float:
        """After a game completes (points reset), handle set transitions."""

        sets_to_win = 3 if best_of >= 5 else 2

        if a_games >= 6 and a_games - b_games >= 2:
            return 1.0 if (a_sets + 1 >= sets_to_win) else self._match_dp(a_sets + 1, b_sets, 0, 0, 0, 0, next_a_serving, best_of)
        if b_games >= 6 and b_games - a_games >= 2:
            return 0.0 if (b_sets + 1 >= sets_to_win) else self._match_dp(a_sets, b_sets + 1, 0, 0, 0, 0, next_a_serving, best_of)

        if a_games == 6 and b_games == 6:
            return self._match_dp(a_sets, b_sets, 6, 6, 0, 0, next_a_serving, best_of)

        return self._match_dp(a_sets, b_sets, a_games, b_games, 0, 0, next_a_serving, best_of)

    # ---------------------------
    # Leverage detection
    # ---------------------------

    @staticmethod
    def detect_leverage(
        a_sets: int,
        b_sets: int,
        a_games: int,
        b_games: int,
        a_points: int,
        b_points: int,
        a_serving: bool,
        best_of: int = 3,
    ) -> Optional[LeverageSignal]:
        """Detect high-leverage moments for alerting.

        ESPN may not provide points; in that case this will generally return None.
        """

        sets_to_win = 3 if best_of >= 5 else 2

        # Fifth set fatigue flag
        if best_of >= 5 and a_sets == 2 and b_sets == 2:
            return LeverageSignal("FIFTH_SET_FATIGUE", "5th set (2-2) — fatigue/variance elevated")

        # Tiebreak isn't "break point" but is high leverage.
        if a_games == 6 and b_games == 6:
            return LeverageSignal("SET_POINT", "Tiebreak — points are high leverage")

        # Break point detection requires point score.
        # Break point means returner can win game on next point.
        # We represent points as counts: 0,1,2,3 corresponds to 0/15/30/40.
        if a_points >= 3 or b_points >= 3:
            if a_serving:
                # A serves; B is returner.
                if b_points == 3 and a_points <= 2:
                    return LeverageSignal("BREAK_POINT", "Break point against A")
                if a_points == 3 and b_points <= 2:
                    # game point on serve (less leverage than break point, but still)
                    return LeverageSignal("GAME_POINT", "Game point for A on serve")
            else:
                # B serves; A is returner.
                if a_points == 3 and b_points <= 2:
                    return LeverageSignal("BREAK_POINT", "Break point for A")
                if b_points == 3 and a_points <= 2:
                    return LeverageSignal("GAME_POINT", "Game point for B on serve")

        # Set point / match point via games score (approx, without points):
        # If a player is at 5 games and opponent <=4, next game is set point when serving/receiving,
        # but without points we can't be precise. Skip.

        # Comeback scenario (simple): down a set and a break.
        if (a_sets < b_sets) and (a_games + a_sets * 6 <= b_games + b_sets * 6 - 2):
            return LeverageSignal("COMEBACK", "A in comeback scenario")

        return None


def live_tennis_probability(
    player_a: TennisPlayerStats,
    player_b: TennisPlayerStats,
    a_sets: int,
    b_sets: int,
    a_games: int,
    b_games: int,
    *,
    a_points: int = 0,
    b_points: int = 0,
    a_serving: bool = True,
    best_of: int = 3,
    surface: Surface = "hard",
) -> float:
    """Convenience helper: compute live match win probability for Player A.

    This wraps TennisModel.match_prob() with a minimal interface that matches
    the integration expected by main.py.
    """
    model = TennisModel(player_a, player_b, surface=surface)
    return model.match_prob(a_sets, b_sets, a_games, b_games, a_points, b_points, a_serving, best_of=best_of)
