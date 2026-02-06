"""College basketball data fetching.

Provides a small facade to fetch ratings from:
- KenPom (requires auth cookie)
- BartTorvik (free)

Network errors return empty dicts so upstream scanning can continue.
"""

from __future__ import annotations

import asyncio
import logging
import os
from dataclasses import dataclass
from typing import Optional

import aiohttp

from ratings.kenpom import KenPomClient, KenPomRatings
from ratings.barttorvik import BartTorvikClient, BartTorvikRatings

logger = logging.getLogger(__name__)


@dataclass
class CBBRatingsBundle:
    kenpom: dict[str, KenPomRatings]
    barttorvik: dict[str, BartTorvikRatings]


class CBBClient:
    def __init__(self, timeout: float = 15.0, kenpom_cookie: Optional[str] = None):
        self.timeout = aiohttp.ClientTimeout(total=timeout)
        self.kenpom_cookie = kenpom_cookie or os.getenv("KENPOM_COOKIE")

    async def fetch_kenpom(self, year: Optional[int] = None) -> dict[str, KenPomRatings]:
        if not self.kenpom_cookie:
            logger.info("KENPOM_COOKIE not set; skipping KenPom")
            return {}

        async with aiohttp.ClientSession(timeout=self.timeout) as session:
            client = KenPomClient(session=session, cookie=self.kenpom_cookie)
            try:
                return await client.fetch_ratings(year=year)
            except Exception as e:
                logger.warning(f"KenPom fetch failed: {e}")
                return {}

    async def fetch_barttorvik(self, year: Optional[int] = None) -> dict[str, BartTorvikRatings]:
        async with aiohttp.ClientSession(timeout=self.timeout) as session:
            client = BartTorvikClient(session=session)
            try:
                return await client.fetch_ratings(year=year)
            except Exception as e:
                logger.warning(f"BartTorvik fetch failed: {e}")
                return {}

    async def fetch_all(self, year: Optional[int] = None) -> CBBRatingsBundle:
        kenpom_task = asyncio.create_task(self.fetch_kenpom(year=year))
        btt_task = asyncio.create_task(self.fetch_barttorvik(year=year))
        kenpom, barttorvik = await asyncio.gather(kenpom_task, btt_task)
        return CBBRatingsBundle(kenpom=kenpom, barttorvik=barttorvik)
