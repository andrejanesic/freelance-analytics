"""Shared HTTP helpers for the scrapers.

A single place to build request headers (so the browser-impersonation cookie
lives in config, not in source), plus polite fetch helpers with jittered delays,
429 back-off, and a Selenium fallback for JS-gated responses.
"""

from __future__ import annotations

import json
import random
import time
from typing import Callable

import bs4 as bs
import requests

from freelance_analytics.config import settings


def build_headers() -> dict[str, str]:
    """Browser-like headers. The session cookie comes from the environment."""
    return {
        "Accept": (
            "text/html,application/xhtml+xml,application/xml;q=0.9,"
            "image/avif,image/webp,image/apng,*/*;q=0.8"
        ),
        "Accept-Language": "en-US,en;q=0.9",
        "Cache-Control": "no-cache",
        "Cookie": settings.marketplace_cookie,
        "Pragma": "no-cache",
        "Sec-Fetch-Dest": "document",
        "Sec-Fetch-Mode": "navigate",
        "Sec-Fetch-Site": "none",
        "Sec-Fetch-User": "?1",
        "Upgrade-Insecure-Requests": "1",
        "User-Agent": settings.marketplace_user_agent,
    }


def _polite_pause(lo: float = 0.3, jitter: float = 5.0) -> None:
    time.sleep(lo + random.random() * jitter)


def _get(url: str) -> requests.Response:
    resp = requests.get(url, headers=build_headers(), timeout=30)
    if resp.status_code == 429:
        print("ERROR: Rate limit exceeded. Sleeping 60s...")
        time.sleep(60)
    return resp


def _selenium_body(url: str) -> str:
    """Last-resort fetch through a real browser (handles JS-gated pages)."""
    from selenium import webdriver

    _polite_pause(0.1, 1.0)
    with webdriver.Firefox() as driver:
        driver.get(url)
        driver.implicitly_wait(1)
        print("INFO: Fetched via web driver")
        return driver.page_source


def fetch_html(url: str) -> bs.BeautifulSoup | None:
    """Fetch a URL and parse as HTML, falling back to Selenium on failure."""
    _polite_pause()
    resp = _get(url)
    if resp.ok:
        return bs.BeautifulSoup(resp.content, "html.parser")

    print(f"ERROR: Failed to get response. {resp.status_code} {resp.reason} {url}")
    return bs.BeautifulSoup(_selenium_body(url), "html.parser")


def _parse_json(fetch_fn: Callable[[], dict | None]) -> dict | None:
    try:
        return fetch_fn()
    except Exception as e:  # noqa: BLE001 - best-effort parse
        print(f"ERROR: Failed to parse JSON response. {e}")
        return None


def fetch_json(url: str) -> dict | None:
    """Fetch a URL and parse as JSON, falling back to Selenium on failure."""
    _polite_pause()
    resp = _get(url)
    if resp.ok:
        return _parse_json(lambda: json.loads(resp.text))

    print(f"ERROR: Failed to get response. {resp.status_code} {resp.reason} {url}")
    body = bs.BeautifulSoup(_selenium_body(url), "html.parser").select_one("#json")
    if body is None:
        return None
    return _parse_json(lambda: json.loads(body.text))
