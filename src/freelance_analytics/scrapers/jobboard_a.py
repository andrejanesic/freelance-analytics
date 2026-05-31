"""Job Board A polling scraper.

Demonstration code: the endpoint is a generic placeholder, not a real service.
Snapshots a public JSON jobs API every 15 minutes, content-hashing each payload
so only genuinely new data is written to disk.
"""

from __future__ import annotations

import datetime
import hashlib
import os
import time

import requests

from freelance_analytics.config import settings

API_URL = "https://board-a.example.com/api"
INTERVAL_SECONDS = 60 * 15


def poll_once(out_dir: str) -> None:
    resp = requests.get(API_URL, timeout=30)
    body = resp.json()[1:]  # first element is the board's legal notice
    body_str = str(body)
    digest = hashlib.md5(body_str.encode("utf-8")).hexdigest()

    os.makedirs(out_dir, exist_ok=True)
    if f"{digest}.txt" not in set(os.listdir(out_dir)):
        print(f"{datetime.datetime.now()} Scraped new post from Board A: {digest}")
        with open(os.path.join(out_dir, f"{digest}.txt"), "w", encoding="utf-8") as f:
            f.write(body_str)
    else:
        print(f"{datetime.datetime.now()} No new data from Board A")


def main() -> None:
    out_dir = str(settings.board_a_out_dir)
    while True:
        try:
            poll_once(out_dir)
        except Exception as err:  # noqa: BLE001 - keep the daemon alive
            print(err)
        print(f"{datetime.datetime.now()} Sleeping Board A for 15 minutes...")
        time.sleep(INTERVAL_SECONDS)


if __name__ == "__main__":
    main()
