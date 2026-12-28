"""Redraw everything, with a date as the random seed:  python draw.py 2026-12-28"""
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import gallery
import landscape
import partitions

day = date.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else datetime.now(timezone.utc).date()
seed = int(day.strftime("%Y%m%d"))
out = Path(__file__).parent / "assets"
out.mkdir(exist_ok=True)
drawings = {
    "landscape": landscape.draw, "landscape-still": lambda s: landscape.draw(s, still=True),
    "partitions": partitions.draw, "volatility": gallery.volatility, "stationarity": gallery.stationarity,
    "depth": gallery.depth, "market": gallery.market,
}
for name, make in drawings.items():
    (out / f"{name}.svg").write_text(make(seed), encoding="utf-8")
