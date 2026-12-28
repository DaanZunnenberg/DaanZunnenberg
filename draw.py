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
    "header": landscape.draw, "header-still": lambda s: landscape.draw(s, still=True),
    "chaining": partitions.draw, "volatility": gallery.volatility, "stationarity": gallery.stationarity,
    "depth": gallery.depth, "market-making": gallery.market,
}
for name, make in drawings.items():
    if name == "chaining" and (out / "chaining.svg").exists():
        continue        # kept as it is; delete the file to draw a new one
    (out / f"{name}.svg").write_text(make(seed), encoding="utf-8")
