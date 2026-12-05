"""Download one season of pitch-level Statcast data via pybaseball."""
import sys
from pathlib import Path

import pandas as pd
from pybaseball import cache, statcast

SEASON = int(sys.argv[1]) if len(sys.argv) > 1 else 2025
DATES = {2025: ("2025-03-18", "2025-09-28"), 2024: ("2024-03-20", "2024-09-30")}

out = Path(__file__).resolve().parent.parent / "data" / f"statcast_{SEASON}.parquet"
out.parent.mkdir(exist_ok=True)

cache.enable()
start, end = DATES[SEASON]
df = statcast(start_dt=start, end_dt=end, parallel=True)
df = df[df["game_type"] == "R"].reset_index(drop=True)
df.to_parquet(out)
print(f"saved {len(df):,} regular-season pitches to {out}")
