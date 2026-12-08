import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_DIR / "data" / "raw"

events = pd.read_csv(DATA_DIR / "events.csv")

events = events.drop_duplicates()

events["datetime"] = pd.to_datetime(
    events["timestamp"],
    unit="ms"
)

print("INTERACTIONS PER MONTH")
print(
    events.groupby(events["datetime"].dt.to_period("M"))
    .size()
)

print("\nINTERACTIONS PER WEEK")
print(
    events.groupby(events["datetime"].dt.to_period("W"))
    .size()
)

print("\nFIRST AND LAST INTERACTION")
print("First:", events["datetime"].min())
print("Last:", events["datetime"].max())
