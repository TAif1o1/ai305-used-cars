"""Load the 8,248-record original English file and define leakage-safe holdouts."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parent
SEED = 305
TARGETS = ("Price", "Gear_Type", "Options")
NUMERIC = ["Year", "Engine_Size", "Mileage"]
CATEGORICAL = ["Make", "Type", "Origin", "Color", "Options", "Fuel_Type", "Gear_Type", "Region"]
FEATURES = NUMERIC + CATEGORICAL
RAW_HASH = "38478d5942120c23640103c71a8cca5a0ab245664f351422f30cc8e928d4c185"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"

def load_data(path):
    path = Path(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != RAW_HASH:
        raise ValueError("Expected the original Kaggle v3 UsedCarsSA_Unclean_EN.csv (see README).")
    raw = pd.read_csv(path)
    frame = raw.drop_duplicates(subset=raw.columns.drop("Link")).copy()
    frame.index.name = "source_index"
    frame["Price"] = pd.to_numeric(frame.Price, errors="coerce").where(lambda v: v > 0)
    frame.loc[frame.Mileage > 1_000_000, "Mileage"] = np.nan
    # A repeat listing with the same make, model, year and original odometer
    # must stay on the same side, even if the price or description differs.
    group = raw.loc[frame.index, ["Make", "Type", "Year", "Mileage"]].astype(str).agg("|".join, axis=1)
    train, test = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SEED)
                       .split(frame, groups=group))
    split = pd.Series("train", index=frame.index, name="split")
    split.iloc[test] = "test"
    assert set(group.iloc[train]).isdisjoint(group.iloc[test])
    return raw, frame, group, split

