"""
make_dataset.py  --  Module 1 data preparation (ED Patient Volume Forecasting)

What this script does, in plain words:
  1. Downloads the `fastTS` R package from CRAN (it contains the Iowa ED dataset).
  2. Extracts the dataset file `uihc_ed_arrivals.rda` from inside that package.
  3. Reads it into a pandas DataFrame using `pyreadr`.
  4. Saves the raw HOURLY data to  data/raw/uihc_ed_arrivals_hourly.csv
  5. Aggregates hours -> DAYS (sum the arrivals per day) and saves
     the daily series to  data/processed/ed_daily.csv

Why daily? Module 1 forecasts DAILY ED volume, so we collapse the 24 hourly
rows of each day into one daily row.

Dataset: University of Iowa Hospital ED hourly arrivals (2013-2018),
         from the `fastTS` R package (maintainer: Ryan A. Peterson).
License: GPL (>= 3). Cite in the report.

Run it from the project root with:
    .venv\\Scripts\\python.exe src\\forecasting\\make_dataset.py
"""

# ---- Imports: the toolboxes we need -----------------------------------------
from pathlib import Path          # safe, OS-independent file paths
import tarfile                    # to open the .tar.gz package archive
import tempfile                   # a scratch folder for the download
import urllib.request             # to download the file over HTTPS

import pandas as pd               # the table / DataFrame library
import pyreadr                    # reads R data files (.rda/.rds) into pandas


# ---- 1. Figure out where things live ----------------------------------------
# __file__ is THIS script's path. .parents[2] goes up 3 levels:
#   src/forecasting/make_dataset.py -> src/forecasting -> src -> PROJECT ROOT
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RAW_DIR.mkdir(parents=True, exist_ok=True)        # create folders if missing
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# The exact CRAN source package (version pinned so results are reproducible)
CRAN_URL = "https://cran.r-project.org/src/contrib/fastTS_1.0.3.tar.gz"


def download_and_load() -> pd.DataFrame:
    """Download the package, pull out the .rda, return it as a DataFrame."""
    # Use a temporary folder that is auto-deleted when we're done.
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        tarball = tmp / "fastTS.tar.gz"

        print(f"Downloading {CRAN_URL} ...")
        urllib.request.urlretrieve(CRAN_URL, tarball)   # save the .tar.gz

        # Open the archive and find the one file we want.
        print("Extracting uihc_ed_arrivals.rda ...")
        with tarfile.open(tarball, "r:gz") as tar:
            # The dataset lives at: fastTS/data/uihc_ed_arrivals.RData
            member = next(m for m in tar.getmembers()
                          if m.name.endswith(("uihc_ed_arrivals.rda",
                                              "uihc_ed_arrivals.RData")))
            tar.extract(member, path=tmp)               # unpack just that file
            rda_path = tmp / member.name

            # pyreadr returns a dict: {object_name: DataFrame}. We take ours.
            result = pyreadr.read_r(str(rda_path))
            df = result["uihc_ed_arrivals"]

    return df


def aggregate_to_daily(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse 24 hourly rows per day into one daily row."""
    # Make sure Date is a real datetime (not text), so grouping works.
    df["Date"] = pd.to_datetime(df["Date"])

    # Build the aggregation rules column-by-column:
    #   - Arrivals: SUM  (total patients that day)
    #   - temp:     MEAN (average temperature that day)
    #   - everything else that is constant within a day: take the FIRST value
    #   - Hour: dropped (meaningless once we're daily)
    agg_rules = {"Arrivals": "sum", "temp": "mean"}
    for col in df.columns:
        if col in ("Date", "Arrivals", "temp", "Hour"):
            continue
        agg_rules[col] = "first"

    daily = (df.groupby("Date", as_index=False)
               .agg(agg_rules)
               .sort_values("Date")          # keep chronological order
               .reset_index(drop=True))

    # Convenience: one combined holiday flag (1 if ANY holiday that day).
    # We only count real public holidays here, NOT football game days.
    holiday_cols = [c for c in ["xmas", "xmas2", "nye", "nyd", "thx", "ind"]
                    if c in daily.columns]
    if holiday_cols:
        daily["is_holiday"] = daily[holiday_cols].max(axis=1).astype(int)

    return daily


def main() -> None:
    df_hourly = download_and_load()

    # Show what we actually got (so we can trust it).
    print("\n=== RAW HOURLY DATA ===")
    print("shape:", df_hourly.shape)
    print("columns:", list(df_hourly.columns))
    print(df_hourly.head())

    # Save raw hourly copy.
    hourly_path = RAW_DIR / "uihc_ed_arrivals_hourly.csv"
    df_hourly.to_csv(hourly_path, index=False)
    print(f"\nSaved hourly -> {hourly_path}")

    # Aggregate and save daily.
    daily = aggregate_to_daily(df_hourly)
    daily_path = PROCESSED_DIR / "ed_daily.csv"
    daily.to_csv(daily_path, index=False)

    print("\n=== DAILY DATA (what Module 1 will forecast) ===")
    print("shape:", daily.shape)
    print("date range:", daily["Date"].min().date(), "->", daily["Date"].max().date())
    print("columns:", list(daily.columns))
    print(daily.head())
    print("\narrivals/day summary:")
    print(daily["Arrivals"].describe().round(1))
    print(f"\nSaved daily -> {daily_path}")


if __name__ == "__main__":
    main()
