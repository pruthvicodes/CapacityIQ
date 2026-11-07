"""Module 5: Resource Utilization Analytics (SQL / Pandas aggregation).

Loads operational records into a local SQLite database, runs SQL aggregations for
demand, and computes bed and staffing utilization from the other modules' outputs.
Charts are drawn with Plotly in the notebook.
"""
import sqlite3
import pandas as pd


def build_database(db_path: str, daily_df: pd.DataFrame) -> None:
    """Write the daily arrivals records into a SQLite table 'ed_daily'."""
    con = sqlite3.connect(db_path)
    try:
        daily_df.to_sql("ed_daily", con, if_exists="replace", index=False)
    finally:
        con.close()


def run_query(db_path: str, sql: str) -> pd.DataFrame:
    """Run a SQL query against the database and return a DataFrame."""
    con = sqlite3.connect(db_path)
    try:
        return pd.read_sql_query(sql, con)
    finally:
        con.close()


def bed_utilization(assignments: pd.DataFrame, bed_counts: dict,
                    unassigned: pd.DataFrame = None) -> pd.DataFrame:
    """Utilization % per bed type from a Module 3 allocation result.

    If the unassigned patients are given, also reports unmet demand and
    demand as a % of capacity (above 100% means more patients than beds).
    """
    util = pd.DataFrame({"capacity": pd.Series(bed_counts)})
    util["used"] = assignments["bed_type"].value_counts()
    if unassigned is not None and len(unassigned):
        util["unmet"] = unassigned["required_bed_type"].value_counts()
    else:
        util["unmet"] = 0
    util = util.fillna(0).astype(int)
    util["utilization_%"] = (util["used"] / util["capacity"] * 100).round(1)
    util["demand_vs_capacity_%"] = ((util["used"] + util["unmet"])
                                    / util["capacity"] * 100).round(1)
    return util.reset_index(names="bed_type")
