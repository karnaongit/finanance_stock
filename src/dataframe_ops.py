"""
Q4 — Spark DataFrame Operations (3 Marks)
==========================================
Convert financial datasets into Spark DataFrames and perform:
  • Selection & filtering
  • Grouping & aggregation
  • Joins (inner, left, cross)
  • Window functions (rank, lag, moving average, cumulative sum)
"""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spark_session import init_spark, load_datasets

from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.sql.types import DoubleType


def run_dataframe_ops(spark):
    stock_df, news_df, trading_df = load_datasets(spark)

    # Register views
    stock_df.createOrReplaceTempView("stock_market")
    news_df.createOrReplaceTempView("financial_news")
    trading_df.createOrReplaceTempView("historical_trading")

    print("\n══════════════════════════════════════════════════════")
    print("  Q4 — Spark DataFrame Operations")
    print("══════════════════════════════════════════════════════")

    # ── 1. SELECT & Column Expressions ───────────────────────────────────────
    print("\n── [DF-1] Select with expressions ──────────────────────────────────")
    selected = stock_df.select(
        "date", "ticker", "sector",
        F.round("close", 2).alias("close_price"),
        F.round("daily_return_pct", 4).alias("return_pct"),
        (F.col("high") - F.col("low")).alias("price_range"),
        F.when(F.col("daily_return_pct") > 0, "Bull").otherwise("Bear").alias("trend"),
    )
    selected.show(8, truncate=False)

    # ── 2. FILTER ─────────────────────────────────────────────────────────────
    print("── [DF-2] Filter: close > 200 and return > 1% ──────────────────────")
    filtered = stock_df.filter(
        (F.col("close") > 200) & (F.col("daily_return_pct") > 1.0)
    )
    print(f"  Matching rows : {filtered.count():,}")
    filtered.show(5, truncate=False)

    # ── 3. GROUP BY & AGGREGATION ─────────────────────────────────────────────
    print("── [DF-3] Sector-wise aggregation ─────────────────────────────────")
    sector_agg = (
        stock_df.groupBy("sector")
        .agg(
            F.count("*").alias("trade_records"),
            F.round(F.avg("close"), 2).alias("avg_close"),
            F.round(F.avg("daily_return_pct"), 4).alias("avg_return_pct"),
            F.round(F.sum("volume") / 1e9, 2).alias("total_volume_B"),
            F.round(F.avg("market_cap_B"), 2).alias("avg_market_cap_B"),
        )
        .orderBy(F.desc("avg_return_pct"))
    )
    sector_agg.show(truncate=False)

    # ── 4. JOIN — stock + news on ticker ─────────────────────────────────────
    print("── [DF-4] Inner Join: stock ⋈ news on ticker ───────────────────────")
    stock_alias = stock_df.alias("s")
    news_alias  = news_df.alias("n")
    joined = (
        stock_alias.join(news_alias, on="ticker", how="inner")
        .select(
            F.col("s.date").alias("stock_date"),
            F.col("n.date").alias("news_date"),
            "ticker",
            F.col("s.close"),
            "sentiment_label",
            "sentiment_score",
        )
        .filter(F.col("s.date") == F.col("n.date"))    # same-day match
    )
    print(f"  Same-day stock + news matches : {joined.count():,}")
    joined.show(5, truncate=False)

    # ── 5. LEFT JOIN — all stocks with optional news ──────────────────────────
    print("── [DF-5] Left Join: all stocks with optional news ─────────────────")
    left_joined = stock_df.join(
        news_df.select("ticker", "date", "sentiment_label"),
        on=["ticker", "date"],
        how="left"
    ).withColumn(
        "sentiment_label", F.coalesce(F.col("sentiment_label"), F.lit("no_news"))
    )
    print(f"  Rows after left join : {left_joined.count():,}")
    left_joined.groupBy("sentiment_label").count().orderBy("count", ascending=False).show()

    # ── 6. WINDOW FUNCTIONS ───────────────────────────────────────────────────
    # Partition by ticker, order by date
    w_ticker = Window.partitionBy("ticker").orderBy("date")
    w_ticker_unbounded = Window.partitionBy("ticker").orderBy("date") \
                               .rowsBetween(Window.unboundedPreceding, Window.currentRow)

    print("── [DF-6] Window Functions ─────────────────────────────────────────")
    windowed = (
        stock_df
        .withColumn("prev_close",     F.lag("close", 1).over(w_ticker))
        .withColumn("price_change",   F.col("close") - F.col("prev_close"))
        .withColumn("ma_5",           F.round(
            F.avg("close").over(w_ticker.rowsBetween(-4, 0)), 2))
        .withColumn("ma_20",          F.round(
            F.avg("close").over(w_ticker.rowsBetween(-19, 0)), 2))
        .withColumn("cum_volume",     F.sum("volume").over(w_ticker_unbounded))
        .withColumn("rank_by_return", F.rank().over(
            Window.partitionBy("date").orderBy(F.desc("daily_return_pct"))))
    )
    print("  Columns added: prev_close, price_change, ma_5, ma_20, cum_volume, rank_by_return")
    windowed.select(
        "date", "ticker", "close", "prev_close",
        "price_change", "ma_5", "ma_20", "rank_by_return"
    ).show(10, truncate=False)

    # ── 7. Pivot — avg close price by sector per year ────────────────────────
    print("── [DF-7] Pivot: avg close price by Sector × Year ─────────────────")
    pivot = (
        stock_df
        .withColumn("year", F.year(F.to_date("date")))
        .groupBy("sector")
        .pivot("year")
        .agg(F.round(F.avg("close"), 2))
        .orderBy("sector")
    )
    pivot.show(truncate=False)

    # ── 8. withColumn & UDF ───────────────────────────────────────────────────
    print("── [DF-8] UDF: risk classification based on daily return ───────────")
    from pyspark.sql.types import StringType

    @F.udf(StringType())
    def classify_risk(ret):
        if ret is None:
            return "unknown"
        r = float(ret)
        if abs(r) > 3.0:  return "high"
        if abs(r) > 1.0:  return "medium"
        return "low"

    risk_df = stock_df.withColumn("risk_level", classify_risk("daily_return_pct"))
    risk_df.groupBy("risk_level").count().orderBy("count", ascending=False).show()

    # ── 9. Trading DataFrame aggregation ──────────────────────────────────────
    print("── [DF-9] Trading: top 5 tickers by total net flow (in $M) ────────")
    (
        trading_df
        .groupBy("ticker", "sector")
        .agg(F.round(F.sum("net_flow_M"), 2).alias("total_net_flow_M"))
        .orderBy(F.desc("total_net_flow_M"))
        .show(5, truncate=False)
    )

    print("\n[✓] Q4 — Spark DataFrame Operations complete.")


if __name__ == "__main__":
    spark = init_spark()
    run_dataframe_ops(spark)
    spark.stop()
