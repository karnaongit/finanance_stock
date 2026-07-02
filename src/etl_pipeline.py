"""
Q6 — ETL Pipeline Development (3 Marks)
=========================================
Design and implement an end-to-end ETL pipeline:
  EXTRACT   → Load raw CSV data (stock market, news, trading history)
  TRANSFORM → Clean, validate, feature engineer, sentiment encode
  LOAD      → Write processed data to Parquet (analytics warehouse)
"""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spark_session import init_spark, load_datasets

from pyspark.sql import functions as F, DataFrame
from pyspark.sql.window import Window
from pyspark.sql.types import DoubleType, IntegerType, StringType
import time


# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WAREHOUSE   = os.path.join(BASE_DIR, "data", "warehouse")


# ══════════════════════════════════════════════════════════════════════════════
# EXTRACT
# ══════════════════════════════════════════════════════════════════════════════

def extract(spark):
    """Load raw source CSVs into DataFrames."""
    print("\n╔══════════════════════════════════════════════════════╗")
    print("║  EXTRACT — Load Raw Datasets                        ║")
    print("╚══════════════════════════════════════════════════════╝")

    stock_df, news_df, trading_df = load_datasets(spark)

    print(f"  stock_market    : {stock_df.count():>6,} rows  | {len(stock_df.columns)} cols")
    print(f"  financial_news  : {news_df.count():>6,} rows  | {len(news_df.columns)} cols")
    print(f"  historical_trad : {trading_df.count():>6,} rows  | {len(trading_df.columns)} cols")

    return stock_df, news_df, trading_df


# ══════════════════════════════════════════════════════════════════════════════
# TRANSFORM
# ══════════════════════════════════════════════════════════════════════════════

def transform_stock(stock_df: DataFrame) -> DataFrame:
    """Clean and feature-engineer the stock market dataset."""
    print("\n┌─ TRANSFORM: Stock Market ─────────────────────────────┐")

    # 1. Cast types & parse dates
    df = (
        stock_df
        .withColumn("date",       F.to_date("date", "yyyy-MM-dd"))
        .withColumn("open",       F.col("open").cast(DoubleType()))
        .withColumn("high",       F.col("high").cast(DoubleType()))
        .withColumn("low",        F.col("low").cast(DoubleType()))
        .withColumn("close",      F.col("close").cast(DoubleType()))
        .withColumn("volume",     F.col("volume").cast(IntegerType()))
        .withColumn("market_cap_B", F.col("market_cap_B").cast(DoubleType()))
        .withColumn("daily_return_pct", F.col("daily_return_pct").cast(DoubleType()))
    )

    # 2. Drop rows with nulls in critical columns
    before = df.count()
    df = df.dropna(subset=["date", "ticker", "close", "volume"])
    print(f"  Dropped nulls   : {before - df.count()} rows removed")

    # 3. Deduplication
    before = df.count()
    df = df.dropDuplicates(["date", "ticker"])
    print(f"  Deduplication   : {before - df.count()} duplicates removed")

    # 4. Outlier capping (IQR-based) on daily_return_pct
    q1, q3 = df.approxQuantile("daily_return_pct", [0.25, 0.75], 0.05)
    iqr = q3 - q1
    lower, upper = q1 - 3 * iqr, q3 + 3 * iqr
    df = df.withColumn(
        "daily_return_pct",
        F.when(F.col("daily_return_pct") < lower, lower)
         .when(F.col("daily_return_pct") > upper, upper)
         .otherwise(F.col("daily_return_pct"))
    )
    print(f"  Return clipped  : [{lower:.4f}%, {upper:.4f}%]")

    # 5. Feature Engineering
    w_ticker = Window.partitionBy("ticker").orderBy("date")
    df = (
        df
        # Date parts
        .withColumn("year",        F.year("date"))
        .withColumn("month",       F.month("date"))
        .withColumn("quarter",     F.quarter("date"))
        .withColumn("day_of_week", F.dayofweek("date"))
        # Price features
        .withColumn("price_range",     F.round(F.col("high") - F.col("low"), 4))
        .withColumn("close_to_high",   F.round((F.col("close") - F.col("low")) /
                                               (F.col("high") - F.col("low") + 1e-9), 4))
        # Lag features
        .withColumn("prev_close",      F.lag("close", 1).over(w_ticker))
        .withColumn("prev_volume",     F.lag("volume", 1).over(w_ticker))
        # Moving averages
        .withColumn("ma_5",            F.round(
            F.avg("close").over(w_ticker.rowsBetween(-4, 0)), 4))
        .withColumn("ma_20",           F.round(
            F.avg("close").over(w_ticker.rowsBetween(-19, 0)), 4))
        # Rolling volatility (std of 10-day returns)
        .withColumn("volatility_10",   F.round(
            F.stddev("daily_return_pct").over(w_ticker.rowsBetween(-9, 0)), 6))
        # Volume change %
        .withColumn("volume_change_pct",
            F.round((F.col("volume") - F.col("prev_volume")) /
                    (F.col("prev_volume") + 1) * 100, 4))
        # RSI proxy (positive returns / total returns over 14 days)
        .withColumn("pos_return",
            F.when(F.col("daily_return_pct") > 0, F.col("daily_return_pct")).otherwise(0.0))
        # Signal label
        .withColumn("signal",
            F.when(F.col("daily_return_pct") > 1.0,  "BUY")
             .when(F.col("daily_return_pct") < -1.0, "SELL")
             .otherwise("HOLD"))
    )

    # 6. Drop rows with nulls introduced by lag
    df = df.dropna(subset=["prev_close", "ma_20"])
    print(f"  Final rows      : {df.count():,}")
    print("└──────────────────────────────────────────────────────┘")
    return df


def transform_news(news_df: DataFrame) -> DataFrame:
    """Clean and encode the financial news dataset."""
    print("\n┌─ TRANSFORM: Financial News ───────────────────────────┐")

    df = (
        news_df
        .withColumn("date", F.to_date("date", "yyyy-MM-dd"))
        .withColumn("sentiment_score", F.col("sentiment_score").cast(DoubleType()))
        .dropna(subset=["date", "ticker", "sentiment_label"])
        .dropDuplicates(["date", "ticker", "headline"])
    )

    # Encode sentiment as integer: positive=1, neutral=0, negative=-1
    df = df.withColumn(
        "sentiment_encoded",
        F.when(F.col("sentiment_label") == "positive",  1)
         .when(F.col("sentiment_label") == "negative", -1)
         .otherwise(0)
    )

    # Headline length as a basic feature
    df = df.withColumn("headline_length", F.length("headline"))

    print(f"  Final rows      : {df.count():,}")
    print("└──────────────────────────────────────────────────────┘")
    return df


def transform_trading(trading_df: DataFrame) -> DataFrame:
    """Clean and engineer the historical trading dataset."""
    print("\n┌─ TRANSFORM: Historical Trading ───────────────────────┐")

    df = (
        trading_df
        .withColumn("date",         F.to_date("date", "yyyy-MM-dd"))
        .withColumn("total_volume", F.col("total_volume").cast(IntegerType()))
        .withColumn("avg_price",    F.col("avg_price").cast(DoubleType()))
        .withColumn("net_flow_M",   F.col("net_flow_M").cast(DoubleType()))
        .withColumn("is_anomaly",   F.col("is_anomaly").cast(IntegerType()))
        .dropna(subset=["date", "ticker", "total_volume"])
        .dropDuplicates(["date", "ticker"])
    )

    # Buy-sell imbalance ratio
    df = df.withColumn(
        "buy_sell_ratio",
        F.round(F.col("buy_volume") / (F.col("sell_volume") + 1), 4)
    )

    # Turnover ($M)
    df = df.withColumn(
        "turnover_M",
        F.round(F.col("total_volume") * F.col("avg_price") / 1e6, 2)
    )

    print(f"  Anomaly rows    : {df.filter(F.col('is_anomaly') == 1).count()}")
    print(f"  Final rows      : {df.count():,}")
    print("└──────────────────────────────────────────────────────┘")
    return df


def transform(stock_df, news_df, trading_df):
    """Run all transformation steps."""
    print("\n╔══════════════════════════════════════════════════════╗")
    print("║  TRANSFORM — Clean, Validate, Feature Engineer     ║")
    print("╚══════════════════════════════════════════════════════╝")

    clean_stock   = transform_stock(stock_df)
    clean_news    = transform_news(news_df)
    clean_trading = transform_trading(trading_df)

    # Master merged dataset: stock + avg daily sentiment
    daily_sentiment = (
        clean_news
        .groupBy("ticker", "date")
        .agg(
            F.round(F.avg("sentiment_score"), 4).alias("avg_sentiment_score"),
            F.round(F.avg("sentiment_encoded").cast(DoubleType()), 4).alias("avg_sentiment"),
            F.count("*").alias("news_count"),
        )
    )

    master_df = (
        clean_stock
        .join(daily_sentiment, on=["ticker", "date"], how="left")
        .join(
            clean_trading.select("ticker", "date", "total_volume",
                                 "buy_sell_ratio", "turnover_M", "is_anomaly"),
            on=["ticker", "date"],
            how="left"
        )
        .fillna({"avg_sentiment_score": 0.5, "avg_sentiment": 0,
                 "news_count": 0, "is_anomaly": 0})
    )

    print(f"\n  Master Dataset  : {master_df.count():,} rows | {len(master_df.columns)} features")
    return clean_stock, clean_news, clean_trading, master_df


# ══════════════════════════════════════════════════════════════════════════════
# LOAD
# ══════════════════════════════════════════════════════════════════════════════

def load(clean_stock, clean_news, clean_trading, master_df):
    """Write processed DataFrames to the Parquet analytics warehouse."""
    print("\n╔══════════════════════════════════════════════════════╗")
    print("║  LOAD — Write to Parquet Analytics Warehouse        ║")
    print("╚══════════════════════════════════════════════════════╝")

    tables = {
        "stock_clean":   (clean_stock,   ["year", "sector"]),
        "news_clean":    (clean_news,    ["sentiment_label"]),
        "trading_clean": (clean_trading, ["sector"]),
        "master":        (master_df,     ["year", "sector"]),
    }

    os.makedirs(WAREHOUSE, exist_ok=True)

    for name, (df, partition_cols) in tables.items():
        path = os.path.join(WAREHOUSE, name)
        t0 = time.time()
        (
            df.write
            .mode("overwrite")
            .partitionBy(*partition_cols)
            .parquet(path)
        )
        elapsed = round(time.time() - t0, 2)
        print(f"  [✓] {name:<15} → {path}")
        print(f"       rows={df.count():,}   partitions={partition_cols}   time={elapsed}s")

    print("\n[✓] Q6 — ETL Pipeline complete. Warehouse:", WAREHOUSE)


# ══════════════════════════════════════════════════════════════════════════════
# PIPELINE ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

def run_etl(spark):
    stock_df, news_df, trading_df              = extract(spark)
    clean_stock, clean_news, clean_trading, master = transform(stock_df, news_df, trading_df)
    load(clean_stock, clean_news, clean_trading, master)
    return master


if __name__ == "__main__":
    spark = init_spark()
    run_etl(spark)
    spark.stop()
