"""
Q5 — Exploratory Data Analysis (EDA) and Spark SQL (5 Marks)
==============================================================
Perform EDA and execute Spark SQL queries to:
  ✦ Identify top-performing stocks based on market returns
  ✦ Analyze daily and monthly trading volumes
  ✦ Determine sector-wise market capitalization
  ✦ Identify unusual trading activities and anomalies
  ✦ Generate stock price trend reports and moving averages
"""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spark_session import init_spark, load_datasets

from pyspark.sql import functions as F
from pyspark.sql.window import Window


def run_eda_sql(spark):
    stock_df, news_df, trading_df = load_datasets(spark)

    # Register views
    stock_df.createOrReplaceTempView("stock_market")
    news_df.createOrReplaceTempView("financial_news")
    trading_df.createOrReplaceTempView("historical_trading")

    # Add date parts for easier SQL
    stock_df = (
        stock_df
        .withColumn("trade_date", F.to_date("date"))
        .withColumn("year",  F.year("date"))
        .withColumn("month", F.month("date"))
        .withColumn("day_of_week", F.dayofweek("date"))
    )
    stock_df.createOrReplaceTempView("stock_market")

    print("\n══════════════════════════════════════════════════════")
    print("  Q5 — EDA & Spark SQL")
    print("══════════════════════════════════════════════════════")

    # ── EDA: Basic Statistics ──────────────────────────────────────────────────
    print("\n── [EDA-1] Descriptive Statistics — Stock Market ─────────────────")
    stock_df.describe(["open", "high", "low", "close", "volume",
                        "market_cap_B", "daily_return_pct"]).show(truncate=False)

    print("── [EDA-2] Null / Missing Values per Column ──────────────────────")
    null_counts = stock_df.select(
        [F.count(F.when(F.col(c).isNull(), c)).alias(c) for c in stock_df.columns]
    )
    null_counts.show(truncate=False)

    print("── [EDA-3] Value Counts — Sectors ───────────────────────────────")
    stock_df.groupBy("sector").count().orderBy("count", ascending=False).show()

    print("── [EDA-4] Distribution of Sentiment in News ────────────────────")
    news_df.groupBy("sentiment_label").count() \
           .withColumn("pct", F.round(F.col("count") / news_df.count() * 100, 2)) \
           .orderBy("count", ascending=False).show()

    # ── SQL-1: Top-Performing Stocks (by total cumulative return) ─────────────
    print("\n── [SQL-1] Top 10 Stocks by Cumulative Daily Return ─────────────")
    spark.sql("""
        SELECT ticker, sector,
               ROUND(SUM(daily_return_pct), 4)   AS total_return_pct,
               ROUND(AVG(daily_return_pct), 6)   AS avg_daily_return_pct,
               ROUND(AVG(close), 2)              AS avg_close_price,
               COUNT(*)                          AS trading_days
        FROM   stock_market
        GROUP  BY ticker, sector
        ORDER  BY total_return_pct DESC
        LIMIT  10
    """).show(truncate=False)

    # ── SQL-2: Daily Trading Volume Analysis ──────────────────────────────────
    print("── [SQL-2] Daily Trading Volume — Avg, Max, Min ────────────────")
    spark.sql("""
        SELECT date,
               ROUND(SUM(volume) / 1e6, 2)  AS total_volume_M,
               ROUND(AVG(volume) / 1e6, 2)  AS avg_volume_M,
               COUNT(DISTINCT ticker)        AS stocks_traded
        FROM   stock_market
        GROUP  BY date
        ORDER  BY total_volume_M DESC
        LIMIT  10
    """).show(truncate=False)

    # ── SQL-3: Monthly Volume Trend ───────────────────────────────────────────
    print("── [SQL-3] Monthly Volume Trend ────────────────────────────────")
    spark.sql("""
        SELECT year, month,
               ROUND(SUM(volume) / 1e9, 3)   AS total_vol_B,
               ROUND(AVG(close), 2)           AS avg_close,
               ROUND(AVG(daily_return_pct),4) AS avg_return_pct
        FROM   stock_market
        GROUP  BY year, month
        ORDER  BY year, month
    """).show(30, truncate=False)

    # ── SQL-4: Sector-wise Market Capitalization ──────────────────────────────
    print("── [SQL-4] Sector-wise Market Capitalization ($B) ──────────────")
    spark.sql("""
        SELECT sector,
               ROUND(SUM(market_cap_B), 2)   AS total_market_cap_B,
               ROUND(AVG(market_cap_B), 2)   AS avg_market_cap_B,
               COUNT(DISTINCT ticker)         AS num_companies
        FROM   stock_market
        GROUP  BY sector
        ORDER  BY total_market_cap_B DESC
    """).show(truncate=False)

    # ── SQL-5: Anomaly Detection — Unusual Trading Activity ───────────────────
    print("── [SQL-5] Anomalous Trades (is_anomaly = 1) ───────────────────")
    trading_df.createOrReplaceTempView("historical_trading")
    spark.sql("""
        SELECT ticker, sector, date,
               total_volume, avg_price,
               net_flow_M, is_anomaly
        FROM   historical_trading
        WHERE  is_anomaly = 1
        ORDER  BY total_volume DESC
        LIMIT  15
    """).show(truncate=False)

    # ── SQL-6: Volume Z-Score anomaly detection ───────────────────────────────
    print("── [SQL-6] Volume Z-Score Anomaly Detection (|Z| > 2.5) ────────")
    spark.sql("""
        WITH stats AS (
            SELECT ticker,
                   AVG(total_volume)  AS avg_vol,
                   STDDEV(total_volume) AS std_vol
            FROM   historical_trading
            GROUP  BY ticker
        )
        SELECT h.ticker, h.date, h.total_volume,
               ROUND((h.total_volume - s.avg_vol) / NULLIF(s.std_vol, 0), 4) AS z_score
        FROM   historical_trading h
        JOIN   stats s ON h.ticker = s.ticker
        HAVING ABS(z_score) > 2.5
        ORDER  BY ABS(z_score) DESC
        LIMIT  15
    """).show(truncate=False)

    # ── SQL-7: 5-day and 20-day Moving Average ────────────────────────────────
    print("── [SQL-7] 5-Day & 20-Day Moving Averages (AAPL sample) ────────")
    spark.sql("""
        SELECT date, ticker, close,
               ROUND(AVG(close) OVER (
                   PARTITION BY ticker ORDER BY date
                   ROWS BETWEEN 4 PRECEDING AND CURRENT ROW
               ), 2) AS ma_5,
               ROUND(AVG(close) OVER (
                   PARTITION BY ticker ORDER BY date
                   ROWS BETWEEN 19 PRECEDING AND CURRENT ROW
               ), 2) AS ma_20
        FROM   stock_market
        WHERE  ticker = 'AAPL'
        ORDER  BY date
        LIMIT  30
    """).show(30, truncate=False)

    # ── SQL-8: Bollinger Bands (20-day mean ± 2σ) ─────────────────────────────
    print("── [SQL-8] Bollinger Bands for MSFT ───────────────────────────")
    spark.sql("""
        SELECT date, ticker, close,
               ROUND(AVG(close) OVER w20, 2) AS bb_mid,
               ROUND(AVG(close) OVER w20 + 2 * STDDEV(close) OVER w20, 2) AS bb_upper,
               ROUND(AVG(close) OVER w20 - 2 * STDDEV(close) OVER w20, 2) AS bb_lower
        FROM   stock_market
        WHERE  ticker = 'MSFT'
        WINDOW w20 AS (PARTITION BY ticker ORDER BY date
                       ROWS BETWEEN 19 PRECEDING AND CURRENT ROW)
        ORDER  BY date
        LIMIT  25
    """).show(25, truncate=False)

    # ── SQL-9: Sentiment vs. Next-Day Return ─────────────────────────────────
    print("── [SQL-9] Average Next-Day Return by Sentiment Label ──────────")
    spark.sql("""
        SELECT n.sentiment_label,
               COUNT(*)                           AS news_events,
               ROUND(AVG(s.daily_return_pct), 4) AS avg_same_day_return
        FROM   financial_news n
        JOIN   stock_market   s
               ON  n.ticker = s.ticker
               AND n.date   = s.date
        GROUP  BY n.sentiment_label
        ORDER  BY avg_same_day_return DESC
    """).show(truncate=False)

    # ── SQL-10: Weekly Candlestick Summary ───────────────────────────────────
    print("── [SQL-10] Weekly OHLCV Summary (NVDA) ───────────────────────")
    spark.sql("""
        SELECT ticker,
               WEEKOFYEAR(TO_DATE(date)) AS week_num,
               YEAR(TO_DATE(date))       AS year,
               ROUND(FIRST(open), 2)     AS week_open,
               ROUND(MAX(high),   2)     AS week_high,
               ROUND(MIN(low),    2)     AS week_low,
               ROUND(LAST(close), 2)     AS week_close,
               SUM(volume)               AS week_volume
        FROM   stock_market
        WHERE  ticker = 'NVDA'
        GROUP  BY ticker, year, week_num
        ORDER  BY year, week_num
        LIMIT  20
    """).show(truncate=False)

    print("\n[✓] Q5 — EDA and Spark SQL complete.")


if __name__ == "__main__":
    spark = init_spark()
    run_eda_sql(spark)
    spark.stop()
