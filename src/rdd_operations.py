"""
Q2 — RDD Implementation (3 Marks)
====================================
Create RDDs from financial datasets and perform:
  • Transformation operations  (map, filter, flatMap, distinct, union, sortBy)
  • Action operations          (count, collect, take, reduce, aggregate, top)
to analyze stock transactions, trading volumes, and market movements.
"""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spark_session import init_spark, load_datasets


def run_rdd_operations(spark):
    sc = spark.sparkContext        # SparkContext handle
    _, _, trading_df = load_datasets(spark)

    # ── 1. Create RDD from CSV directly ──────────────────────────────────────
    base_dir   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    stock_rdd  = sc.textFile(os.path.join(base_dir, "data", "stock_market.csv"))
    header     = stock_rdd.first()
    stock_rdd  = stock_rdd.filter(lambda row: row != header)

    print("\n── [RDD-1] Raw Stock Market RDD ─────────────────────────────────")
    print(f"  Total records : {stock_rdd.count():,}")
    print("  First 3 rows  :")
    for row in stock_rdd.take(3):
        print("  ", row)

    # ── 2. Parse into tuples (date, ticker, close, volume, daily_return) ──────
    def parse_stock(line: str):
        cols = line.split(",")
        # date,ticker,sector,open,high,low,close,volume,market_cap_B,daily_return_pct
        try:
            return (cols[0], cols[1], cols[2],
                    float(cols[6]), int(cols[7]), float(cols[9]))
        except (ValueError, IndexError):
            return None

    parsed_rdd = stock_rdd.map(parse_stock).filter(lambda x: x is not None)
    print("\n── [RDD-2] Parsed Stock RDD (date, ticker, sector, close, vol, ret) ─")
    print(f"  Valid records : {parsed_rdd.count():,}")

    # ── 3. Filter: only positive-return days ──────────────────────────────────
    positive_days = parsed_rdd.filter(lambda x: x[5] > 0)
    print(f"\n── [RDD-3] Positive-Return Trading Days : {positive_days.count():,}")

    # ── 4. Map: extract (ticker, daily_return) pairs ─────────────────────────
    ticker_return_rdd = parsed_rdd.map(lambda x: (x[1], x[5]))
    print("\n── [RDD-4] (ticker, daily_return) pairs — sample:")
    for pair in ticker_return_rdd.take(5):
        print("  ", pair)

    # ── 5. reduceByKey: total return per ticker ───────────────────────────────
    total_return_rdd = (
        ticker_return_rdd
        .reduceByKey(lambda a, b: round(a + b, 4))
        .sortBy(lambda x: x[1], ascending=False)
    )
    print("\n── [RDD-5] Total Cumulative Return per Ticker (top 10) ─────────────")
    for ticker, ret in total_return_rdd.take(10):
        print(f"  {ticker:6s}  →  {ret:+.4f}%")

    # ── 6. FlatMap: tokenize sectors per day ─────────────────────────────────
    sector_tokens = parsed_rdd.flatMap(lambda x: [(x[2], 1)])
    sector_counts = sector_tokens.reduceByKey(lambda a, b: a + b).collect()
    print("\n── [RDD-6] Records per Sector ─────────────────────────────────────")
    for sector, cnt in sorted(sector_counts, key=lambda x: -x[1]):
        print(f"  {sector:15s} : {cnt:,}")

    # ── 7. Aggregate: compute avg daily return per ticker ─────────────────────
    def seq_op(acc, val):
        return (acc[0] + val, acc[1] + 1)

    def comb_op(a, b):
        return (a[0] + b[0], a[1] + b[1])

    avg_return_rdd = (
        ticker_return_rdd
        .aggregateByKey((0.0, 0), seq_op, comb_op)
        .mapValues(lambda t: round(t[0] / t[1], 6) if t[1] else 0)
        .sortBy(lambda x: x[1], ascending=False)
    )
    print("\n── [RDD-7] Average Daily Return per Ticker (top 10) ───────────────")
    for ticker, avg in avg_return_rdd.take(10):
        print(f"  {ticker:6s}  avg_return = {avg:+.6f}%")

    # ── 8. Action: top 5 single-day volume ────────────────────────────────────
    volume_rdd = parsed_rdd.map(lambda x: (x[3], x[4], x[1], x[0]))  # (close,vol,tkr,date)
    top5_vol   = volume_rdd.top(5, key=lambda x: x[1])
    print("\n── [RDD-8] Top 5 Highest Single-Day Volumes ───────────────────────")
    for close, vol, tkr, dt in top5_vol:
        print(f"  {dt}  {tkr:6s}  close={close:7.2f}  volume={vol:15,}")

    # ── 9. Union + distinct: all tickers ever appearing ───────────────────────
    tickers_rdd   = parsed_rdd.map(lambda x: x[1])
    distinct_tickers = tickers_rdd.distinct().collect()
    print(f"\n── [RDD-9] Distinct Tickers in Dataset : {len(distinct_tickers)}")
    print("  ", sorted(distinct_tickers))

    # ── 10. Trading RDD from DataFrame ───────────────────────────────────────
    trading_rdd = trading_df.rdd.map(
        lambda row: (row["ticker"], row["total_volume"], row["net_flow_M"])
    )
    anomaly_rdd = (
        sc.textFile(os.path.join(base_dir, "data", "historical_trading.csv"))
        .filter(lambda r: r != "date,ticker,sector,trade_count,total_volume,"
                               "avg_price,vwap,buy_volume,sell_volume,net_flow_M,is_anomaly")
        .map(lambda r: r.split(","))
        .filter(lambda c: c[-1].strip() == "1")          # is_anomaly == 1
    )
    print(f"\n── [RDD-10] Anomalous Trading Days detected : {anomaly_rdd.count()}")

    print("\n[✓] Q2 — RDD operations complete.")


if __name__ == "__main__":
    spark = init_spark()
    run_rdd_operations(spark)
    spark.stop()
