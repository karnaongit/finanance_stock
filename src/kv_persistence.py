"""
Q3 — Key-Value Operations and Persistence (2 Marks)
=====================================================
Implement:
  • Key-Value pair RDD operations (groupByKey, sortByKey, join, cogroup)
  • Shuffle operations            (repartition, coalesce)
  • RDD Persistence               (cache, persist with StorageLevel)
for distributed financial data processing.
"""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spark_session import init_spark, load_datasets

from pyspark import StorageLevel


def run_kv_persistence(spark):
    sc = spark.sparkContext
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # ── Load raw CSVs as RDDs ─────────────────────────────────────────────────
    def parse_stock(line):
        c = line.split(",")
        try:
            # date, ticker, sector, open, high, low, close, volume, market_cap, daily_ret
            return (c[1], (c[0], c[2], float(c[6]), int(c[7]), float(c[9])))
        except:
            return None

    def parse_news(line):
        c = line.split(",", 6)        # last field is headline (may contain commas)
        try:
            return (c[1], (c[0], c[3], c[4], float(c[5])))   # (ticker, (date,src,sentiment,score))
        except:
            return None

    stock_raw = sc.textFile(os.path.join(base_dir, "data", "stock_market.csv"))
    hdr_s = stock_raw.first()
    stock_kv = stock_raw.filter(lambda r: r != hdr_s).map(parse_stock).filter(None.__ne__)

    news_raw = sc.textFile(os.path.join(base_dir, "data", "financial_news.csv"))
    hdr_n = news_raw.first()
    news_kv = news_raw.filter(lambda r: r != hdr_n).map(parse_news).filter(None.__ne__)

    # ── 1. Persist stock KV RDD in MEMORY_AND_DISK ───────────────────────────
    stock_kv.persist(StorageLevel.MEMORY_AND_DISK)
    print("\n── [KV-1] stock_kv persisted with MEMORY_AND_DISK")
    print(f"  Partitions       : {stock_kv.getNumPartitions()}")
    print(f"  Total KV pairs   : {stock_kv.count():,}")

    # ── 2. Cache news KV RDD in MEMORY_ONLY (default cache) ──────────────────
    news_kv.cache()
    print("\n── [KV-2] news_kv cached (MEMORY_ONLY)")
    print(f"  Total KV pairs   : {news_kv.count():,}")

    # ── 3. groupByKey — all daily records per ticker ──────────────────────────
    grouped = stock_kv.groupByKey().mapValues(list)
    print("\n── [KV-3] groupByKey — days per ticker (sample 5 tickers)")
    for ticker, records in grouped.take(5):
        print(f"  {ticker:6s} → {len(records)} records")

    # ── 4. sortByKey — alphabetically by ticker ───────────────────────────────
    sorted_kv = stock_kv.sortByKey()
    print("\n── [KV-4] sortByKey — first 5 entries (alphabetical ticker)")
    for ticker, val in sorted_kv.take(5):
        print(f"  {ticker:6s} → {val}")

    # ── 5. reduceByKey — total volume per ticker ──────────────────────────────
    total_volume_kv = stock_kv.mapValues(lambda v: v[3]).reduceByKey(lambda a, b: a + b)
    print("\n── [KV-5] reduceByKey — total volume per ticker (top 5 by vol)")
    for ticker, vol in total_volume_kv.sortBy(lambda x: -x[1]).take(5):
        print(f"  {ticker:6s} → {vol:,}")

    # ── 6. join — merge stock close price with news sentiment per ticker-date ──
    stock_close = stock_kv.map(lambda kv: (kv[0], (kv[1][0], kv[1][2])))   # (tkr,(date,close))
    news_sent   = news_kv.map(lambda kv: (kv[0], (kv[1][0], kv[1][3])))    # (tkr,(date,score))
    joined      = stock_close.join(news_sent)
    print(f"\n── [KV-6] join(stock ⋈ news) on ticker — {joined.count():,} joined pairs")
    print("  Sample 3 rows:")
    for row in joined.take(3):
        print("  ", row)

    # ── 7. cogroup — co-group stock & news by ticker ──────────────────────────
    cogrouped = stock_close.cogroup(news_sent)
    print(f"\n── [KV-7] cogroup — tickers with both stock & news data: {cogrouped.count()}")

    # ── 8. Shuffle: repartition & coalesce ────────────────────────────────────
    repartitioned = stock_kv.repartition(16)
    print(f"\n── [KV-8] repartition(16) → partitions = {repartitioned.getNumPartitions()}")

    coalesced = repartitioned.coalesce(4)
    print(f"  coalesce(4)    → partitions = {coalesced.getNumPartitions()}")

    # ── 9. mapValues / flatMapValues ──────────────────────────────────────────
    daily_return_kv = stock_kv.mapValues(lambda v: v[4])   # (ticker, daily_return_pct)
    avg_ret = (
        daily_return_kv
        .combineByKey(
            lambda v: (v, 1),
            lambda acc, v: (acc[0] + v, acc[1] + 1),
            lambda a, b:   (a[0] + b[0], a[1] + b[1]),
        )
        .mapValues(lambda t: round(t[0] / t[1], 6))
        .sortBy(lambda x: -x[1])
    )
    print("\n── [KV-9] combineByKey — avg daily return per ticker (top 10)")
    for ticker, avg in avg_ret.take(10):
        print(f"  {ticker:6s}  avg_return = {avg:+.6f}%")

    # ── 10. Unpersist to free memory ──────────────────────────────────────────
    stock_kv.unpersist()
    news_kv.unpersist()
    print("\n── [KV-10] RDDs unpersisted — memory freed.")

    print("\n[✓] Q3 — Key-Value Operations and Persistence complete.")


if __name__ == "__main__":
    spark = init_spark()
    run_kv_persistence(spark)
    spark.stop()
