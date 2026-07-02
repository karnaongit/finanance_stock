"""
Q1 — Spark Initialization and Data Loading (2 Marks)
======================================================
Initialize SparkSession and SparkContext.
Load stock market, financial news, and historical trading datasets.
Display schema and sample records.
"""

from pyspark.sql import SparkSession
from pyspark import SparkContext, SparkConf
import os

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR   = os.path.join(BASE_DIR, "data")

STOCK_PATH   = os.path.join(DATA_DIR, "stock_market.csv")
NEWS_PATH    = os.path.join(DATA_DIR, "financial_news.csv")
TRADING_PATH = os.path.join(DATA_DIR, "historical_trading.csv")


def init_spark() -> SparkSession:
    """Create and return a configured SparkSession."""
    spark = (
        SparkSession.builder
        .appName("SmartFinancialMarketAnalytics")
        .master("local[*]")                       # use all local cores
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.driver.memory", "2g")
        .config("spark.executor.memory", "2g")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    print("=" * 60)
    print(f"  SparkSession  : {spark.version}")
    print(f"  App Name      : {spark.sparkContext.appName}")
    print(f"  Master        : {spark.sparkContext.master}")
    print(f"  Default Parallelism: {spark.sparkContext.defaultParallelism}")
    print("=" * 60)
    return spark


def load_datasets(spark: SparkSession):
    """Load all three CSV datasets into Spark DataFrames."""
    # ── Stock Market ──────────────────────────────────────────────────────────
    stock_df = (
        spark.read
        .option("header", True)
        .option("inferSchema", True)
        .csv(STOCK_PATH)
    )

    # ── Financial News ────────────────────────────────────────────────────────
    news_df = (
        spark.read
        .option("header", True)
        .option("inferSchema", True)
        .csv(NEWS_PATH)
    )

    # ── Historical Trading ────────────────────────────────────────────────────
    trading_df = (
        spark.read
        .option("header", True)
        .option("inferSchema", True)
        .csv(TRADING_PATH)
    )

    return stock_df, news_df, trading_df


def display_datasets(stock_df, news_df, trading_df):
    """Print schema and sample records for each dataset."""
    datasets = [
        ("Stock Market",       stock_df),
        ("Financial News",     news_df),
        ("Historical Trading", trading_df),
    ]

    for name, df in datasets:
        print(f"\n{'─'*60}")
        print(f"  Dataset : {name}")
        print(f"  Rows    : {df.count():,}   |   Columns : {len(df.columns)}")
        print(f"{'─'*60}")
        print("  Schema:")
        df.printSchema()
        print("  Sample Records (5 rows):")
        df.show(5, truncate=False)


def main():
    spark = init_spark()
    stock_df, news_df, trading_df = load_datasets(spark)
    display_datasets(stock_df, news_df, trading_df)

    # Register as temp views for downstream SQL usage
    stock_df.createOrReplaceTempView("stock_market")
    news_df.createOrReplaceTempView("financial_news")
    trading_df.createOrReplaceTempView("historical_trading")

    print("\n[✓] All datasets loaded and registered as Spark SQL temp views.")
    return spark, stock_df, news_df, trading_df


if __name__ == "__main__":
    main()
