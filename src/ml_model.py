"""
Q7 — Machine Learning / Deep Learning Implementation (2 Marks)
===============================================================
Implement models to:
  ✦ Predict stock prices          (Regression — LinearRegression, GBT)
  ✦ Forecast market trends        (Classification — RandomForest)
  ✦ Perform financial sentiment analysis (MLlib Pipeline + LogisticRegression)
  ✦ Evaluate models with MAE, RMSE, R², Accuracy, F1
"""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spark_session import init_spark, load_datasets
from etl_pipeline import run_etl

from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, StringType

# MLlib
from pyspark.ml import Pipeline
from pyspark.ml.feature import (
    VectorAssembler, StandardScaler, StringIndexer,
    Tokenizer, HashingTF, IDF, StopWordsRemover
)
from pyspark.ml.regression import (
    LinearRegression, GBTRegressor, RandomForestRegressor
)
from pyspark.ml.classification import (
    LogisticRegression, RandomForestClassifier, GBTClassifier
)
from pyspark.ml.evaluation import (
    RegressionEvaluator, MulticlassClassificationEvaluator,
    BinaryClassificationEvaluator
)
from pyspark.ml.tuning import ParamGridBuilder, CrossValidator


# ── Helpers ───────────────────────────────────────────────────────────────────

def print_regression_metrics(predictions, label_col="label", pred_col="prediction"):
    evaluator_rmse = RegressionEvaluator(labelCol=label_col, predictionCol=pred_col,
                                          metricName="rmse")
    evaluator_mae  = RegressionEvaluator(labelCol=label_col, predictionCol=pred_col,
                                          metricName="mae")
    evaluator_r2   = RegressionEvaluator(labelCol=label_col, predictionCol=pred_col,
                                          metricName="r2")
    rmse = evaluator_rmse.evaluate(predictions)
    mae  = evaluator_mae.evaluate(predictions)
    r2   = evaluator_r2.evaluate(predictions)
    print(f"    RMSE  = {rmse:.4f}")
    print(f"    MAE   = {mae:.4f}")
    print(f"    R²    = {r2:.4f}")
    return rmse, mae, r2


def print_classification_metrics(predictions, label_col="label", pred_col="prediction"):
    evaluator_acc  = MulticlassClassificationEvaluator(
        labelCol=label_col, predictionCol=pred_col, metricName="accuracy")
    evaluator_f1   = MulticlassClassificationEvaluator(
        labelCol=label_col, predictionCol=pred_col, metricName="f1")
    acc = evaluator_acc.evaluate(predictions)
    f1  = evaluator_f1.evaluate(predictions)
    print(f"    Accuracy = {acc:.4f}")
    print(f"    F1-Score = {f1:.4f}")
    return acc, f1


# ══════════════════════════════════════════════════════════════════════════════
# MODEL 1 — Stock Price Prediction (Regression)
# ══════════════════════════════════════════════════════════════════════════════

def model_stock_price_prediction(master_df):
    print("\n╔══════════════════════════════════════════════════════╗")
    print("║  MODEL 1 — Stock Price Prediction (Regression)     ║")
    print("╚══════════════════════════════════════════════════════╝")

    features = [
        "open", "high", "low", "volume", "prev_close",
        "ma_5", "ma_20", "volatility_10", "price_range",
        "avg_sentiment", "news_count",
    ]

    df = master_df.select(
        *features, F.col("close").alias("label")
    ).dropna()

    train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)
    print(f"  Train size : {train_df.count():,}  |  Test size : {test_df.count():,}")

    assembler = VectorAssembler(inputCols=features, outputCol="raw_features")
    scaler    = StandardScaler(inputCol="raw_features", outputCol="features",
                               withMean=True, withStd=True)

    # ── Linear Regression ────────────────────────────────────────────────────
    print("\n  ── Linear Regression ──")
    lr = LinearRegression(featuresCol="features", labelCol="label",
                          maxIter=100, regParam=0.01, elasticNetParam=0.5)
    pipe_lr  = Pipeline(stages=[assembler, scaler, lr])
    model_lr = pipe_lr.fit(train_df)
    preds_lr = model_lr.transform(test_df)
    print_regression_metrics(preds_lr)

    # ── Gradient-Boosted Trees ────────────────────────────────────────────────
    print("\n  ── Gradient-Boosted Trees (GBT) ──")
    gbt = GBTRegressor(featuresCol="features", labelCol="label",
                       maxIter=50, maxDepth=5, seed=42)
    pipe_gbt  = Pipeline(stages=[assembler, scaler, gbt])
    model_gbt = pipe_gbt.fit(train_df)
    preds_gbt = model_gbt.transform(test_df)
    print_regression_metrics(preds_gbt)

    # Show predictions sample
    print("\n  Sample Predictions (GBT) — close vs predicted:")
    preds_gbt.select(
        F.round("label", 2).alias("actual_close"),
        F.round("prediction", 2).alias("predicted_close"),
        F.round(F.abs(F.col("prediction") - F.col("label")), 2).alias("abs_error"),
    ).show(10, truncate=False)

    return model_gbt


# ══════════════════════════════════════════════════════════════════════════════
# MODEL 2 — Market Trend Classification (Bull / Bear / Hold)
# ══════════════════════════════════════════════════════════════════════════════

def model_market_trend(master_df):
    print("\n╔══════════════════════════════════════════════════════╗")
    print("║  MODEL 2 — Market Trend Classification             ║")
    print("╚══════════════════════════════════════════════════════╝")

    features = [
        "open", "high", "low", "volume",
        "ma_5", "ma_20", "volatility_10",
        "price_range", "avg_sentiment", "news_count",
        "volume_change_pct",
    ]

    # Create target: signal column already computed in ETL (BUY / SELL / HOLD)
    df = master_df.select(*features, "signal").dropna()

    indexer   = StringIndexer(inputCol="signal", outputCol="label")
    assembler = VectorAssembler(inputCols=features, outputCol="raw_features")
    scaler    = StandardScaler(inputCol="raw_features", outputCol="features",
                               withMean=True, withStd=True)

    train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)
    print(f"  Train size : {train_df.count():,}  |  Test size : {test_df.count():,}")

    # ── Random Forest Classifier ──────────────────────────────────────────────
    print("\n  ── Random Forest Classifier ──")
    rf = RandomForestClassifier(featuresCol="features", labelCol="label",
                                 numTrees=100, maxDepth=8, seed=42)
    pipe_rf  = Pipeline(stages=[indexer, assembler, scaler, rf])
    model_rf = pipe_rf.fit(train_df)
    preds_rf = model_rf.transform(test_df)
    print_classification_metrics(preds_rf)

    # Class distribution in predictions
    print("\n  Prediction Distribution:")
    preds_rf.groupBy("prediction").count().show()

    # Feature importances
    rf_model   = model_rf.stages[-1]
    feat_imp   = list(zip(features, rf_model.featureImportances.toArray()))
    feat_imp.sort(key=lambda x: -x[1])
    print("  Top Feature Importances:")
    for feat, imp in feat_imp[:8]:
        bar = "█" * int(imp * 50)
        print(f"    {feat:<22} {imp:.4f}  {bar}")

    return model_rf


# ══════════════════════════════════════════════════════════════════════════════
# MODEL 3 — Financial Sentiment Analysis (NLP Pipeline)
# ══════════════════════════════════════════════════════════════════════════════

def model_sentiment_analysis(spark, news_df):
    print("\n╔══════════════════════════════════════════════════════╗")
    print("║  MODEL 3 — Financial Sentiment Analysis (NLP)      ║")
    print("╚══════════════════════════════════════════════════════╝")

    df = (
        news_df
        .select("headline", "sentiment_label")
        .dropna()
    )

    # Map sentiment to binary: positive=1, others=0
    df = df.withColumn(
        "label",
        F.when(F.col("sentiment_label") == "positive", 1.0).otherwise(0.0)
    )

    indexer   = StringIndexer(inputCol="sentiment_label", outputCol="sent_idx")
    tokenizer = Tokenizer(inputCol="headline", outputCol="words")
    remover   = StopWordsRemover(inputCol="words", outputCol="filtered_words")
    hashingTF = HashingTF(inputCol="filtered_words", outputCol="raw_features",
                          numFeatures=8192)
    idf       = IDF(inputCol="raw_features", outputCol="features", minDocFreq=1)
    lr        = LogisticRegression(featuresCol="features", labelCol="label",
                                   maxIter=20, regParam=0.01)

    pipe    = Pipeline(stages=[tokenizer, remover, hashingTF, idf, lr])

    train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)
    print(f"  Train size : {train_df.count():,}  |  Test size : {test_df.count():,}")

    model   = pipe.fit(train_df)
    preds   = model.transform(test_df)

    print("\n  ── Logistic Regression (TF-IDF) ──")
    evaluator_acc = MulticlassClassificationEvaluator(
        labelCol="label", predictionCol="prediction", metricName="accuracy")
    evaluator_auc = BinaryClassificationEvaluator(
        labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC")

    acc = evaluator_acc.evaluate(preds)
    auc = evaluator_auc.evaluate(preds)
    print(f"    Accuracy  = {acc:.4f}")
    print(f"    AUC-ROC   = {auc:.4f}")

    # Show sample sentiment predictions
    print("\n  Sample Sentiment Predictions:")
    preds.select(
        "headline", "sentiment_label",
        F.round("probability", 4).alias("prob"),
        "prediction"
    ).show(8, truncate=80)

    return model


# ══════════════════════════════════════════════════════════════════════════════
# MODEL SUMMARY
# ══════════════════════════════════════════════════════════════════════════════

def print_model_summary():
    print("\n╔══════════════════════════════════════════════════════╗")
    print("║  MODEL SUMMARY                                      ║")
    print("╠══════════════════════════════════════════════════════╣")
    print("║  Model 1: GBT Regressor (Close Price Prediction)   ║")
    print("║  Model 2: Random Forest (Bull/Bear/Hold Trend)     ║")
    print("║  Model 3: Logistic Regression + TF-IDF (Sentiment) ║")
    print("║                                                     ║")
    print("║  Evaluation Metrics used:                          ║")
    print("║    Regression:     RMSE, MAE, R²                   ║")
    print("║    Classification: Accuracy, F1, AUC-ROC           ║")
    print("╚══════════════════════════════════════════════════════╝")


# ══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

def run_ml(spark):
    _, news_df, _ = load_datasets(spark)
    master_df = run_etl(spark)

    model1 = model_stock_price_prediction(master_df)
    model2 = model_market_trend(master_df)
    model3 = model_sentiment_analysis(spark, news_df)
    print_model_summary()

    print("\n[✓] Q7 — ML/DL Implementation complete.")
    return model1, model2, model3


if __name__ == "__main__":
    spark = init_spark()
    run_ml(spark)
    spark.stop()
