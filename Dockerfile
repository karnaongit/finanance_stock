# ─────────────────────────────────────────────────────────────────────────────
# Dockerfile — Smart Financial Market Analytics (Apache Spark)
# ─────────────────────────────────────────────────────────────────────────────
# Build:   docker build -t financial-spark-app .
# Run:     docker run --rm -v $(pwd)/data:/app/data financial-spark-app
# ─────────────────────────────────────────────────────────────────────────────

FROM bitnami/spark:3.5.1

LABEL maintainer="cdac-student"
LABEL description="Smart Financial Market Analytics & Stock Prediction using PySpark"
LABEL version="1.0"

# Switch to root to install system deps
USER root

# ── System dependencies ───────────────────────────────────────────────────────
RUN apt-get update -qq && \
    apt-get install -y --no-install-recommends \
        python3-pip \
        python3-dev \
        wget \
        curl \
    && rm -rf /var/lib/apt/lists/*

# ── Python dependencies ───────────────────────────────────────────────────────
WORKDIR /app

COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

# ── Copy application source code ──────────────────────────────────────────────
COPY generate_data.py   .
COPY src/               ./src/
COPY notebooks/         ./notebooks/

# ── Create data directory ──────────────────────────────────────────────────────
RUN mkdir -p /app/data /app/data/warehouse

# ── Environment variables ──────────────────────────────────────────────────────
ENV PYSPARK_PYTHON=python3
ENV SPARK_HOME=/opt/bitnami/spark
ENV PATH="${SPARK_HOME}/bin:${PATH}"
ENV PYTHONPATH="/app/src:${PYTHONPATH}"

# ── Expose Spark UI port ───────────────────────────────────────────────────────
EXPOSE 4040 8080

# ── Entrypoint: generate data then run ETL + ML ───────────────────────────────
CMD ["bash", "-c", \
     "python3 generate_data.py && \
      python3 src/etl_pipeline.py && \
      python3 src/ml_model.py"]
