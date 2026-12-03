#!/usr/bin/env bash
# Run the B1/B2 Spark EDA on a standalone Spark cluster, from a deployed copy of the repository.
#     scripts/cluster/run_eda_spark.sh [mode]    # PYSPARK_ENV overrides the venv python
# mode: test   tests/test_eda_spark.py with the real job in Spark local mode on this host (no cluster)
#       smoke  the job on the cluster with 2 cores (same inputs; train is required for the thresholds)
#       full   the job on the cluster with every registered core
# Writes results/eda_spark_<mode>/ and its log next to it. Reads only; changes no cluster service.
set -euo pipefail
MODE="${1:-test}"
PY="${PYSPARK_ENV:-$HOME/venvs/floodmap-eda/bin/python}"  # scripts/cluster/setup_venv.sh
MASTER="${SPARK_MASTER:-spark://beijing.cs.colostate.edu:30176}"
INPUT="${EDA_INPUT_ROOT:-hdfs://beijing.cs.colostate.edu:30161/user/$USER/data/sen1floods11}"
cd "$(dirname "$0")/../.."

export PYSPARK_PYTHON="$PY" PYSPARK_DRIVER_PYTHON="$PY"
if [ "$MODE" = test ]; then
  # The cluster's own PySpark, as spark-submit would put it on the path; Spark runs in local mode.
  PY4J="$(ls "$SPARK_HOME"/python/lib/py4j-*-src.zip | head -1)"
  PYTHONPATH="$PWD:$SPARK_HOME/python:$PY4J${PYTHONPATH:+:$PYTHONPATH}" exec "$PY" -m pytest -q tests/test_eda_spark.py -rs
fi

case "$MODE" in
  smoke) CORES=2 ;;
  full)  CORES="${EDA_TOTAL_CORES:-4}" ;;
  *) echo "unknown mode $MODE (test, smoke, full)" >&2; exit 2 ;;
esac
OUT="results/eda_spark_$MODE"
[ -e "$OUT" ] && { echo "$OUT exists; move it away first" >&2; exit 1; }
mkdir -p results
rm -f floodmap.zip && zip -qr floodmap.zip floodmap -x '*__pycache__*'

# One-core, 2 GB workers: one 1 GB executor per worker leaves room for its Python process.
spark-submit \
  --master "$MASTER" \
  --deploy-mode client \
  --total-executor-cores "$CORES" \
  --executor-cores 1 \
  --executor-memory 1g \
  --driver-memory 1g \
  --conf spark.pyspark.python="$PY" \
  --conf spark.pyspark.driver.python="$PY" \
  --conf spark.python.worker.reuse=true \
  --py-files floodmap.zip \
  scripts/eda_spark.py --input-root "$INPUT" --out "$OUT" 2>&1 | tee "$OUT.log"

"$PY" -m scripts.compare_eda artifacts/eda "$OUT"
