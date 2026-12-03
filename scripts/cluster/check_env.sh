#!/usr/bin/env bash
# Read-only check of a CSU standalone Spark + HDFS environment for the EDA job.
#     ssh <host> 'bash -s' < scripts/cluster/check_env.sh
# Changes nothing: it only prints versions, paths, and HDFS listings.
set -u
HDFS="${HDFS:-hdfs://beijing.cs.colostate.edu:30161}"
section() { printf '\n== %s ==\n' "$1"; }

section host
hostname; uname -sr; echo "user=$USER home=$HOME"
df -h "$HOME" | tail -1
mount | grep -E " on $HOME( |/)| on /s/" | head -3

section java
java -version 2>&1 | head -1 || echo "no java on PATH"

section spark
echo "SPARK_HOME=${SPARK_HOME:-unset}  HADOOP_HOME=${HADOOP_HOME:-unset}"
command -v spark-submit || echo "spark-submit not on PATH"
spark-submit --version 2>&1 | grep -E "version|Using Scala" | head -3
for f in "${SPARK_HOME:-/nonexistent}/conf/workers" "${SPARK_HOME:-/nonexistent}/conf/slaves"; do
  [ -f "$f" ] && { echo "$f:"; grep -v '^#' "$f" | sed '/^$/d'; }
done
echo "spark-env PYSPARK_PYTHON: $(grep -h PYSPARK_PYTHON "${SPARK_HOME:-/nonexistent}"/conf/spark-env.sh 2>/dev/null | head -2)"

section python
for py in python3 "$HOME"/venvs/*/bin/python "$HOME"/.venv*/bin/python; do
  [ -x "$(command -v "$py" 2>/dev/null)" ] || continue
  echo "-- $py"
  "$py" - <<'EOF' 2>&1
import importlib, sys
print("python", sys.version.split()[0])
for name in ("numpy", "pandas", "pyarrow", "rasterio", "scipy", "pyspark", "matplotlib", "pytest"):
    try:
        print(f"  {name} {importlib.import_module(name).__version__}")
    except Exception as error:
        print(f"  {name} MISSING ({type(error).__name__})")
EOF
done

section hdfs
command -v hdfs || echo "hdfs not on PATH"
hdfs dfs -df -h "$HDFS/" 2>&1 | tail -2
hdfs dfs -ls "$HDFS/user/$USER" 2>&1 | head -20
hdfs dfs -ls "$HDFS/user/$USER/data/sen1floods11/v1.1" 2>&1 | head -5

section repo
ls -d "$HOME"/cs435-flood-mapping* 2>/dev/null || echo "no checkout under \$HOME"
