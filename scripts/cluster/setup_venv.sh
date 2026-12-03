#!/usr/bin/env bash
# Create the Python environment of the Spark EDA job in the (NFS-shared) home directory.
#     bash scripts/cluster/setup_venv.sh [venv path]        # default $HOME/venvs/floodmap-eda
# Installs into the venv only, never globally. PySpark itself is not installed:
# spark-submit puts the cluster's own $SPARK_HOME/python first on the path, so
# the job always runs the PySpark that matches the cluster.
set -euo pipefail
VENV="${1:-$HOME/venvs/floodmap-eda}"
BASE="$(command -v python3)"
echo "base interpreter: $BASE -> $(readlink -f "$BASE") ($("$BASE" -V 2>&1))"
if [ -e "$VENV" ]; then
  echo "$VENV exists; reusing it (nothing is deleted)"
else
  mkdir -p "$(dirname "$VENV")"
  "$BASE" -m venv "$VENV"
fi
"$VENV/bin/python" -m pip install --quiet --upgrade pip
# The job's imports: floodmap.data (numpy, rasterio), floodmap.eda_spark (pandas), mapInPandas (pyarrow).
"$VENV/bin/python" -m pip install --quiet "numpy>=2" "pandas>=2.2" "pyarrow>=15" "rasterio>=1.4" pytest
"$VENV/bin/python" - <<'EOF'
import importlib, sys
print("venv python", sys.version.split()[0], sys.executable)
for name in ("numpy", "pandas", "pyarrow", "rasterio", "pytest"):
    module = importlib.import_module(name)
    print(f"  {name} {module.__version__}")
EOF
echo "venv ready: $VENV/bin/python"
