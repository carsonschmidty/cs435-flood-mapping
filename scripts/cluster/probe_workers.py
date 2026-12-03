"""Tiny Spark job: can every executor run the EDA venv? Reads no data, writes nothing.

    spark-submit --master spark://HOST:PORT --total-executor-cores 4 --executor-cores 1 \
        --executor-memory 512m --conf spark.pyspark.python=$VENV/bin/python scripts/cluster/probe_workers.py

Runs a few dozen one-line tasks; each reports its host, interpreter and the
versions of the packages the EDA job imports on executors.
"""

from __future__ import annotations

import socket
import sys
import time


def probe(_):
    import importlib

    versions = {}
    for name in ("numpy", "pandas", "pyarrow", "rasterio"):
        try:
            versions[name] = importlib.import_module(name).__version__
        except Exception as error:  # report, do not fail: the point is to see what is missing where
            versions[name] = f"MISSING ({type(error).__name__})"
    time.sleep(0.5)  # spread tasks over executors
    return socket.gethostname(), sys.executable, sys.version.split()[0], tuple(sorted(versions.items()))


def main() -> int:
    from pyspark.sql import SparkSession

    spark = SparkSession.builder.appName("floodmap-probe-workers").getOrCreate()
    sc = spark.sparkContext
    try:
        time.sleep(5)  # let executors register
        infos = sc._jsc.sc().statusTracker().getExecutorInfos()  # the driver is listed too
        hosts = sorted(f"{info.host()}:{info.port()}" for info in infos)
        print(f"spark {spark.version}, master {sc.master}, default parallelism {sc.defaultParallelism}")
        print(f"driver + executors: {len(hosts)} -> {hosts}")
        results = sorted(set(sc.parallelize(range(48), 48).map(probe).collect()))
    finally:
        spark.stop()
    ok = True
    for host, executable, version, versions in results:
        missing = [name for name, value in versions if value.startswith("MISSING")]
        ok &= not missing
        print(f"{host}: {executable} (Python {version}) " + ", ".join(f"{n} {v}" for n, v in versions))
    print(f"{len({r[0] for r in results})} executor host(s); {'all packages present' if ok else 'PACKAGES MISSING'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
