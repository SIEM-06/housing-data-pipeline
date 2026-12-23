# When DuckDB stops being enough

This project runs on one laptop, and that is the right size for it. This note explains why, what I measured, and what would change if the data grew.

## What I measured

| Engine | Work | Wall time | Source |
|---|---|---|---|
| DuckDB 2.0.1, in-process | all four marts over 21,419 rows | 0.11 to 0.14 s across runs | `reports/run_manifest.json` (0.17 s in the latest run, on a busy machine) |
| PySpark 4.3.0, `local[2]` | one mart (zipcode aggregation) | 15 to 34 s across runs | `reports/spark_check.md` |

The Spark job produced the same 70 rows, the same ranking and identical values (largest absolute difference 0). Nearly all of its time is JVM and session start-up; the machine was also shared with other jobs, which explains the spread. The comparison is not "DuckDB is faster than Spark". It is that at this size a cluster engine buys nothing and costs start-up time, a JVM and an extra dependency.

I ran Spark only in local mode on this one machine. I have not run this job on a cluster.

## Why DuckDB is the right-sized choice here

- The clean layer is 21,419 rows and about 1 MB of Parquet. It fits in memory thousands of times over.
- DuckDB reads Parquet in place, is columnar and vectorised, and runs inside the Python process: nothing to deploy, secure or pay for.
- The SQL is plain ANSI with window functions; it moves to another engine with small changes (`MEDIAN`, `getvariable`).

## When the trade flips

Rules of thumb, not measurements of mine:

- **Data no longer fits one machine's disk or memory comfortably** (hundreds of GB and up), or it arrives continuously and must be processed in parallel.
- **Many people or jobs query at the same time.** DuckDB is one process; a warehouse handles concurrency, access control and auditing.
- **Jobs need to survive machine failure** or be scheduled, retried and monitored by a platform.
- **The data already lives in a cloud warehouse or lake** and moving it to a laptop is the expensive part.

Before reaching for a cluster there is a middle step: a bigger single machine running DuckDB against Parquet in object storage goes a long way.

## Mapping to managed cloud services

A design mapping. **Nothing here was deployed**; service names are the standard offerings as I know them.

| Stage | In this repo | AWS | Google Cloud | What changes in the code |
|---|---|---|---|---|
| Landing and lake storage | `data/`, `lake/*.parquet` | S3 | Cloud Storage | paths become `s3://` or `gs://`; partition `clean/` by sale month |
| Ingest and clean | pandas + pandera | Glue or EMR (Spark) | Dataproc or Dataflow | `transforms.py` logic rewritten as Spark DataFrame code; schemas stay as contracts |
| Comparable sales | NumPy, one search per day | Glue or EMR with a spatial join | Dataproc, BigQuery GIS | search per sale month and region instead of the whole county |
| SQL marts | DuckDB + `sql/*.sql` | Athena | BigQuery | SQL files reused with dialect edits; outputs become tables |
| Large-scale transforms | `spark/zipcode_price_per_sqm.py` | EMR, Databricks | Dataproc, Databricks | master URL and storage paths only |
| Orchestration | `housing-pipeline run`, Makefile | Step Functions, MWAA (Airflow) | Cloud Composer, Workflows | each stage becomes a task; the manifest becomes task metadata |
| Training and tracking | scikit-learn, XGBoost, local MLflow | SageMaker, managed MLflow | Vertex AI | tracking URI and artefact store |
| Serving | FastAPI + Dockerfile | ECS, App Runner | Cloud Run | container deploy; autoscaling; model pulled from a registry |
| Secrets | `HOUSING_API_KEY` env var | Secrets Manager | Secret Manager | secret injected as an env var at deploy time; code unchanged |
| Data quality | pandera, `reports/data_quality.md` | same, results to CloudWatch | same, results to Cloud Monitoring | failures page someone instead of exiting non-zero |

## What I would keep at any scale

- Layer boundaries with explicit contracts.
- Counting rows in and out of every step.
- SQL in versioned files.
- Evaluating on later data than the model was trained on.
- Secrets outside the repository.

## What the Spark module shows

`spark/zipcode_price_per_sqm.py` reads the same clean Parquet and produces the same columns as `sql/01_zipcode_price_per_sqm.sql`. `make spark` runs it and compares the result with the DuckDB mart, failing if they differ. It needs Java 17 or newer. One practical note: PySpark 4.3 warns that it does not fully support pandas 3 yet; the job only uses Spark DataFrames and collects 70 rows, and it ran without problems.
