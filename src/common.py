"""Спільні утиліти: SparkSession, завантаження й валідація даних, вимір часу, журнал виконання."""
import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import (col, concat_ws, expr, lit, lpad, make_timestamp, to_date, when)
from pyspark.sql.types import DateType, TimestampType

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / 'data'
OUTPUT_DIR = ROOT / 'output'
DOCS_DIR = ROOT / 'docs'
LOG_DIR = DOCS_DIR / 'logs'
FIG_DIR = DOCS_DIR / 'figures'
METRICS_FILE = DOCS_DIR / 'metrics.json'

# Колонки часу у форматі hhmm (число, 2400 = північ наступної доби)
HHMM_COLS = ['CRS_DEP_TIME', 'DEP_TIME', 'WHEELS_OFF', 'WHEELS_ON', 'CRS_ARR_TIME', 'ARR_TIME']
CRITICAL_COLS = ['FL_DATE', 'OP_CARRIER', 'ORIGIN', 'DEST', 'CRS_DEP_TIME', 'CANCELLED', 'DISTANCE']


# ----------------------------------------------------------------------------- журнал
class Tee:
    """Дублює stdout у файл журналу рівня — з нього формуються «скріншоти» результатів."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = open(path, 'w', encoding='utf-8')
        self.stdout = sys.stdout

    def write(self, s):
        self.stdout.write(s)
        self.file.write(s)

    def flush(self):
        self.stdout.flush()
        self.file.flush()


def start_log(level_name: str) -> Tee:
    tee = Tee(LOG_DIR / f'{level_name}.log')
    sys.stdout = tee
    return tee


def section(title: str):
    print('\n' + '=' * 80 + f'\n{title}\n' + '=' * 80, flush=True)


# ----------------------------------------------------------------------------- метрики
TIMINGS = {}


@contextmanager
def timed(name: str):
    t0 = time.perf_counter()
    yield
    dt = time.perf_counter() - t0
    TIMINGS[name] = round(dt, 3)
    print(f'[time] {name}: {dt:.2f} s', flush=True)


def save_metrics(level: str, data: dict):
    METRICS_FILE.parent.mkdir(parents=True, exist_ok=True)
    allm = json.loads(METRICS_FILE.read_text(encoding='utf-8')) if METRICS_FILE.exists() else {}
    allm[level] = {**data, 'timings': dict(TIMINGS)}
    METRICS_FILE.write_text(json.dumps(allm, ensure_ascii=False, indent=1, default=str), encoding='utf-8')


def show_str(df: DataFrame, n: int = 20, truncate: bool = True) -> None:
    df.show(n, truncate=truncate)
    sys.stdout.flush()


def explain_str(df: DataFrame, mode: str = 'formatted') -> str:
    # explain() пише напряму в stdout JVM-процесу Python; беремо текст плану через Java API
    return df._jdf.queryExecution().explainString(
        df.sparkSession._jvm.org.apache.spark.sql.execution.ExplainMode.fromString(mode))


# ----------------------------------------------------------------------------- Spark
def create_spark(app_name: str = 'AirlineAnalysis') -> SparkSession:
    spark = (SparkSession.builder
             .appName(app_name)
             .master(os.environ.get('SPARK_MASTER', 'local[*]'))
             .config('spark.sql.adaptive.enabled', 'true')
             .config('spark.serializer', 'org.apache.spark.serializer.KryoSerializer')
             .config('spark.driver.memory', os.environ.get('SPARK_DRIVER_MEMORY', '4g'))
             .config('spark.sql.session.timeZone', 'UTC')
             .config('spark.sql.shuffle.partitions', os.environ.get('SPARK_SHUFFLE_PARTITIONS', '16'))
             .config('spark.ui.showConsoleProgress', 'false')
             .getOrCreate())
    spark.sparkContext.setLogLevel('ERROR')
    return spark


def data_file(year: int = 2018) -> Path:
    for name in (f'{year}.csv', f'{year}.csv.gz'):
        p = DATA_DIR / name
        if p.exists():
            return p
    raise FileNotFoundError(f'Не знайдено data/{year}.csv або data/{year}.csv.gz')


def load_raw(spark: SparkSession, year: int = 2018) -> DataFrame:
    """CSV з header=true, inferSchema=true; порожня службова колонка в кінці файлу відкидається."""
    df = (spark.read
          .option('header', 'true')
          .option('inferSchema', 'true')
          .option('dateFormat', 'yyyy-MM-dd')
          .csv(str(data_file(year))))
    junk = [c for c in df.columns if c.lower().startswith('unnamed') or c.startswith('_c')]
    return df.drop(*junk)


def hhmm_to_timestamp(date_col: str, hhmm_col: str):
    """hhmm (напр. 1512.0) + дата рейсу -> TimestampType. 2400 трактується як 00:00 наступної доби."""
    hhmm = col(hhmm_col).cast('int')
    hours = (hhmm / 100).cast('int')
    minutes = hhmm % 100
    valid = hhmm.isNotNull() & (hhmm >= 0) & (hhmm <= 2400) & (minutes < 60)
    ts = make_timestamp(expr(f'year({date_col})'), expr(f'month({date_col})'), expr(f'day({date_col})'),
                        when(hours == 24, 0).otherwise(hours), minutes, lit(0))
    return when(valid, when(hours == 24, ts + expr('INTERVAL 1 DAY')).otherwise(ts))


def prepare(df: DataFrame) -> DataFrame:
    """Типізація: FL_DATE -> DateType, hhmm-колонки -> додаткові *_TS типу TimestampType."""
    if not isinstance(df.schema['FL_DATE'].dataType, DateType):
        df = df.withColumn('FL_DATE', to_date(col('FL_DATE').cast('string').substr(1, 10), 'yyyy-MM-dd'))
    for c in ('DEP_TIME', 'ARR_TIME', 'CRS_DEP_TIME'):
        if c in df.columns:
            df = df.withColumn(c.replace('_TIME', '_TS'), hhmm_to_timestamp('FL_DATE', c))
    return df


def validate(df: DataFrame, year: int = 2018) -> dict:
    """Перевірка null у критичних колонках, коректності дат, часу hhmm і числових значень."""
    from pyspark.sql import functions as F
    checks = [F.count(F.lit(1)).alias('rows')]
    checks += [F.sum(F.col(c).isNull().cast('int')).alias(f'null_{c}') for c in CRITICAL_COLS if c in df.columns]
    checks += [
        F.sum((F.year('FL_DATE') != year).cast('int')).alias('date_out_of_year'),
        F.min('FL_DATE').alias('date_min'), F.max('FL_DATE').alias('date_max'),
        F.sum(((F.col('DEP_TIME') < 0) | (F.col('DEP_TIME') > 2400) | (F.col('DEP_TIME') % 100 >= 60)).cast('int')).alias('bad_dep_time'),
        F.sum((F.col('DISTANCE') <= 0).cast('int')).alias('bad_distance'),
        F.sum((F.abs(F.col('DEP_DELAY')) > 3000).cast('int')).alias('bad_dep_delay'),
        F.sum(((F.col('CANCELLED') == 0) & F.col('DEP_DELAY').isNull()).cast('int')).alias('not_cancelled_no_dep_delay'),
        F.sum(((F.col('CANCELLED') == 1) & F.col('DEP_DELAY').isNotNull()).cast('int')).alias('cancelled_with_dep_delay'),
        F.sum((~F.col('CANCELLED').isin(0, 1)).cast('int')).alias('bad_cancelled_flag'),
        F.sum((F.col('ORIGIN') == F.col('DEST')).cast('int')).alias('origin_eq_dest'),
    ]
    return df.agg(*checks).first().asDict()


def clean(df: DataFrame) -> DataFrame:
    """Відкидає рядки з некритичними, але некоректними значеннями (дата поза роком, від’ємна відстань тощо)."""
    from pyspark.sql import functions as F
    return df.filter(F.col('FL_DATE').isNotNull() & F.col('OP_CARRIER').isNotNull() & F.col('ORIGIN').isNotNull()
                     & F.col('DEST').isNotNull() & (F.col('DISTANCE') > 0)
                     & (F.col('DEP_DELAY').isNull() | (F.abs(F.col('DEP_DELAY')) <= 3000)))


def load_flights(spark: SparkSession, year: int = 2018) -> DataFrame:
    """Повний пайплайн для рівнів 2–3: CSV -> типізація -> очищення. Схему першого читання зберігаємо, щоб не повторювати inferSchema."""
    cache_dir = OUTPUT_DIR / f'_clean_{year}.parquet'
    if cache_dir.exists():
        return spark.read.parquet(str(cache_dir))
    df = clean(prepare(load_raw(spark, year)))
    df.write.mode('overwrite').parquet(str(cache_dir))
    return spark.read.parquet(str(cache_dir))


def ensure_dirs():
    for d in (OUTPUT_DIR, LOG_DIR, FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)
