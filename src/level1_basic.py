"""Рівень 1 (базовий): SparkSession, завантаження й огляд, select/filter, Spark SQL, Parquet з партиціонуванням."""
import builtins
import time

from pyspark.sql import SparkSession
from pyspark.sql.functions import *
from pyspark.sql.types import *
from pyspark.sql.window import Window

from common import (OUTPUT_DIR, TIMINGS, ensure_dirs, explain_str, prepare, save_metrics, section, show_str, start_log, timed,
                    validate)

LEVEL_START = time.perf_counter()
ensure_dirs()
start_log('level1_basic')
M = {}

# ============================================================================ 1.1
section('Завдання 1.1. Налаштування середовища')
with timed('1.1 create SparkSession'):
    from common import create_spark
    spark = create_spark('AirlineAnalysis')
sc = spark.sparkContext
print(f'Spark Version: {spark.version}')
print(f'Available Cores: {sc.defaultParallelism}')
print(f"spark.sql.adaptive.enabled = {spark.conf.get('spark.sql.adaptive.enabled')}")
print(f"spark.serializer = {spark.conf.get('spark.serializer')}")
print('SparkSession successfully created')
M['spark'] = {'version': spark.version, 'cores': sc.defaultParallelism, 'app': sc.appName}

# ============================================================================ 1.2
section('Завдання 1.2. Завантаження та огляд даних')
from common import data_file, load_raw
print(f'Файл: data/{data_file().name}')
with timed('1.2 read CSV (header, inferSchema)'):
    raw = load_raw(spark)
with timed('1.2 count'):
    n_raw = raw.count()
df = prepare(raw).cache()
print('Схема даних:')
df.printSchema()
print('Перші 20 рядків:')
show_str(df.select(*raw.columns[:12]), 20)
print(f'Загальна кількість записів: {n_raw:,}')
print(f'Колонки ({len(df.columns)}): {df.columns}')

ts_cols = [f.name for f in df.schema.fields if isinstance(f.dataType, (DateType, TimestampType))]
checks = {
    'columns >= 20': len(raw.columns) >= 20,
    'rows > 1,000,000': n_raw > 1_000_000,
    'date/time columns have DateType/TimestampType': isinstance(df.schema['FL_DATE'].dataType, DateType)
    and all(isinstance(df.schema[c].dataType, TimestampType) for c in ts_cols if c.endswith('_TS')),
}
print('\nОбов’язкові перевірки:')
for k, v in checks.items():
    print(f"  [{'OK' if v else 'FAIL'}] {k}")
print(f'  Колонки дати/часу: ' + ', '.join(f'{c} ({df.schema[c].dataType.simpleString()})' for c in ts_cols))
assert all(checks.values()), checks

print('\nВалідація даних (null, дати, некоректні значення):')
with timed('1.2 validation'):
    v = validate(df)
for k, val in v.items():
    print(f'  {k:<28} {val}')
M['load'] = {'rows': n_raw, 'columns': len(raw.columns), 'column_names': raw.columns, 'validation': v,
             'date_time_cols': {c: df.schema[c].dataType.simpleString() for c in ts_cols}}

# ============================================================================ 1.3
section('Завдання 1.3. Базові операції відбору')
cols = ['FL_DATE', 'OP_CARRIER', 'ORIGIN', 'DEST', 'DEP_DELAY', 'ARR_DELAY', 'DISTANCE']
jfk_delayed = (df.select(*cols)
               .filter(col('ORIGIN') == 'JFK')
               .filter(col('DEP_DELAY') > 15))
show_str(jfk_delayed, 50)
with timed('1.3 select+filter count'):
    n_jfk_delayed = jfk_delayed.count()
n_jfk = df.filter(col('ORIGIN') == 'JFK').count()
print(f'Рейсів з JFK: {n_jfk:,}; із затримкою вильоту > 15 хв: {n_jfk_delayed:,} ({n_jfk_delayed / n_jfk:.1%})')
assert jfk_delayed.columns == cols
chk = jfk_delayed.agg(min('DEP_DELAY').alias('min_delay'), count_distinct('ORIGIN').alias('origins')).first()
print(f'Перевірка фільтрів: мінімальна затримка {chk.min_delay} (> 15), аеропортів відправлення: {chk.origins} (лише JFK)')
M['select'] = {'jfk_total': n_jfk, 'jfk_delayed': n_jfk_delayed, 'min_delay': chk.min_delay}

# ============================================================================ 1.4
section('Завдання 1.4. SQL інтеграція')
df.createOrReplaceTempView('flights')
sql = spark.sql


def run_sql(title, q, n=20):
    print(f'\n--- {title}\n{q.strip()}')
    t0 = time.perf_counter()
    res = sql(q)
    show_str(res, n)
    print(f'[time] {time.perf_counter() - t0:.2f} s')
    return res


run_sql('Приклад: загальна кількість рейсів', 'SELECT COUNT(*) AS total_flights FROM flights')

# ---- Рівень А
r = run_sql('А1. Кількість унікальних авіакомпаній', 'SELECT COUNT(DISTINCT OP_CARRIER) AS unique_carriers FROM flights')
M['sql_unique_carriers'] = r.first()[0]
top5 = run_sql('А2–А3. Топ-5 авіакомпаній за кількістю рейсів і частка від загальної кількості', """
SELECT OP_CARRIER,
       COUNT(*)                                                    AS flights,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2)          AS pct_of_total
FROM flights
GROUP BY OP_CARRIER
ORDER BY flights DESC
LIMIT 5""")
M['sql_top5'] = [rw.asDict() for rw in top5.collect()]

# ---- Рівень Б: AVG ігнорує NULL (скасовані рейси без DEP_DELAY); окремо показуємо, скільки рейсів увійшло в середнє
carrier_delays_sql = run_sql('Б1. Середні затримки по авіакомпаніях (NULL не враховуються)', """
SELECT OP_CARRIER,
       COUNT(*)                         AS flights,
       COUNT(DEP_DELAY)                 AS flights_with_dep_delay,
       ROUND(AVG(DEP_DELAY), 2)         AS avg_dep_delay,
       ROUND(AVG(ARR_DELAY), 2)         AS avg_arr_delay
FROM flights
GROUP BY OP_CARRIER
ORDER BY avg_dep_delay DESC""", 30)
worst3 = run_sql('Б2. Топ-3 найгірші авіакомпанії за середньою затримкою прибуття', """
SELECT OP_CARRIER, ROUND(AVG(ARR_DELAY), 2) AS avg_arr_delay, COUNT(ARR_DELAY) AS flights
FROM flights
WHERE ARR_DELAY IS NOT NULL
GROUP BY OP_CARRIER
ORDER BY avg_arr_delay DESC
LIMIT 3""")
M['sql_carriers'] = [rw.asDict() for rw in carrier_delays_sql.collect()]
M['sql_worst3'] = [rw.asDict() for rw in worst3.collect()]
orig = run_sql('Б3. Аналогічно для аеропортів відправлення (аеропорти з ≥ 1000 рейсів)', """
SELECT ORIGIN,
       COUNT(*)                   AS flights,
       ROUND(AVG(DEP_DELAY), 2)   AS avg_dep_delay,
       ROUND(AVG(ARR_DELAY), 2)   AS avg_arr_delay
FROM flights
GROUP BY ORIGIN
HAVING COUNT(*) >= 1000
ORDER BY avg_dep_delay DESC
LIMIT 10""")
orig_cnt = run_sql('Б3. Топ-5 аеропортів відправлення за кількістю рейсів', """
SELECT ORIGIN, COUNT(*) AS flights, ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct_of_total
FROM flights GROUP BY ORIGIN ORDER BY flights DESC LIMIT 5""")
M['sql_worst_origins'] = [rw.asDict() for rw in orig.collect()]
M['sql_top_origins'] = [rw.asDict() for rw in orig_cnt.collect()]

# ---- Рівень В
monthly_sql_q = """
SELECT OP_CARRIER,
       MONTH(FL_DATE)            AS month,
       COUNT(*)                  AS flights,
       ROUND(AVG(DEP_DELAY), 2)  AS avg_dep_delay
FROM flights
GROUP BY OP_CARRIER, MONTH(FL_DATE)
ORDER BY OP_CARRIER, month"""
monthly_sql = run_sql('В1. Середня затримка по авіакомпаніях за місяцями', monthly_sql_q, 24)
pivot = run_sql('В1. Те саме у вигляді таблиці авіакомпанія × місяць', """
SELECT * FROM (SELECT OP_CARRIER, MONTH(FL_DATE) AS m, DEP_DELAY FROM flights)
PIVOT (ROUND(AVG(DEP_DELAY), 1) FOR m IN (1,2,3,4,5,6,7,8,9,10,11,12))
ORDER BY OP_CARRIER""", 30)
M['sql_pivot'] = [rw.asDict() for rw in pivot.collect()]
combo = run_sql('В2. Найгірші комбінації авіакомпанія + аеропорт (≥ 500 рейсів)', """
SELECT OP_CARRIER, ORIGIN,
       COUNT(*)                                              AS flights,
       ROUND(AVG(DEP_DELAY), 2)                              AS avg_dep_delay,
       ROUND(100.0 * AVG(CASE WHEN DEP_DELAY > 15 THEN 1 ELSE 0 END), 1) AS pct_delayed_15
FROM flights
WHERE CANCELLED = 0
GROUP BY OP_CARRIER, ORIGIN
HAVING COUNT(*) >= 500
ORDER BY avg_dep_delay DESC
LIMIT 10""")
M['sql_worst_combos'] = [rw.asDict() for rw in combo.collect()]

print('\n--- В3. Порівняння SQL і DataFrame API для запиту В1')
monthly_df = (df.groupBy('OP_CARRIER', month('FL_DATE').alias('month'))
              .agg(count('*').alias('flights'), round(avg('DEP_DELAY'), 2).alias('avg_dep_delay'))
              .orderBy('OP_CARRIER', 'month'))
# плани беремо до виконання: після виконання AQE показує вже фінальний (переоптимізований) план
plan_sql = explain_str(spark.sql(monthly_sql_q), 'simple')
plan_df = explain_str(monthly_df, 'simple')
with timed('1.4 SQL monthly'):
    a = spark.sql(monthly_sql_q).collect()
with timed('1.4 DataFrame monthly'):
    b = monthly_df.collect()
same = a == b
diff = spark.sql(monthly_sql_q).exceptAll(monthly_df).count() + monthly_df.exceptAll(spark.sql(monthly_sql_q)).count()
print(f'Рядків SQL: {len(a)}, DataFrame: {len(b)}; результати ідентичні: {same}; різниця (exceptAll в обидва боки): {diff}')
import re
norm = lambda p: re.sub(r'#\d+L?|plan_id=\d+', '', p)
print('Фізичні плани SQL і DataFrame однакові (без урахування id виразів):', norm(plan_sql) == norm(plan_df))
print('\nФізичний план (SQL):')
print(plan_sql)
M['sql_vs_df'] = {'rows': len(a), 'identical': same, 'diff': diff, 'same_plan': norm(plan_sql) == norm(plan_df)}

# ============================================================================ 1.5
section('Завдання 1.5. Збереження результатів у Parquet')
spark.conf.set('spark.sql.sources.partitionOverwriteMode', 'dynamic')
to_save = jfk_delayed.withColumn('year', year('FL_DATE')).withColumn('carrier', col('OP_CARRIER'))
with timed('1.5 write parquet'):
    to_save.write.mode('overwrite').partitionBy('year', 'carrier').parquet(str(OUTPUT_DIR))
dirs = sorted(p.relative_to(OUTPUT_DIR.parent).as_posix() for p in (OUTPUT_DIR / 'year=2018').glob('carrier=*'))
print(f'Створено {len(dirs)} партицій:')
for d in dirs:
    files = list((OUTPUT_DIR.parent / d).glob('*.parquet'))
    print(f'  {d}/  ({len(files)} файл(и), {builtins.sum(f.stat().st_size for f in files) / 1024:.1f} KB)')

with timed('1.5 read back'):
    back = spark.read.parquet(str(OUTPUT_DIR))
back.printSchema()
n_back = back.count()
by_carrier_src = {r[0]: r[1] for r in to_save.groupBy('carrier').count().collect()}
by_carrier_back = {r[0]: r[1] for r in back.groupBy('carrier').count().collect()}
cmp_cols = cols
diff_rows = (to_save.select(*cmp_cols).exceptAll(back.select(*cmp_cols)).count()
             + back.select(*cmp_cols).exceptAll(to_save.select(*cmp_cols)).count())
print(f'Записів збережено: {n_jfk_delayed:,}, зчитано: {n_back:,}; кількості по партиціях збігаються: '
      f'{by_carrier_src == by_carrier_back}; рядків, що відрізняються: {diff_rows}')
assert n_back == n_jfk_delayed and by_carrier_src == by_carrier_back and diff_rows == 0
pruned = back.filter(col('carrier') == 'B6')
plan = explain_str(pruned, 'formatted')
pf = [l.strip() for l in plan.splitlines() if 'PartitionFilters' in l]
print(f"Partition pruning (carrier = 'B6'): {pf[0] if pf else 'n/a'}; записів: {pruned.count():,}")
M['parquet'] = {'partitions': dirs, 'saved': n_jfk_delayed, 'read': n_back, 'diff_rows': diff_rows,
                'by_carrier': by_carrier_back, 'partition_filter': pf[0] if pf else None}

M['level_seconds'] = builtins.round(time.perf_counter() - LEVEL_START, 1)
print(f'\nЧас виконання рівня 1: {M["level_seconds"]} с')
save_metrics('level1', M)
spark.stop()
