"""Рівень 2 (стандартний): складні агрегації з JOIN, часовий аналіз і heat map місяць × день тижня."""
import builtins
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from pyspark.sql import SparkSession
from pyspark.sql.functions import *
from pyspark.sql.types import *
from pyspark.sql.window import Window

from common import (FIG_DIR, create_spark, ensure_dirs, explain_str, load_flights, save_metrics, section, show_str,
                    start_log, timed)

LEVEL_START = time.perf_counter()
ensure_dirs()
start_log('level2_standard')
M = {}
spark = create_spark('AirlineAnalysis')

section('Підготовка даних')
with timed('2.0 load (CSV -> clean parquet)'):
    flights = load_flights(spark).cache()
    n = flights.count()
print(f'Записів після валідації та очищення: {n:,}')

# ============================================================================ 2.1
section('Завдання 2.1. Складні агрегації по аеропортах')
# Вильоти рахуються за аеропортом відправлення (ORIGIN), прибуття — за аеропортом призначення (DEST); дві агрегації поєднує JOIN
departures = (flights.groupBy(col('ORIGIN').alias('airport_code'))
              .agg(count('*').alias('departures'),
                   round(avg('DEP_DELAY'), 2).alias('avg_dep_delay'),
                   round(100 * avg('CANCELLED'), 2).alias('cancellation_rate'),
                   round(100 * avg(when(col('DEP_DELAY') > 15, 1).when(col('DEP_DELAY').isNotNull(), 0)), 1).alias('pct_dep_delayed_15')))
arrivals = (flights.groupBy(col('DEST').alias('airport_code'))
            .agg(count('*').alias('arrivals'),
                 max('ARR_DELAY').alias('max_arr_delay'),
                 round(avg('ARR_DELAY'), 2).alias('avg_arr_delay')))
airport_stats = (departures.join(arrivals, 'airport_code', 'full_outer')
                 .na.fill(0, ['departures', 'arrivals'])
                 .withColumn('total_flights', col('departures') + col('arrivals'))
                 .select('airport_code', 'total_flights', 'departures', 'arrivals', 'avg_dep_delay', 'max_arr_delay',
                         'cancellation_rate', 'avg_arr_delay', 'pct_dep_delayed_15')
                 .orderBy(desc('total_flights')))
print('План запиту (formatted, скорочено):')
plan = explain_str(airport_stats, 'formatted')
print('\n'.join(plan.split('\n\n')[0].splitlines()[:40]))
with timed('2.1 airport aggregation + join'):
    top20 = airport_stats.limit(20).collect()
show_str(airport_stats.select('airport_code', 'total_flights', 'avg_dep_delay', 'max_arr_delay', 'cancellation_rate'), 20)
print('Додаткові показники для тих самих аеропортів:')
show_str(airport_stats.select('airport_code', 'departures', 'arrivals', 'avg_arr_delay', 'pct_dep_delayed_15'), 20)
n_airports = airport_stats.count()
print(f'Аеропортів усього: {n_airports}; частка топ-20 у всіх рейсах: '
      f'{builtins.sum(r.total_flights for r in top20) / (2 * n):.1%}')
M['airports'] = {'n': n_airports, 'top20': [r.asDict() for r in top20],
                 'top20_share': builtins.sum(r.total_flights for r in top20) / (2 * n)}

# найвищий відсоток скасувань серед великих аеропортів
big = airport_stats.filter(col('departures') >= 10_000)
worst_cancel = big.orderBy(desc('cancellation_rate')).limit(5)
print('Найвищий відсоток скасувань (аеропорти з ≥ 10 000 вильотів):')
show_str(worst_cancel.select('airport_code', 'departures', 'cancellation_rate', 'avg_dep_delay'), 5)
M['airports']['worst_cancel'] = [r.asDict() for r in worst_cancel.collect()]
cancel_codes = (flights.filter(col('CANCELLED') == 1).groupBy('CANCELLATION_CODE').count()
                .withColumn('pct', round(100 * col('count') / sum('count').over(Window.partitionBy()), 1))
                .withColumn('reason', expr("CASE CANCELLATION_CODE WHEN 'A' THEN 'Авіакомпанія' WHEN 'B' THEN 'Погода' "
                                           "WHEN 'C' THEN 'Національна авіасистема (NAS)' WHEN 'D' THEN 'Безпека' END"))
                .orderBy(desc('count')))
print('Причини скасувань (CANCELLATION_CODE):')
show_str(cancel_codes, 5, truncate=False)
M['cancel_codes'] = [r.asDict() for r in cancel_codes.collect()]

# ============================================================================ 2.2
section('Завдання 2.2. Часовий аналіз')
# day_of_week: понеділок = 1 … неділя = 7 (dayofweek() у Spark: неділя = 1, субота = 7)
# hour: з DEP_TIME у форматі hhmm; 2400 = 00 год
timed_df = (flights
            .withColumn('month', month('FL_DATE'))
            .withColumn('day_of_week', ((dayofweek('FL_DATE') + 5) % 7) + 1)
            .withColumn('hour', when(col('DEP_TIME').isNotNull(), (floor(col('DEP_TIME') / 100) % 24).cast('int')))
            .cache())
show_str(timed_df.select('FL_DATE', date_format('FL_DATE', 'EEEE').alias('weekday_name'), 'day_of_week', 'month',
                         'DEP_TIME', 'hour', 'DEP_TS'), 10)
chk = timed_df.select('FL_DATE', 'day_of_week').filter(col('FL_DATE').isin('2018-01-01', '2018-01-07')).distinct().collect()
print('Перевірка: 2018-01-01 — понеділок, 2018-01-07 — неділя ->', sorted((str(r.FL_DATE), r.day_of_week) for r in chk))
null_hours = timed_df.filter(col('hour').isNull()).count()
print(f"Рейсів без DEP_TIME (скасовані, hour = NULL): {null_hours:,}")

# --- середня кількість рейсів по місяцях: загальна кількість і в середньому за день
monthly = (timed_df.groupBy('month')
           .agg(count('*').alias('flights'), count_distinct('FL_DATE').alias('days'),
                round(avg('DEP_DELAY'), 2).alias('avg_dep_delay'), round(100 * avg('CANCELLED'), 2).alias('cancel_rate'))
           .withColumn('avg_flights_per_day', round(col('flights') / col('days'), 0))
           .orderBy('month'))
with timed('2.2 monthly'):
    show_str(monthly, 12)
mrows = monthly.collect()
print(f'Середня кількість рейсів на місяць: {builtins.sum(r.flights for r in mrows) / 12:,.0f}; '
      f'найбільше рейсів на день — місяць {builtins.max(mrows, key=lambda r: r.avg_flights_per_day).month}, '
      f'найменше — місяць {builtins.min(mrows, key=lambda r: r.avg_flights_per_day).month}')
M['monthly'] = [r.asDict() for r in mrows]

# --- день тижня: 2018 рік має 53 понеділки, тому порівнюємо середню кількість рейсів на один такий день
dow = (timed_df.groupBy('day_of_week')
       .agg(count('*').alias('flights'), count_distinct('FL_DATE').alias('days'), round(avg('DEP_DELAY'), 2).alias('avg_dep_delay'))
       .withColumn('avg_flights_per_day', round(col('flights') / col('days'), 0))
       .orderBy('day_of_week'))
show_str(dow, 7)
drows = dow.collect()
names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
busiest = builtins.max(drows, key=lambda r: r.avg_flights_per_day)
busiest_total = builtins.max(drows, key=lambda r: r.flights)
print(f'Найбільш завантажений день тижня: {names[busiest.day_of_week - 1]} '
      f'({busiest.avg_flights_per_day:,.0f} рейсів у середньому за день); за загальною кількістю — {names[busiest_total.day_of_week - 1]}')
M['dow'] = [r.asDict() for r in drows]
M['busiest_day'] = names[busiest.day_of_week - 1]
M['busiest_day_total'] = names[busiest_total.day_of_week - 1]

# --- година вильоту: кількість рейсів — за фактичною годиною (hour з DEP_TIME);
#     затримки — за плановою годиною (CRS_DEP_TIME), бо фактична година сама зсувається через затримку
by_actual = timed_df.filter(col('hour').isNotNull()).groupBy('hour').agg(count('*').alias('flights'))
by_sched = (timed_df.withColumn('sched_hour', (floor(col('CRS_DEP_TIME') / 100) % 24).cast('int'))
            .groupBy(col('sched_hour').alias('hour'))
            .agg(count('*').alias('scheduled'), round(avg('DEP_DELAY'), 2).alias('avg_dep_delay'),
                 round(100 * avg((col('DEP_DELAY') > 15).cast('int')), 1).alias('pct_delayed_15'),
                 round(100 * avg('CANCELLED'), 2).alias('cancel_rate')))
hourly = by_actual.join(by_sched, 'hour', 'full_outer').na.fill(0, ['flights', 'scheduled']).orderBy('hour')
hrows = hourly.collect()
show_str(hourly, 24)
M['hourly'] = [r.asDict() for r in hrows]

# --- heat map: місяць × день тижня
heat = (timed_df.groupBy('month').pivot('day_of_week', list(range(1, 8))).count().orderBy('month'))
for i, nme in enumerate(names, 1):
    heat = heat.withColumnRenamed(str(i), nme)
heat = heat.na.fill(0)
with timed('2.2 heat map pivot'):
    hm = heat.collect()
print('\nHeat map: кількість рейсів, місяць × день тижня\n')
print('Month | ' + ' | '.join(f'{n_:>7}' for n_ in names))
print('------|-' + '-|-'.join('-' * 7 for _ in names))
for r in hm:
    print(f'{r.month:>5} | ' + ' | '.join(f'{r[n_]:>7,}'.replace(',', ' ') for n_ in names))
M['heatmap'] = [r.asDict() for r in hm]
# кількість понеділків, вівторків … у місяці різна (4 або 5), тому додатково — середня кількість рейсів на один день
heat_avg = (timed_df.groupBy('month', 'day_of_week').agg((count('*') / count_distinct('FL_DATE')).alias('per_day'))
            .groupBy('month').pivot('day_of_week', list(range(1, 8))).agg(round(first('per_day'), 0)).orderBy('month'))
hm_avg = heat_avg.collect()
print('\nСередня кількість рейсів на один день, місяць × день тижня\n')
print('Month | ' + ' | '.join(f'{n_:>7}' for n_ in names))
print('------|-' + '-|-'.join('-' * 7 for _ in names))
for r in hm_avg:
    print(f'{r.month:>5} | ' + ' | '.join(f'{r[str(i)] or 0:>7,.0f}'.replace(',', ' ') for i in range(1, 8)))
M['heatmap_avg'] = [{names[i - 1]: r[str(i)] for i in range(1, 8)} | {'month': r.month} for r in hm_avg]

# --- графіки
mat = np.array([[r[str(i)] or 0 for i in range(1, 8)] for r in hm_avg], float)
mat_cnt = np.array([[r[n_] for n_ in names] for r in hm], float)
mon_names = ['Січ', 'Лют', 'Бер', 'Кві', 'Тра', 'Чер', 'Лип', 'Сер', 'Вер', 'Жов', 'Лис', 'Гру']
fig, ax = plt.subplots(figsize=(8, 6.2))
im = ax.imshow(mat, cmap='YlOrRd', aspect='auto')
ax.set_xticks(range(7), ['Пн', 'Вт', 'Ср', 'Чт', 'Пт', 'Сб', 'Нд']); ax.set_yticks(range(12), mon_names)
for i in range(12):
    for j in range(7):
        ax.text(j, i, f'{mat_cnt[i, j] / 1000:.1f}k\n{mat[i, j]:,.0f}'.replace(',', ' '), ha='center', va='center', fontsize=7,
                color='white' if mat[i, j] > mat.min() + 0.7 * (mat.max() - mat.min()) else 'black')
fig.colorbar(im, ax=ax, label='Рейсів у середньому за день')
ax.set_title('Рейси: місяць × день тижня (2018)\nвсього за місяць (тис.) / у середньому за один день', fontsize=10)
fig.tight_layout(); fig.savefig(FIG_DIR / 'heatmap_month_dow.png', dpi=150); plt.close(fig)

fig, ax1 = plt.subplots(figsize=(9, 4.2))
hh = [r.hour for r in hrows]
ax1.bar(hh, [r.scheduled / 1000 for r in hrows], color='#9DB9D9', label='Рейсів за розкладом, тис.')
ax1.set_xlabel('Планова година вильоту'); ax1.set_ylabel('Рейсів, тис.'); ax1.set_xticks(range(0, 24, 2))
ax2 = ax1.twinx()
ax2.plot(hh, [r.pct_delayed_15 or 0 for r in hrows], color='#D1495B', marker='o', ms=3, label='Затримка > 15 хв, %')
ax2.set_ylabel('Рейсів із затримкою > 15 хв, %')
h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, loc='upper left', fontsize=8)
ax1.set_title('Рейси і частка затримок за плановою годиною вильоту')
fig.tight_layout(); fig.savefig(FIG_DIR / 'hourly.png', dpi=150); plt.close(fig)

fig, ax1 = plt.subplots(figsize=(9, 4.2))
ax1.bar(range(1, 13), [r.avg_flights_per_day for r in mrows], color='#1F6FB2', label='Рейсів на день')
ax1.set_xticks(range(1, 13), mon_names); ax1.set_ylabel('Рейсів у середньому за день')
ax1.set_ylim(builtins.min(r.avg_flights_per_day for r in mrows) * 0.9, builtins.max(r.avg_flights_per_day for r in mrows) * 1.03)
ax2 = ax1.twinx(); ax2.plot(range(1, 13), [r.avg_dep_delay for r in mrows], color='#D1495B', marker='o', label='Середня затримка вильоту')
ax2.set_ylabel('Середня затримка вильоту, хв')
h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, loc='upper left', fontsize=8); ax1.set_title('Рейси та затримки за місяцями')
fig.tight_layout(); fig.savefig(FIG_DIR / 'monthly.png', dpi=150); plt.close(fig)
print('\n[збережено] docs/figures/heatmap_month_dow.png, hourly.png, monthly.png')

M['level_seconds'] = builtins.round(time.perf_counter() - LEVEL_START, 1)
print(f'\nЧас виконання рівня 2: {M["level_seconds"]} с')
save_metrics('level2', M)
spark.stop()
