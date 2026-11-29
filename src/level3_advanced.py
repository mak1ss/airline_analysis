"""Рівень 3 (продвинутий): UDF проти вбудованих функцій, Window Functions і аналіз трендів затримок."""
import builtins
import statistics
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pyspark.sql import SparkSession
from pyspark.sql.functions import *
from pyspark.sql.types import *
from pyspark.sql.window import Window

from common import (FIG_DIR, create_spark, ensure_dirs, explain_str, load_flights, save_metrics, section, show_str,
                    start_log, timed)

LEVEL_START = time.perf_counter()
ensure_dirs()
start_log('level3_advanced')
M = {}
spark = create_spark('AirlineAnalysis')
spark.conf.set('spark.sql.execution.arrow.pyspark.enabled', 'true')

section('Підготовка даних')
with timed('3.0 load'):
    flights = load_flights(spark).select('FL_DATE', 'OP_CARRIER', 'ORIGIN', 'DEP_DELAY', 'ARR_DELAY', 'CANCELLED').cache()
    n = flights.count()
print(f'Записів: {n:,}')

# ============================================================================ 3.1
section('Завдання 3.1. User-Defined Functions')
CATEGORIES = ['No Delay', 'Short Delay', 'Medium Delay', 'Long Delay', 'Extreme Delay']


def categorize_delay(minutes):
    """No Delay ≤ 0; Short 1–15; Medium 16–60; Long 61–180; Extreme > 180. NULL (скасований рейс) -> NULL."""
    if minutes is None:
        return None
    if minutes <= 0:
        return 'No Delay'
    if minutes <= 15:
        return 'Short Delay'
    if minutes <= 60:
        return 'Medium Delay'
    if minutes <= 180:
        return 'Long Delay'
    return 'Extreme Delay'


categorize_delay_udf = udf(categorize_delay, StringType())


@pandas_udf(StringType())
def categorize_delay_pandas(m: pd.Series) -> pd.Series:
    out = pd.Series(np.select([m <= 0, m <= 15, m <= 60, m <= 180, m > 180], CATEGORIES, default=None), index=m.index)
    return out.where(m.notna(), None)


def categorize_builtin(c):
    return (when(c.isNull(), None)
            .when(c <= 0, 'No Delay')
            .when(c <= 15, 'Short Delay')
            .when(c <= 60, 'Medium Delay')
            .when(c <= 180, 'Long Delay')
            .otherwise('Extreme Delay'))


# --- перевірка на граничних значеннях
edge = [(-30.0,), (0.0,), (0.5,), (1.0,), (15.0,), (15.5,), (16.0,), (60.0,), (61.0,), (180.0,), (181.0,), (1500.0,), (None,)]
edge_df = spark.createDataFrame(edge, 'DEP_DELAY double')
edge_res = edge_df.select('DEP_DELAY', categorize_delay_udf('DEP_DELAY').alias('udf'),
                          categorize_builtin(col('DEP_DELAY')).alias('when_otherwise'),
                          categorize_delay_pandas('DEP_DELAY').alias('pandas_udf'))
show_str(edge_res, 20, truncate=False)
rows = edge_res.collect()
expected = [categorize_delay(r.DEP_DELAY) for r in rows]
ok = all(r.udf == r.when_otherwise == r.pandas_udf == e for r, e in zip(rows, expected))
print(f'Усі граничні випадки збігаються в трьох реалізаціях: {ok}')
assert ok

# --- розподіл по категоріях
order = {c: i for i, c in enumerate(CATEGORIES)}
dist = (flights.withColumn('delay_category', categorize_delay_udf('DEP_DELAY'))
        .groupBy('delay_category')
        .agg(count('*').alias('flights'), round(avg('ARR_DELAY'), 1).alias('avg_arr_delay'))
        .withColumn('pct', round(100 * col('flights') / sum('flights').over(Window.partitionBy()), 2))
        .withColumn('ord', coalesce(element_at(create_map(*[x for c in CATEGORIES for x in (lit(c), lit(order[c]))]),
                                               col('delay_category')), lit(9)))
        .orderBy('ord').drop('ord'))
show_str(dist, 10)
drows = dist.collect()
M['udf_distribution'] = [r.asDict() for r in drows]

# --- performance: Python UDF vs when().otherwise() vs pandas UDF (Arrow)
impl = {
    'Python UDF': lambda: categorize_delay_udf(col('DEP_DELAY')),
    'when().otherwise()': lambda: categorize_builtin(col('DEP_DELAY')),
    'pandas UDF (Arrow)': lambda: categorize_delay_pandas(col('DEP_DELAY')),
}
perf, results = [], {}
for name, expr_fn in impl.items():
    # Кожен запуск — новий DataFrame: повторний collect() того самого DataFrame повторно використав би
    # shuffle-файли попереднього виконання, і UDF фактично не обчислювалась би вдруге
    build = lambda: flights.withColumn('cat', expr_fn()).groupBy('cat').count()
    build().collect()                                   # прогрів (запуск Python-воркерів, JIT)
    times = []
    for _ in range(3):
        q = build()
        t0 = time.perf_counter()
        results[name] = sorted((r.cat or '', r['count']) for r in q.collect())
        times.append(time.perf_counter() - t0)
    plan = explain_str(q, 'simple')
    node = 'BatchEvalPython' if 'BatchEvalPython' in plan else 'ArrowEvalPython' if 'ArrowEvalPython' in plan else 'CaseWhen (Catalyst, codegen)'
    perf.append({'method': name, 'median_s': statistics.median(times), 'min_s': builtins.min(times), 'plan_node': node})
base_t = perf[1]['median_s']
for p in perf:
    p['vs_builtin'] = p['median_s'] / base_t
print(f"{'Метод':<22}{'медіана, с':>12}{'мін, с':>9}{'× до when':>11}  Вузол плану")
for p in perf:
    print(f"{p['method']:<22}{p['median_s']:>12.3f}{p['min_s']:>9.3f}{p['vs_builtin']:>11.1f}  {p['plan_node']}")
same = results['Python UDF'] == results['when().otherwise()'] == results['pandas UDF (Arrow)']
print(f'Результати трьох методів ідентичні: {same}')
assert same
print('\nФрагмент фізичного плану з Python UDF:')
print('\n'.join(l for l in explain_str(flights.withColumn('cat', categorize_delay_udf('DEP_DELAY')).groupBy('cat').count(),
                                       'simple').splitlines() if 'Python' in l or 'Aggregate' in l))
M['udf_perf'] = perf

# ============================================================================ 3.2
section('Завдання 3.2. Window Functions та тренд-аналіз')
# денна агрегація по авіакомпанії: середня затримка прибуття (NULL скасованих рейсів не враховується)
daily = (flights.groupBy('OP_CARRIER', 'FL_DATE')
         .agg(count('*').alias('flights'), avg('ARR_DELAY').alias('avg_arr_delay'), avg('DEP_DELAY').alias('avg_dep_delay'))
         .withColumn('day_num', datediff(col('FL_DATE'), lit('1970-01-01')))
         .cache())
n_daily = daily.count()

window_by_carrier_date = Window.partitionBy('OP_CARRIER').orderBy('FL_DATE')
window_7_day_rolling = Window.partitionBy('OP_CARRIER').orderBy('FL_DATE').rowsBetween(-6, 0)
# 7 календарних днів незалежно від пропусків у даних (дні без рейсів авіакомпанії)
window_7_day_range = Window.partitionBy('OP_CARRIER').orderBy('day_num').rangeBetween(-6, 0)

w = (daily
     .withColumn('rolling_7d_avg', avg('avg_arr_delay').over(window_7_day_range))
     .withColumn('rolling_7d_rows', avg('avg_arr_delay').over(window_7_day_rolling))
     .withColumn('days_in_window', count('*').over(window_7_day_range))
     .withColumn('prev_day_delay', lag('avg_arr_delay', 1).over(window_by_carrier_date))
     .withColumn('next_day_delay', lead('avg_arr_delay', 1).over(window_by_carrier_date))
     .withColumn('prev_date', lag('FL_DATE', 1).over(window_by_carrier_date))
     .withColumn('change_vs_prev', col('avg_arr_delay') - col('prev_day_delay'))
     .withColumn('change_vs_next', col('next_day_delay') - col('avg_arr_delay'))
     .cache())
print('План віконного запиту (скорочено):')
print('\n'.join(l for l in explain_str(w, 'simple').splitlines() if 'Window' in l or 'Exchange' in l or 'Sort' in l)[:2500])
with timed('3.2 window functions'):
    w.count()
gaps = w.filter(col('prev_date').isNotNull() & (datediff('FL_DATE', 'prev_date') > 1)).count()
diff_rows = w.filter(abs(col('rolling_7d_avg') - col('rolling_7d_rows')) > 1e-9).count()
print(f'Рядків «авіакомпанія × день»: {n_daily:,}; пропусків у днях: {gaps}; рядків, де вікно 7 рядків ≠ 7 днів: {diff_rows}')
show_str(w.filter(col('OP_CARRIER') == 'WN').select('OP_CARRIER', 'FL_DATE', 'flights', round('avg_arr_delay', 2).alias('avg_arr_delay'),
                                                    round('rolling_7d_avg', 2).alias('rolling_7d_avg'),
                                                    round('prev_day_delay', 2).alias('prev_day'),
                                                    round('next_day_delay', 2).alias('next_day'),
                                                    round('change_vs_prev', 2).alias('change_vs_prev')).orderBy('FL_DATE'), 14)
M['daily_rows'] = n_daily
M['gaps'] = gaps

# --- lag/lead: найбільші стрибки затримок між сусідніми днями
jumps = w.filter(col('flights') >= 100).orderBy(desc('change_vs_prev')).select(
    'OP_CARRIER', 'FL_DATE', 'prev_date', round('prev_day_delay', 1).alias('prev_day_delay'),
    round('avg_arr_delay', 1).alias('avg_arr_delay'), round('change_vs_prev', 1).alias('change'), 'flights')
print('Найбільші зростання середньої затримки порівняно з попереднім днем (lag):')
show_str(jumps, 10)
M['jumps'] = [r.asDict() for r in jumps.limit(10).collect()]
recov = w.filter((col('flights') >= 100) & col('change_vs_next').isNotNull()).orderBy('change_vs_next').select(
    'OP_CARRIER', 'FL_DATE', round('avg_arr_delay', 1).alias('avg_arr_delay'), round('next_day_delay', 1).alias('next_day_delay'),
    round('change_vs_next', 1).alias('change_next'))
print('Найшвидше «відновлення» наступного дня (lead):')
show_str(recov, 5)
M['recoveries'] = [r.asDict() for r in recov.limit(5).collect()]

# --- ranking по місяцях
monthly = (flights.groupBy('OP_CARRIER', month('FL_DATE').alias('month'))
           .agg(avg('ARR_DELAY').alias('avg_arr_delay'), count('*').alias('flights')))
rank_w = Window.partitionBy('month').orderBy(desc('avg_arr_delay'))
ranked = (monthly.withColumn('rank', rank().over(rank_w))
          .withColumn('dense_rank', dense_rank().over(rank_w))
          .withColumn('pct_rank', round(percent_rank().over(rank_w), 3))
          .cache())
print('Ranking авіакомпаній за середньою затримкою прибуття по місяцях (1 = найгірша). Січень:')
show_str(ranked.filter(col('month') == 1).select('month', 'OP_CARRIER', round('avg_arr_delay', 2).alias('avg_arr_delay'),
                                                  'rank', 'dense_rank', 'pct_rank').orderBy('rank'), 20)
rank_tab = ranked.groupBy('OP_CARRIER').pivot('month', list(range(1, 13))).agg(first('rank')).orderBy('OP_CARRIER')
rank_tab = rank_tab.join(ranked.groupBy('OP_CARRIER').agg(round(avg('rank'), 1).alias('avg_rank'),
                                                          sum((col('rank') == 1).cast('int')).alias('months_worst')), 'OP_CARRIER') \
                   .orderBy('avg_rank')
print('Місце кожної авіакомпанії по місяцях:')
show_str(rank_tab, 30)
rt = rank_tab.collect()
M['rank_table'] = [r.asDict() for r in rt]
worst_month_leader = ranked.filter(col('rank') == 1).groupBy('OP_CARRIER').count().orderBy(desc('count')).collect()
print('Скільки разів авіакомпанія була найгіршою за місяць:', {r.OP_CARRIER: r['count'] for r in worst_month_leader})

# --- тренд протягом року
overall_m = (flights.groupBy(month('FL_DATE').alias('month'))
             .agg(round(avg('ARR_DELAY'), 2).alias('avg_arr_delay'), round(avg('DEP_DELAY'), 2).alias('avg_dep_delay'),
                  count('*').alias('flights'))
             .withColumn('mom_change', round(col('avg_arr_delay') - lag('avg_arr_delay').over(Window.orderBy('month')), 2))
             .orderBy('month'))
show_str(overall_m, 12)
om = overall_m.collect()
slope_all = float(np.polyfit([r.month for r in om], [r.avg_arr_delay for r in om], 1)[0])
TREND_EPS = 0.25          # хв/місяць: менші нахили вважаємо «стабільно»


def trend_label(s):
    return 'зростає' if s > TREND_EPS else 'спадає' if s < -TREND_EPS else 'стабільно'


h1 = np.mean([r.avg_arr_delay for r in om if r.month <= 6]); h2 = np.mean([r.avg_arr_delay for r in om if r.month > 6])
peak = builtins.max(om, key=lambda r: r.avg_arr_delay); low = builtins.min(om, key=lambda r: r.avg_arr_delay)
print(f'Загальний тренд: нахил {slope_all:+.2f} хв/місяць -> {trend_label(slope_all)}; I півріччя {h1:.2f} хв, II півріччя {h2:.2f} хв; '
      f'пік — місяць {peak.month} ({peak.avg_arr_delay} хв), мінімум — місяць {low.month} ({low.avg_arr_delay} хв)')

trend = (monthly.groupBy('OP_CARRIER')
         .agg(regr_slope('avg_arr_delay', 'month').alias('slope'), regr_r2('avg_arr_delay', 'month').alias('r2'),
              avg(when(col('month') <= 6, col('avg_arr_delay'))).alias('h1'),
              avg(when(col('month') > 6, col('avg_arr_delay'))).alias('h2'), count('*').alias('months'))
         # тренд за менш ніж 6 місяцями не оцінюємо (авіакомпанія працювала лише частину року)
         .withColumn('trend', when(col('months') < 6, 'недостатньо даних')
                     .when(col('slope') > TREND_EPS, 'зростає').when(col('slope') < -TREND_EPS, 'спадає').otherwise('стабільно'))
         .select('OP_CARRIER', 'months', round('slope', 3).alias('slope_min_per_month'), round('r2', 2).alias('r2'),
                 round('h1', 2).alias('avg_h1'), round('h2', 2).alias('avg_h2'), 'trend')
         .orderBy(desc('slope_min_per_month')))
print('Тренд по авіакомпаніях (лінійна регресія місячних середніх, regr_slope):')
show_str(trend, 30)
tr = trend.collect()
M['trend'] = {'overall_slope': slope_all, 'overall_label': trend_label(slope_all), 'h1': h1, 'h2': h2,
              'peak': [peak.month, peak.avg_arr_delay], 'low': [low.month, low.avg_arr_delay],
              'monthly': [r.asDict() for r in om], 'carriers': [r.asDict() for r in tr],
              'counts': {k: builtins.sum(1 for r in tr if r.trend == k) for k in ('зростає', 'спадає', 'стабільно', 'недостатньо даних')}}

# --- найбільш нестабільні затримки
stab = (daily.groupBy('OP_CARRIER')
        .agg(count('*').alias('days'), avg('avg_arr_delay').alias('mean_daily'),
             variance('avg_arr_delay').alias('var_daily'), stddev('avg_arr_delay').alias('std_daily'))
        .join(flights.groupBy('OP_CARRIER').agg(stddev('ARR_DELAY').alias('std_flight'), count('*').alias('flights')), 'OP_CARRIER')
        .select('OP_CARRIER', 'flights', round('mean_daily', 2).alias('mean_daily_delay'), round('var_daily', 1).alias('variance_daily'),
                round('std_daily', 2).alias('std_daily'), round('std_flight', 2).alias('std_flight'))
        .orderBy(desc('variance_daily')))
print('Нестабільність затримок: дисперсія денної середньої затримки прибуття по авіакомпаніях')
show_str(stab, 30)
st = stab.collect()
print(f'Найбільш нестабільні затримки: {st[0].OP_CARRIER} (дисперсія {st[0].variance_daily}, σ = {st[0].std_daily} хв); '
      f'найстабільніші: {st[-1].OP_CARRIER} (σ = {st[-1].std_daily} хв)')
M['stability'] = [r.asDict() for r in st]

# --- графіки
pdw = w.select('OP_CARRIER', 'FL_DATE', 'rolling_7d_avg').toPandas()
big = [r.OP_CARRIER for r in flights.groupBy('OP_CARRIER').count().orderBy(desc('count')).limit(5).collect()]
show_c = list(dict.fromkeys(big + [st[0].OP_CARRIER]))
fig, ax = plt.subplots(figsize=(10, 4.5))
for c in show_c:
    d = pdw[pdw.OP_CARRIER == c].sort_values('FL_DATE')
    ax.plot(pd.to_datetime(d.FL_DATE), d.rolling_7d_avg, lw=1.3 if c != st[0].OP_CARRIER else 1.8, label=c)
ax.axhline(0, color='gray', lw=0.8)
ax.set_ylabel('Середня затримка прибуття, хв'); ax.legend(ncol=6, fontsize=8)
ax.set_title('Ковзне середнє затримки прибуття за 7 днів (найбільші авіакомпанії та найнестабільніша)')
fig.tight_layout(); fig.savefig(FIG_DIR / 'rolling_7d.png', dpi=150); plt.close(fig)

rk = np.array([[np.nan if r[str(m)] is None else r[str(m)] for m in range(1, 13)] for r in rt], float)
fig, ax = plt.subplots(figsize=(8, 0.33 * len(rt) + 1.4))
im = ax.imshow(rk, cmap='RdYlGn', aspect='auto')
ax.set_xticks(range(12), ['Січ', 'Лют', 'Бер', 'Кві', 'Тра', 'Чер', 'Лип', 'Сер', 'Вер', 'Жов', 'Лис', 'Гру'])
ax.set_yticks(range(len(rt)), [r.OP_CARRIER for r in rt])
for i in range(rk.shape[0]):
    for j in range(12):
        if not np.isnan(rk[i, j]):
            ax.text(j, i, int(rk[i, j]), ha='center', va='center', fontsize=7)
fig.colorbar(im, ax=ax, label='Місце (1 = найбільша затримка)')
ax.set_title('Ranking авіакомпаній за середньою затримкою прибуття')
fig.tight_layout(); fig.savefig(FIG_DIR / 'monthly_rank.png', dpi=150); plt.close(fig)

fig, ax = plt.subplots(figsize=(7.5, 4))
b = ax.bar([p['method'] for p in perf], [p['median_s'] for p in perf], color=['#D1495B', '#4C9F70', '#1F6FB2'])
ax.bar_label(b, labels=[f"{p['median_s']:.2f} с\n(×{p['vs_builtin']:.1f})" for p in perf], fontsize=8)
ax.set_ylabel('Медіана часу, с'); ax.set_title(f'Категоризація затримок для {n:,} рейсів'.replace(',', ' '))
ax.set_ylim(0, builtins.max(p['median_s'] for p in perf) * 1.25)
fig.tight_layout(); fig.savefig(FIG_DIR / 'udf_performance.png', dpi=150); plt.close(fig)
print('\n[збережено] docs/figures/rolling_7d.png, monthly_rank.png, udf_performance.png')

M['level_seconds'] = builtins.round(time.perf_counter() - LEVEL_START, 1)
print(f'\nЧас виконання рівня 3: {M["level_seconds"]} с')
save_metrics('level3', M)
spark.stop()
