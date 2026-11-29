"""
Завантаження даних Airline Delay and Cancellation Data (2018) з Kaggle.

Запуск:
    pip install -U kaggle six
    python src/download_data.py

Потрібен kaggle.json у ~/.kaggle/ (Windows: C:\\Users\\<user>\\.kaggle\\kaggle.json).
Результат: data/2018.csv.gz (Spark читає .gz напряму).
"""
import gzip
import shutil
import sys
import zipfile
from pathlib import Path

DATASET = 'yuanyuwendymu/airline-delay-and-cancellation-data-2009-2018'
FILE = '2018.csv'
HERE = Path(__file__).resolve().parents[1] / 'data'
RAW = HERE / 'raw'


def main():
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError as e:
        sys.exit(f'Бракує пакета: {e}\nВиконайте: pip install -U kaggle six')

    api = KaggleApi()
    try:
        api.authenticate()
    except Exception as e:
        sys.exit(f'Kaggle API не налаштовано: {e}\n'
                 f'Покладіть kaggle.json у {Path.home() / ".kaggle" / "kaggle.json"}')

    RAW.mkdir(exist_ok=True)
    print(f'Завантаження {FILE} з {DATASET} ...')
    api.dataset_download_file(DATASET, FILE, path=str(RAW), quiet=False)

    csv_path = RAW / FILE
    zipped = RAW / (FILE + '.zip')
    if zipped.exists():
        with zipfile.ZipFile(zipped) as z:
            z.extractall(RAW)
        zipped.unlink()
    if not csv_path.exists():
        sys.exit(f'Файл {csv_path} не знайдено. Вміст папки: {[p.name for p in RAW.iterdir()]}')

    out = HERE / (FILE + '.gz')
    print(f'Стиснення -> {out.name} ...')
    with open(csv_path, 'rb') as src, gzip.open(out, 'wb', compresslevel=6) as dst:
        shutil.copyfileobj(src, dst, length=16 * 2**20)

    with open(csv_path, encoding='utf-8') as f:
        header = f.readline().strip()
        rows = sum(1 for _ in f)
    print('\nГотово.')
    print(f'  Колонки: {header}')
    print(f'  Рядків: {rows:,}')
    print(f'  {csv_path.name}: {csv_path.stat().st_size / 2**20:,.0f} MB -> {out.name}: {out.stat().st_size / 2**20:,.0f} MB')
    shutil.rmtree(RAW, ignore_errors=True)


if __name__ == '__main__':
    main()
