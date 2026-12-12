"""Общие настройки. Путь к данным задаётся только здесь (или флагом: python run.py --data <путь>)."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

DATA = ROOT / "data"            # <- единственное место, где задаётся папка с данными
OUT = ROOT / "submission"       # сюда пишутся 4 файла ответа
REPORTS = ROOT / "reports"      # отчёты самопроверки и вспомогательные таблицы

HIST_END = pd.Timestamp("2026-11-29")   # последний день истории
SEED = 42                               # единственный seed для всего решения
MAX_NEW_PER_REP = 15                    # не больше 15 новых постановок на ТП
MAX_NEW_PER_OUTLET = 3                  # наше правило: не больше 3 новинок в одну точку
DISCOUNT = 0.96                         # типичная скидка: amount_kzt ≈ units × price × 0.96
CV_FOLDS = 5                            # фолды самопроверки, делим по точкам
