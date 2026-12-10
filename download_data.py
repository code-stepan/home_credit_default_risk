"""Скачивание данных Home Credit Default Risk с Kaggle.

Использование:
    pip install kagglehub
    python download_data.py

Требуется ~/.kaggle/kaggle.json (API-токен с kaggle.com -> Settings -> API).
Скачивает только нужные для пайплайна файлы в data/.
"""
from __future__ import annotations

import shutil
from pathlib import Path

COMPETITION = "home-credit-default-risk"
NEEDED_FILES = ["application_train.csv", "bureau.csv"]
DATA_DIR = Path(__file__).resolve().parent / "data"


def main() -> None:
    try:
        import kagglehub
    except ImportError:
        raise SystemExit(
            "kagglehub не установлен. Выполните: pip install kagglehub\n"
            "и положите API-токен в ~/.kaggle/kaggle.json"
        )

    print(f"Скачивание {COMPETITION} (при первом запуске ~700 МБ)...")
    path = Path(kagglehub.competition_download(COMPETITION))

    DATA_DIR.mkdir(exist_ok=True)
    for name in NEEDED_FILES:
        src = path / name
        dst = DATA_DIR / name
        if not src.exists():
            raise SystemExit(f"{name} не найден в архиве — проверьте состав соревнования")
        shutil.copy2(src, dst)
        print(f"  {dst}")

    print("Готово. Запуск обучения: python -m src.train")


if __name__ == "__main__":
    main()
