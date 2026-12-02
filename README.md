# DCRNN vs «остання вимірка»: код до статті

Windows: якщо бачите UnicodeDecodeError — оновіть до v3 або задайте `set PYTHONUTF8=1`.

Порядок: `pip install -r requirements.txt` → розмістити `data/metr-la.h5` і `data/adj_mx.pkl`
(з https://github.com/liyaguang/DCRNN) → `python -m pytest -q tests` → `python scripts/prepare_data.py`
→ `python train.py` → `python evaluate.py` → `python scripts/plot_results.py`.
Схематичні рисунки статті: `python scripts/make_figures.py --out figs`.

Протокол (коротко): хронологічний поділ 70/10/20; приклад належить розбиттю, лише якщо всі 15 кроків усередині;
нормалізація — за навчальною частиною; пропуски — причинний ffill ≤ 60 хв + маска; метрики — на спільних парах
(є факт І є остання вимірка ≤ 60 хв); різниця Δ = база − DCRNN з 95 % ДІ (бутстреп за днями).

Статус перевірки: тести без torch (`tests/`) пройдені (8/8). `train.py`, `evaluate.py`, `src/model.py` синтаксично
перевірені, але **не запускались** (у середовищі підготовки не було PyTorch і даних) — перший запуск виконайте на
малому числі епох (`train.epochs: 2` у config.yaml) і переконайтесь, що він проходить, перш ніж запускати повністю.

## Додано у версії 2
* `--no-graph` у `train.py` (абляція без графа) і вторинна таблиця `results/results_secondary.csv` (історичне середнє, модель без графа).
* Англомовні рисунки: `python scripts/make_figures.py --out figs_en --lang en`, `python scripts/plot_results.py --lang en`.
* Тести: 9/9 (додано перевірку історичного середнього).
