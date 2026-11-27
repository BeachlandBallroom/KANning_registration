"""External for the comparative aerial experiment."""

from pathlib import Path

import pandas as pd

from .config import OUT_DIR, TEST_DIR, scene_id
from .data import PairDataset
from .metrics import pair_metrics


def evaluate_external(pred_dir, label):
    """В pred_dir: <name>_pred.png — результат внешнего метода (moving, приведённый к reference),
    опционально <name>_mask.png — маска валидной области. Нормализация та же, что у наших входов,
    поэтому PSNR сопоставим только в рамках этого же препроцессинга."""
    print(f"[ЭТАП] Оценка внешнего метода '{label}'", flush=True)
    ds = PairDataset(TEST_DIR)
    rows = []
    for r, t in ds.pairs:
        name = r.stem[:-2]
        p = Path(pred_dir) / f"{name}_pred.png"
        if not p.exists():
            print(f"[WARN] нет {p}")
            continue
        ref, mov, pred = (PairDataset.load(x)[None] for x in (r, t, p))
        mp = Path(pred_dir) / f"{name}_mask.png"
        mask = (PairDataset.load(mp)[None] > 0.5).float() if mp.exists() else None
        row = {"name": name, "scene": scene_id(name)}
        row.update({f"{k}_before": v for k, v in pair_metrics(mov, ref, None).items()})
        row.update({f"{k}_full": v for k, v in pair_metrics(pred, ref, mask).items()})
        rows.append(row)
    out = OUT_DIR / label / "seed0"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "test_pairs.csv", index=False)
    print(f"сохранено {out / 'test_pairs.csv'}; затем: --aggregate")


# ==========================================
# Агрегация и статистика
# ==========================================
