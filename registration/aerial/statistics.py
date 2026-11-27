"""Statistics for the comparative aerial experiment."""

import json

import numpy as np
import pandas as pd
from registration.statistics import cluster_bootstrap_ci, holm

from .config import KEY_METRICS, OUT_DIR


def aggregate(ref):
    print("[ЭТАП] Агрегация результатов из test_pairs.csv (основной файл содержит validation)", flush=True)
    from scipy.stats import wilcoxon
    dfs = []
    for f in sorted(OUT_DIR.glob("*/seed*/test_pairs.csv")):
        d = pd.read_csv(f)
        # В основном файле агрегируются только наши validation-оценки.
        # Старые CSV и результаты внешних методов без метки остаются совместимыми.
        if "evaluation_split" in d.columns:
            d = d[d["evaluation_split"] == "validation"].copy()
        if d.empty:
            continue
        d["config"], d["seed"] = f.parent.parent.name, int(f.parent.name[4:])
        dfs.append(d)
    if not dfs:
        raise FileNotFoundError(f"Не найдены файлы {OUT_DIR}/<config>/seed*/test_pairs.csv. Сначала запустите обучение.")
    allr = pd.concat(dfs, ignore_index=True)
    metrics = [c for c in allr.columns if c not in (
        "name", "scene", "config", "seed", "evaluation_split"
    )]
    key = [m for m in KEY_METRICS if m in metrics]

    long_rows, pair_tab = [], {}
    for cfg, g in allr.groupby("config"):
        by_seed = g.groupby("seed")[metrics].mean()                    # среднее по validation для каждого сида
        by_pair = g.groupby("name")[metrics].mean()                    # среднее по сидам для каждой пары
        scenes = g.groupby("name")["scene"].first()
        pair_tab[cfg] = by_pair
        for m in metrics:
            ci = cluster_bootstrap_ci(by_pair[m].dropna(), scenes.loc[by_pair[m].dropna().index]) if m in key else (np.nan, np.nan)
            long_rows.append(dict(config=cfg, metric=m, mean=by_seed[m].mean(), std_over_seeds=by_seed[m].std(ddof=1),
                                  ci95_lo=ci[0], ci95_hi=ci[1], n_seeds=len(by_seed), n_pairs=len(by_pair)))
    long = pd.DataFrame(long_rows)
    long.to_csv(OUT_DIR / "summary_long.csv", index=False)
    table = long[long.metric.isin(key)].assign(
        v=lambda d: d["mean"].map("{:.4f}".format) + " ± " + d["std_over_seeds"].fillna(0).map("{:.4f}".format)
    ).pivot(index="config", columns="metric", values="v")[key]
    table.to_csv(OUT_DIR / "summary_table.csv")
    print(table.to_string())

    tests = []
    if ref in pair_tab:
        for m in key:
            rows = []
            for cfg, bp in pair_tab.items():
                if cfg == ref:
                    continue
                d = (bp[m] - pair_tab[ref][m]).dropna()
                p = 1.0 if len(d) == 0 or (d == 0).all() else wilcoxon(d).pvalue
                rows.append(dict(metric=m, config=cfg, ref=ref, mean_diff=d.mean(), p=p))
            if rows:
                adj = holm(np.array([r["p"] for r in rows]))
                tests += [dict(r, p_holm=a) for r, a in zip(rows, adj)]
        pd.DataFrame(tests).to_csv(OUT_DIR / "paired_tests.csv", index=False)
        print(f"\nпарные тесты (Wilcoxon + Holm) относительно '{ref}' -> {OUT_DIR / 'paired_tests.csv'}")
    comp = [dict(config=f.parent.name, **json.loads(f.read_text())) for f in sorted(OUT_DIR.glob("*/complexity.json"))]
    if comp:
        pd.DataFrame(comp).to_csv(OUT_DIR / "complexity.csv", index=False)
        print(pd.DataFrame(comp).round(2).to_string(index=False))


# ==========================================
# main
# ==========================================
