"""
Обучение с трекингом в MLflow: несколько запусков с разными гиперпараметрами LightGBM на одних и тех же признаках.
Каждый запуск пишет параметры, метрики и артефакты (бандл модели, словарь признаков, важность признаков, PR-кривую),
регистрирует новую версию модели «antifraud» и, если она лучше текущего champion по PR-AUC на валидации,
получает псевдоним champion (предыдущий champion запоминается в теге replaces: это основа для отката).

Запуск:  python train_mlflow.py --train data/fraudTrain.csv --out artifacts
"""
import argparse
import json
import os
import tempfile
import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from mlflow import MlflowClient
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import train_test_split

import feature_dictionary
import model_registry
from compare_models import CARD, FP, USECOLS, build_base, card_features, card_items, fp_oof
from fpgrowth_features import make_items, mine_patterns
from serving import build_card_state

TOKENS = ["amt", "log_amt", "hour", "dow", "age", "gender", "dist_km", "city_pop",
          "category", "card_all", "fp_count", "fp_max_lift"]

CONFIGS = {
    "baseline": dict(n_estimators=300, learning_rate=0.05, num_leaves=63, min_child_samples=20,
                     colsample_bytree=0.8, subsample=0.8, reg_lambda=0.0),
    "deeper": dict(n_estimators=600, learning_rate=0.03, num_leaves=127, min_child_samples=40,
                   colsample_bytree=0.8, subsample=0.8, reg_lambda=0.0),
    "regularized": dict(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=50,
                        colsample_bytree=0.7, subsample=0.8, reg_lambda=5.0),
}


def build_dataset(path: str, max_rows: int, seed: int):
    full = pd.read_csv(path, usecols=USECOLS)
    cf = card_features(full)                     # признаки карт по ПОЛНОЙ истории
    medians = cf.median().to_dict()
    state = build_card_state(full)               # стартовое состояние истории карт для сервиса
    tr = full
    if max_rows and len(full) > max_rows:
        tr = full.sample(max_rows, random_state=seed)
        cf = cf.loc[tr.index]
    tr, cf = tr.reset_index(drop=True), cf.reset_index(drop=True)
    y = tr["is_fraud"].to_numpy()

    X, groups = build_base(tr)
    X[CARD] = cf.to_numpy()
    items = pd.concat([make_items(tr), card_items(cf)], axis=1)
    mine_kw = dict(min_support=0.05, max_len=4, min_cover=100, top_n=30, min_lift=3.0)
    X[FP] = fp_oof(items, y, 5, mine_kw, seed)   # для обучения: out-of-fold
    pats = mine_patterns(items, y, **mine_kw)    # для сервиса: паттерны со всего train
    for t in FP + CARD:
        groups[t] = [t]
    groups["card_all"] = list(CARD)
    cols = [c for t in TOKENS for c in groups[t]]
    return dict(Xa=X[cols].to_numpy(np.float32), y=y, cols=cols, pats=pats, items_cols=list(items.columns),
                medians=medians, state=state, n_full=len(full))


def promote(client: MlflowClient, name: str, version: str, reason: str) -> None:
    old = model_registry.alias_version(client, name, model_registry.ALIAS)
    client.set_registered_model_alias(name, model_registry.ALIAS, version)
    client.set_model_version_tag(name, version, "promoted_at", time.strftime("%Y-%m-%dT%H:%M:%S"))
    client.set_model_version_tag(name, version, "promote_reason", reason)
    if old is not None and str(old.version) != str(version):
        client.set_model_version_tag(name, version, "replaces", str(old.version))
        client.set_model_version_tag(name, str(old.version), "demoted_at", time.strftime("%Y-%m-%dT%H:%M:%S"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--max_rows", type=int, default=300_000, help="0 = весь train")
    ap.add_argument("--configs", default=",".join(CONFIGS), help="какие наборы гиперпараметров запускать")
    ap.add_argument("--experiment", default="antifraud-lgbm")
    ap.add_argument("--promote", choices=["best", "none"], default="best")
    ap.add_argument("--no-save-file", action="store_true", help="не писать artifacts/model.joblib (запасной файл)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    names = [c.strip() for c in args.configs.split(",") if c.strip()]
    if len(names) < 2:
        raise SystemExit("Нужно не менее двух запусков: --configs baseline,deeper")

    uri = os.environ["MLFLOW_TRACKING_URI"]
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(args.experiment)
    client = MlflowClient(tracking_uri=uri, registry_uri=uri)
    name = model_registry.MODEL_NAME
    try:
        client.get_registered_model(name)
    except Exception:
        client.create_registered_model(name, description="Антифрод-модель (LightGBM) для скоринга транзакций")

    print("Готовлю данные и признаки (один раз для всех запусков)...", flush=True)
    t0 = time.time()
    d = build_dataset(args.train, args.max_rows, args.seed)
    Xa, y = d["Xa"], d["y"]
    i_fit, i_val = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=args.seed)
    pos_w = (1 - y[i_fit].mean()) / y[i_fit].mean()
    print(f"Данные готовы за {time.time() - t0:.0f} с: строк {len(y):,}, фрода {int(y.sum()):,}", flush=True)

    created = []
    for cfg_name in names:
        params = CONFIGS[cfg_name]
        with mlflow.start_run(run_name=cfg_name) as run:
            t1 = time.time()
            model = LGBMClassifier(objective="binary", scale_pos_weight=float(pos_w), subsample_freq=1,
                                   random_state=args.seed, n_jobs=-1, verbose=-1, **params)
            model.fit(Xa[i_fit], y[i_fit])
            fit_s = time.time() - t1

            p = model.predict_proba(Xa[i_val])[:, 1]
            yv = y[i_val]
            prec, rec, thr = precision_recall_curve(yv, p)
            f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-9, None)
            k = int(np.argmax(f1))
            th = float(thr[k])
            metrics = {"roc_auc": float(roc_auc_score(yv, p)), "pr_auc": float(average_precision_score(yv, p)),
                       "f1": float(f1[k]), "precision": float(prec[k]), "recall": float(rec[k]), "threshold": th,
                       "val_rows": float(len(yv)), "val_fraud": float(yv.sum()), "fit_seconds": float(fit_s)}

            mlflow.log_params({**params, "model_type": "LGBMClassifier", "scale_pos_weight": round(float(pos_w), 3),
                               "feature_set": "+".join(TOKENS), "n_features": len(d["cols"]), "max_rows": args.max_rows,
                               "train_rows_used": len(y), "val_fraction": 0.2, "seed": args.seed})
            mlflow.log_metrics(metrics)
            mlflow.set_tags({"stage": "training", "data": os.path.basename(args.train)})

            bundle = {"model": model, "columns": d["cols"], "fp_patterns": d["pats"], "items_columns": d["items_cols"],
                      "medians": d["medians"], "threshold": th, "card_state": d["state"],
                      "meta": {"run_name": cfg_name, "params": params, "metrics": metrics}}
            with tempfile.TemporaryDirectory() as tmp:
                os.makedirs(f"{tmp}/model"), os.makedirs(f"{tmp}/reports")
                joblib.dump(bundle, f"{tmp}/model/model.joblib")
                json.dump(feature_dictionary.as_json(), open(f"{tmp}/model/feature_dictionary.json", "w", encoding="utf-8"),
                          ensure_ascii=False, indent=1)
                imp = pd.Series(model.booster_.feature_importance("gain"), index=d["cols"]).sort_values(ascending=False)
                imp.rename("gain").to_csv(f"{tmp}/reports/feature_importance.csv")
                fig, ax = plt.subplots(figsize=(5, 4))
                ax.plot(rec, prec); ax.scatter([rec[k]], [prec[k]], c="red", label=f"порог {th:.3f}")
                ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title(f"PR-кривая ({cfg_name})"); ax.legend()
                fig.savefig(f"{tmp}/reports/pr_curve.png", dpi=110, bbox_inches="tight"); plt.close(fig)
                json.dump({"run_name": cfg_name, "params": params, "metrics": metrics}, open(f"{tmp}/reports/run_summary.json", "w"),
                          ensure_ascii=False, indent=1)
                mlflow.log_artifacts(f"{tmp}/model", "model")
                mlflow.log_artifacts(f"{tmp}/reports", "reports")

            mv = client.create_model_version(name, source=f"{run.info.artifact_uri}/model", run_id=run.info.run_id,
                                             tags={"run_name": cfg_name, "pr_auc": f"{metrics['pr_auc']:.4f}",
                                                   "f1": f"{metrics['f1']:.4f}", "threshold": f"{th:.4f}"})
            for _ in range(30):                                  # ждём статус READY
                if client.get_model_version(name, mv.version).status == "READY":
                    break
                time.sleep(1)
            created.append((cfg_name, mv.version, metrics, run.info.run_id))
            print(f"[{cfg_name}] версия {mv.version}: PR-AUC {metrics['pr_auc']:.4f}, F1 {metrics['f1']:.4f}, "
                  f"порог {th:.3f}, обучение {fit_s:.0f} с", flush=True)

            if args.promote == "best":                           # повышаем по ходу: цепочка replaces для отката
                champion = model_registry.alias_version(client, name, model_registry.ALIAS)
                champ_pr = (client.get_run(champion.run_id).data.metrics.get("pr_auc") if champion else None)
                if champion is None:
                    promote(client, name, mv.version, "первая версия")
                elif champ_pr is not None and metrics["pr_auc"] > champ_pr + 1e-9:
                    promote(client, name, mv.version, f"PR-AUC {metrics['pr_auc']:.4f} > {champ_pr:.4f}")

    champion = model_registry.alias_version(client, name, model_registry.ALIAS)
    print("\nРезультат:")
    for cfg_name, ver, m, rid in created:
        mark = "  <- champion" if champion is not None and str(champion.version) == str(ver) else ""
        print(f"  версия {ver:>2} {cfg_name:12s} PR-AUC {m['pr_auc']:.4f}  F1 {m['f1']:.4f}  run {rid[:8]}{mark}")
    if champion is not None:
        print(f"Псевдоним {model_registry.ALIAS} -> версия {champion.version}")
        if not args.no_save_file:                                # запасной файл строится из реестра (заодно проверка загрузки)
            model_registry.ALLOW_FILE_FALLBACK = False
            bundle, info = model_registry.load_champion()
            os.makedirs(args.out, exist_ok=True)
            joblib.dump(bundle, os.path.join(args.out, "model.joblib"))
            print(f"Запасной файл: {os.path.join(args.out, 'model.joblib')} (версия {info['label']})")


if __name__ == "__main__":
    main()
