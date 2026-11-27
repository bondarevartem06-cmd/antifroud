"""
Управление реестром моделей MLflow: просмотр версий, повышение, ОТКАТ на предыдущую версию.

    python registry_tool.py list
    python registry_tool.py status
    python registry_tool.py promote --version 2
    python registry_tool.py rollback            # champion -> предыдущая версия
    python registry_tool.py demo-rollback --api http://api:8000 [--restore]
"""
import argparse
import json
import os
import sys
import time
import urllib.request

import model_registry as mr

NOW = lambda: time.strftime("%Y-%m-%dT%H:%M:%S")


def versions(client):
    vs = client.search_model_versions(f"name='{mr.MODEL_NAME}'")
    return sorted(vs, key=lambda v: int(v.version))


def champion(client):
    return mr.alias_version(client)


def cmd_list(client, _a=None):
    champ = champion(client)
    print(f"Модель «{mr.MODEL_NAME}», псевдоним {mr.ALIAS} -> " + (f"версия {champ.version}" if champ else "не задан"))
    amap = {}
    for al, ver in (client.get_registered_model(mr.MODEL_NAME).aliases or {}).items():
        amap.setdefault(str(ver), []).append(al)
    print(f"{'версия':>6} {'run':8} {'PR-AUC':>8} {'F1':>7} {'порог':>7}  {'псевдонимы':14} replaces  имя запуска")
    for v in versions(client):
        t = v.tags or {}
        aliases = ",".join(amap.get(str(v.version), []))
        print(f"{v.version:>6} {v.run_id[:8]} {t.get('pr_auc', ''):>8} {t.get('f1', ''):>7} {t.get('threshold', ''):>7}  "
              f"{aliases:14} {t.get('replaces', ''):>8}  {t.get('run_name', '')}")


def cmd_status(client, _a=None):
    c = champion(client)
    if c is None:
        print("champion не задан")
        return None
    t = c.tags or {}
    print(f"champion = версия {c.version}, run {c.run_id}, {t.get('run_name')}, PR-AUC {t.get('pr_auc')}, "
          f"заменила версию {t.get('replaces', '-')}")
    return c


def set_champion(client, version: str, reason: str) -> None:
    old = champion(client)
    client.set_registered_model_alias(mr.MODEL_NAME, mr.ALIAS, str(version))
    client.set_model_version_tag(mr.MODEL_NAME, str(version), "promoted_at", NOW())
    client.set_model_version_tag(mr.MODEL_NAME, str(version), "promote_reason", reason)
    if old is not None and str(old.version) != str(version):
        client.set_model_version_tag(mr.MODEL_NAME, str(version), "replaces", str(old.version))


def cmd_promote(client, a):
    set_champion(client, a.version, a.reason or "ручное повышение")
    print(f"champion -> версия {a.version}")


def rollback_target(client):
    c = champion(client)
    if c is None:
        raise SystemExit("champion не задан")
    prev = (c.tags or {}).get("replaces")
    if prev and str(prev) != str(c.version):
        return c, str(prev)
    lower = [int(v.version) for v in versions(client) if int(v.version) < int(c.version)]
    if not lower:
        raise SystemExit(f"Откатываться некуда: у версии {c.version} нет предыдущей")
    return c, str(max(lower))


def cmd_rollback(client, a):
    c, target = rollback_target(client) if not a.to else (champion(client), str(a.to))
    client.set_registered_model_alias(mr.MODEL_NAME, mr.ALIAS, target)
    client.set_model_version_tag(mr.MODEL_NAME, target, "rolled_back_from", str(c.version))
    client.set_model_version_tag(mr.MODEL_NAME, target, "rolled_back_at", NOW())
    client.set_model_version_tag(mr.MODEL_NAME, str(c.version), "demoted_at", NOW())
    print(f"ОТКАТ: champion версия {c.version} -> версия {target}")
    return int(c.version), int(target)


def _api(url, method="GET", body=None):
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None, method=method,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode())


def cmd_demo(client, a):
    """Демонстрация отката: состояние до -> откат -> перезагрузка сервиса -> состояние после -> (возврат)."""
    tx = {"trans_date_trans_time": "2020-06-21 02:15:00", "cc_num": "9999000011112222", "category": "shopping_net",
          "amt": 640.0, "gender": "M", "merchant": "demo_merchant"}

    def snap(title):
        info = _api(f"{a.api}/model")
        r = _api(f"{a.api}/predict", "POST", {**tx, "cc_num": str(int(tx["cc_num"]) + int(time.time()) % 1000)})
        print(f"{title}: сервис использует {info['label']} (версия {info.get('version')}), порог {info.get('threshold'):.3f}; "
              f"скор тестовой операции {r['fraud_score']:.4f}, решение {'БЛОКИРОВКА' if r['is_fraud_pred'] else 'пропуск'}")
        return info

    print("=== ДЕМОНСТРАЦИЯ ОТКАТА МОДЕЛИ ===")
    try:
        rollback_target(client)
    except SystemExit:  # у champion нет предыдущей версии: повышаем другую, чтобы было куда откатываться
        champ = champion(client)
        others = [int(v.version) for v in versions(client) if int(v.version) != int(champ.version)]
        if not others:
            raise SystemExit("В реестре одна версия: обучите модель ещё раз (train_mlflow.py), чтобы было куда откатываться")
        set_champion(client, str(max(others)), "подготовка демонстрации отката")
        print(f"Подготовка: champion версия {champ.version} -> версия {max(others)} (чтобы откат был наглядным)")
        _api(f"{a.api}/model/reload", "POST", {})
    cmd_list(client)
    before = snap("1) до отката")
    frm, to = cmd_rollback(client, argparse.Namespace(to=None))
    print("   сервис подхватывает новый псевдоним автоматически (опрос реестра) или по команде:")
    print("   POST /model/reload ->", _api(f"{a.api}/model/reload", "POST", {})["changed"])
    after = snap("2) после отката")
    if after.get("version") == before.get("version"):
        print("ВНИМАНИЕ: версия в сервисе не изменилась")
    if a.restore:
        set_champion(client, str(frm), "возврат после демонстрации отката")
        _api(f"{a.api}/model/reload", "POST", {})
        snap("3) после возврата")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list"); sub.add_parser("status")
    p = sub.add_parser("promote"); p.add_argument("--version", required=True); p.add_argument("--reason", default="")
    p = sub.add_parser("rollback"); p.add_argument("--to", default=None)
    p = sub.add_parser("demo-rollback"); p.add_argument("--api", default=os.getenv("API_URL", "http://api:8000"))
    p.add_argument("--restore", action="store_true")
    a = ap.parse_args()
    client = mr.get_client()
    {"list": cmd_list, "status": cmd_status, "promote": cmd_promote, "rollback": cmd_rollback,
     "demo-rollback": cmd_demo}[a.cmd](client, a)


if __name__ == "__main__":
    sys.exit(main())
