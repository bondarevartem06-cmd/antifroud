"""
Точка входа контейнера mlflow: создаёт базу «mlflow» в том же PostgreSQL (если её нет), собирает адрес подключения
(пароль экранируется) и запускает сервер MLflow. Артефакты хранятся в томе /mlflow/artifacts и отдаются
клиентам через сервер (--serve-artifacts), поэтому клиентам не нужен общий диск.
"""
import os
import sys

from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

DB = os.getenv("MLFLOW_DB", "mlflow")


def main() -> None:
    url = URL.create("postgresql+psycopg2", username=os.environ["POSTGRES_USER"], password=os.environ["POSTGRES_PASSWORD"],
                     host=os.getenv("POSTGRES_HOST", "db"), port=int(os.getenv("POSTGRES_PORT", "5432")), database=DB)
    admin = create_engine(url.set(database="postgres"), isolation_level="AUTOCOMMIT")
    with admin.connect() as c:
        if c.execute(text("SELECT 1 FROM pg_database WHERE datname = :n"), {"n": DB}).first() is None:
            c.execute(text(f'CREATE DATABASE "{DB}"'))
            print(f"[mlflow] создана база {DB}", flush=True)
    admin.dispose()

    argv = [sys.executable, "-m", "mlflow", "server", "--host", "0.0.0.0", "--port", os.getenv("MLFLOW_PORT", "5000"),
            "--backend-store-uri", url.render_as_string(hide_password=False),
            "--serve-artifacts", "--artifacts-destination", os.getenv("MLFLOW_ARTIFACTS", "/mlflow/artifacts"),
            "--default-artifact-root", "mlflow-artifacts:/", "--workers", os.getenv("MLFLOW_WORKERS", "2")]
    print("[mlflow] запуск сервера", flush=True)
    os.execv(argv[0], argv)


if __name__ == "__main__":
    sys.exit(main())
