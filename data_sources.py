"""Lecture des tables du tableau de bord.

Deux sources, mêmes noms de tables :
  - minio    : le data lake du docker-compose (s3://lake/...), lu directement par pandas / deltalake ;
  - snapshot : un dossier de fichiers Parquet exporté par partie7_dashboard.ipynb (cellule 6),
               utilisé pour la version en ligne (Streamlit Community Cloud ne voit pas MinIO).

Paramètres : variables d'environnement (.env, Docker) ou st.secrets (Streamlit Cloud) :
  PEDALI_SOURCE   minio | snapshot            (défaut : snapshot)
  MINIO_ENDPOINT  défaut http://minio:9000    (http://localhost:9000 hors Docker)
  MINIO_ACCESS_KEY / MINIO_SECRET_KEY         défaut minioadmin / minioadmin
  SNAPSHOT_DIR    défaut ./dashboard_snapshot
"""
import json
import os

import pandas as pd
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
DASH = ["dash_status_city_hour", "dash_kpi_vehicle", "dash_kpi_daily", "dash_sliding_rates",
        "dash_sessions_daily", "dash_sessions_hist", "dash_in_ride", "dash_fault_stations",
        "dash_vehicle_summary", "dash_vehicle_trips", "dash_alerts_daily"]
GRAPH = ["station_metrics", "net_balance", "corridors", "rebalancing", "trucks", "motif_boucle3"]


def cfg(key, default=None):
    if os.getenv(key):
        return os.getenv(key)
    try:
        return st.secrets.get(key, default)
    except Exception:
        return default


def source_name():
    return (cfg("PEDALI_SOURCE") or "snapshot").lower()


def _s3_opts():
    return {"key": cfg("MINIO_ACCESS_KEY", "minioadmin"), "secret": cfg("MINIO_SECRET_KEY", "minioadmin"),
            "client_kwargs": {"endpoint_url": cfg("MINIO_ENDPOINT", "http://minio:9000")}}


def _clean(df):
    for c in df.columns:                      # colonnes de partition (city=...) lues en catégories
        if isinstance(df[c].dtype, pd.CategoricalDtype):
            df[c] = df[c].astype(str)
    return df


def _load_minio():
    from deltalake import DeltaTable
    o = _s3_opts()
    rd = lambda p: _clean(pd.read_parquet(p, storage_options=o))
    t = {n: rd(f"s3://lake/gold/dashboard/{n}/") for n in DASH}
    for g in GRAPH:
        t["graph_" + g] = rd(f"s3://lake/gold/graph_analysis/result_type={g}/")
    t["graph_edges"] = rd("s3://lake/silver/graph_p6/edges/")
    dopts = {"AWS_ENDPOINT_URL": o["client_kwargs"]["endpoint_url"], "AWS_ACCESS_KEY_ID": o["key"],
             "AWS_SECRET_ACCESS_KEY": o["secret"], "AWS_REGION": "us-east-1", "AWS_ALLOW_HTTP": "true",
             "AWS_S3_ALLOW_UNSAFE_RENAME": "true"}
    dt = DeltaTable("s3://lake/gold/kpi_city_10min_v3", storage_options=dopts)
    t["kpi_city_10min"] = dt.to_pandas()
    h = pd.DataFrame(dt.history())
    t["kpi_city_10min_history"] = pd.DataFrame({
        "version": h["version"], "timestamp": pd.to_datetime(h["timestamp"], unit="ms").astype(str),
        "operation": h["operation"],
        "numOutputRows": h["operationMetrics"].apply(
            lambda m: (m or {}).get("numOutputRows") or (m or {}).get("num_added_rows"))})
    t["stations"] = pd.read_json(os.path.join(HERE, "stations.json"), lines=True)
    return t, {"source": f"MinIO · lake/gold ({o['client_kwargs']['endpoint_url']})"}


def _load_snapshot():
    d = cfg("SNAPSHOT_DIR", os.path.join(HERE, "dashboard_snapshot"))
    t = {f[:-8]: pd.read_parquet(os.path.join(d, f)) for f in os.listdir(d) if f.endswith(".parquet")}
    if "stations" not in t:
        t["stations"] = pd.read_json(os.path.join(HERE, "stations.json"), lines=True)
    info_file = os.path.join(d, "_info.json")
    info = json.load(open(info_file, encoding="utf-8")) if os.path.exists(info_file) else {}
    return t, {"source": "Instantané · " + info.get("source", "export du notebook partie 7")}


@st.cache_data(ttl=300, show_spinner="Lecture des tables Gold…")
def load_all():
    t, info = _load_minio() if source_name() == "minio" else _load_snapshot()
    # partie 5 nomme les bornes de fenêtre debut / fin
    t["kpi_city_10min"] = t["kpi_city_10min"].rename(columns={"debut": "window_start", "fin": "window_end"})
    for name, col in [("kpi_city_10min", "window_start"), ("dash_sliding_rates", "window_start"),
                      ("dash_in_ride", "ts"), ("dash_vehicle_trips", "start_ts")]:
        t[name][col] = pd.to_datetime(t[name][col], utc=True).dt.tz_localize(None)
    for name in ["dash_kpi_daily", "dash_alerts_daily", "dash_sessions_daily", "dash_status_city_hour"]:
        t[name]["day"] = pd.to_datetime(t[name]["day"]).dt.date
    return t, info
