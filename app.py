"""Tableau de bord d'exploitation Pedali.ma – maquette « Atlas urbain » (B, 5 onglets).

Lancement : streamlit run app.py   (service `streamlit` du docker-compose : http://localhost:8501)
Toutes les valeurs viennent des tables Gold (parties 5, 6 et notebook partie 7) : voir data_sources.py.
"""
import numpy as np
import pandas as pd
import plotly.express as px
import pydeck as pdk
import streamlit as st

from data_sources import load_all, source_name

st.set_page_config(page_title="Pedali.ma · Atlas urbain", page_icon="🚲", layout="wide")
st.markdown("""<style>
[data-testid="stMetric"]{background:#1E293B;border:1px solid #334155;border-radius:14px;padding:14px 16px}
[data-testid="stMetricLabel"] p{text-transform:uppercase;letter-spacing:.06em;font-size:12px;color:#94A3B8}
.block-container{padding-top:1.6rem;max-width:1440px}
</style>""", unsafe_allow_html=True)

CITY = {"Casablanca": "#22D3EE", "Marrakech": "#E0A84E", "Rabat": "#6EE7B7", "Tanger": "#A5B4FC"}
VEH = {"BIKE": "Vélo", "EBIKE": "Vélo électrique", "SCOOTER": "Trottinette"}
CORAL, BLUE, GREY = "#FB7185", "#60A5FA", "#64748B"
PERIODS = ["matin", "journee", "soir", "nuit"]


def style(fig, h=320, **kw):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      height=h, margin=dict(l=8, r=8, t=36, b=8), legend_title_text="",
                      font=dict(family="Inter, sans-serif", color="#CBD5E1"), **kw)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.12)")
    return fig


def net_color(r):
    """Solde net / capacité -> couleur RGBA (rouge = se vide, gris = équilibrée, bleu = sature)."""
    if r <= -1: return [251, 113, 133, 230]
    if r < -0.3: return [246, 165, 179, 220]
    if r < 0.3: return [100, 116, 139, 200]
    if r < 1: return [147, 197, 253, 220]
    return [96, 165, 250, 235]


fr = lambda x, d=0: f"{x:,.{d}f}".replace(",", " ").replace(".", ",")

# ------------------------------------------------------------------ données
try:
    T, INFO = load_all()
except Exception as e:
    st.error(f"Impossible de lire les tables ({source_name()}) : {e}")
    st.stop()
stations = T["stations"].rename(columns={"station_id": "id"})
metrics = T["graph_station_metrics"].merge(stations[["id", "name", "quartier", "lat", "lon"]], on="id", how="left")

# ------------------------------------------------------------------ en-tête + filtres
h1, h2, h3, h4 = st.columns([3.2, 1.3, 1.7, 1.6], vertical_alignment="bottom")
h1.markdown("## 🚲 Pedali.ma · Atlas urbain")
ville = h2.selectbox("Ville", ["Toutes"] + list(CITY), index=1)
days = sorted(T["dash_kpi_daily"]["day"].unique())
per = h3.date_input("Période", (days[0], days[-1]), min_value=days[0], max_value=days[-1])
h4.caption(f"Source : **{INFO['source']}**")
cities = list(CITY) if ville == "Toutes" else [ville]
d0, d1 = per if isinstance(per, tuple) and len(per) == 2 else (days[0], days[-1])
inday = lambda df, c="day": df[df["city"].isin(cities) & pd.Series(df[c]).between(d0, d1).values]

kd = inday(T["dash_kpi_daily"])
ride = T["dash_in_ride"][T["dash_in_ride"]["city"].isin(cities)]
ride = ride[ride["ts"].dt.date.between(d0, d1)].groupby("ts")["en_circulation"].sum()
alerts_d = inday(T["dash_alerts_daily"]).groupby("day")["stations_en_alerte"].sum()
reco = T["graph_rebalancing"][T["graph_rebalancing"]["city"].isin(cities)]
vs = T["dash_vehicle_summary"]

# ------------------------------------------------------------------ 4 KPI
k1, k2, k3, k4 = st.columns(4)
daily = kd.groupby("day").agg(t=("nb_trajets_termines", "sum"), v=("nb_trajets_vus", "sum"), f=("nb_pannes", "sum"))
k1.metric("Locations terminées", fr(daily["t"].sum()), f"sur {len(daily)} jours de flux Kafka", delta_color="off",
          chart_data=daily["t"].tolist(), chart_type="line", border=False)
k2.metric("Locations en cours", fr(ride.iloc[-1]) if len(ride) else "–",
          f"pic {fr(ride.max())} · dernier relevé {ride.index.max():%d/%m %Hh%M}" if len(ride) else "", delta_color="off",
          chart_data=ride.tolist() if len(ride) else None, chart_type="line")
k3.metric("Taux de pannes", f"{fr(100 * daily['f'].sum() / max(daily['v'].sum(), 1), 1)} %",
          "trajets avec panne / trajets", delta_color="off",
          chart_data=(100 * daily["f"] / daily["v"]).round(2).tolist(), chart_type="line")
k4.metric("Stations en alerte", fr(reco["id"].nunique()), f"sur {fr(stations[stations['city'].isin(cities)].shape[0])} · détail : onglet Rééquilibrage",
          delta_color="off", chart_data=alerts_d.tolist() or None, chart_type="bar")
with k3.expander("Détail par type de véhicule"):
    byt = vs.groupby("vehicle_type")[["nb_pannes", "nb_locations"]].sum()
    for t, r in byt.iterrows():
        st.progress(min(r.nb_pannes / r.nb_locations / 0.1, 1.0), text=f"{VEH.get(t, t)} : {fr(100 * r.nb_pannes / r.nb_locations, 1)} %")
    worst = vs.sort_values("nb_pannes", ascending=False).iloc[0]
    st.caption(f"{worst.vehicle_id} : {int(worst.nb_pannes)} pannes sur {int(worst.nb_locations)} locations (toutes villes)")

tabs = st.tabs(["Activité", "Qualité de service", "Réseau", "Rééquilibrage", "Données & Delta"])


def station_map(ville_map, show_edges=True, trucks=None, key="map", h=520):
    m = metrics[metrics["city"] == ville_map].dropna(subset=["lat"]).copy()
    m["color"] = m["net_ratio"].apply(net_color)
    m["radius"] = 60 + m["pagerank_gf"] * 120
    pos = stations.set_index("id")[["lon", "lat"]]
    layers = []
    if show_edges:
        e = T["graph_edges"][T["graph_edges"]["city_src"] == ville_map]
        e = e[e["n_trips"] >= e["n_trips"].quantile(0.9)].copy()      # 10 % des arêtes les plus fréquentées
        e[["slon", "slat"]] = pos.loc[e["src"]].values
        e[["tlon", "tlat"]] = pos.loc[e["dst"]].values
        e["w"] = 1 + 5 * e["n_trips"] / e["n_trips"].max()
        layers.append(pdk.Layer("LineLayer", e, get_source_position=["slon", "slat"], get_target_position=["tlon", "tlat"],
                                get_width="w", get_color=[34, 211, 238, 70], width_units="pixels"))
    layers.append(pdk.Layer("ScatterplotLayer", m, id="stations", get_position=["lon", "lat"], get_radius="radius",
                            get_fill_color="color", get_line_color=[15, 23, 42], line_width_min_pixels=1, stroked=True,
                            pickable=True, auto_highlight=True))
    if trucks is not None and len(trucks):
        tr = trucks.copy()
        tr[["slon", "slat"]] = pos.loc[tr["source"]].values
        tr[["tlon", "tlat"]] = pos.loc[tr["cible"]].values
        layers.append(pdk.Layer("ArcLayer", tr, get_source_position=["slon", "slat"], get_target_position=["tlon", "tlat"],
                                get_source_color=[96, 165, 250], get_target_color=[251, 191, 36], get_width=3, pickable=True))
    view = pdk.ViewState(latitude=m["lat"].mean(), longitude=m["lon"].mean(), zoom=11.3, pitch=0)
    deck = pdk.Deck(layers=layers, initial_view_state=view, map_style=pdk.map_styles.CARTO_DARK,
                    tooltip={"text": "{id} · {name}\nsolde net {net} ({net_ratio} × capacité)\nPageRank {pagerank_gf}"})
    ev = st.pydeck_chart(deck, height=h, on_select="rerun", selection_mode="single-object", key=key)
    sel = (ev.selection.objects.get("stations") or [None])[0] if ev and ev.selection else None
    return m, sel


def legend(extra=""):
    st.caption("🔴 se vide · ⚪ équilibrée · 🔵 sature (solde net / capacité) · taille = PageRank" + extra)


def fiche(m, sel, default_id):
    sid = sel["id"] if sel and sel.get("id") in set(m["id"]) else default_id
    if sid not in set(m["id"]):
        sid = m.sort_values("net_ratio").iloc[0]["id"]
    r = m.set_index("id").loc[sid]
    act = "Réapprovisionner" if r.net_ratio <= -1 else "Délester" if r.net_ratio >= 1 else "Aucune action"
    st.markdown(f"**{sid}** · {r['name']}  \n{r.zone_type.replace('_', ' ')} · {r.quartier}")
    a, b = st.columns(2)
    a.metric("Solde net", fr(r.net), f"{fr(r.net_ratio, 2)} × capacité", delta_color="off")
    b.metric("Capacité", f"{int(r.capacity)} places")
    a.metric("PageRank", fr(r.pagerank_gf, 3))
    b.metric("Action", act)


# ------------------------------------------------------------------ 1. Activité
with tabs[0]:
    c1, c2 = st.columns([2, 1])
    k10 = T["kpi_city_10min"]
    k10 = k10[k10["city"].isin(cities) & k10["window_start"].dt.date.between(d0, d1)].sort_values("window_start")
    c1.plotly_chart(style(px.line(k10, x="window_start", y="nb_trajets", color="city", markers=True, color_discrete_map=CITY,
                                  labels={"window_start": "Heure de réception du flux (UTC)", "nb_trajets": "Trajets terminés"},
                                  title="Trajets terminés par fenêtre de 10 min (Delta kpi_city_10min_v3, partie 5)")), width="stretch")
    c1.caption("Le producer horodate chaque événement à l'heure d'envoi : l'axe montre les sessions de streaming (4/12 soir, 5/12 midi).")
    v = T["dash_kpi_vehicle"][T["dash_kpi_vehicle"]["city"].isin(cities)].groupby("vehicle_type", as_index=False)[["ca_mad", "nb_trajets"]].sum()
    v["type"] = v["vehicle_type"].map(VEH)
    c2.plotly_chart(style(px.bar(v.sort_values("ca_mad"), x="ca_mad", y="type", orientation="h", text_auto=".3s",
                                 color_discrete_sequence=["#22D3EE"], labels={"ca_mad": "CA (MAD)", "type": ""},
                                 title="Chiffre d'affaires par type de véhicule")), width="stretch")
    s1, s2 = st.columns(2)
    sd = inday(T["dash_sessions_daily"]).groupby("day", as_index=False).agg(nb_sessions=("nb_sessions", "sum"), duree=("duree_moy_min", "mean"))
    s1.plotly_chart(style(px.bar(sd, x="day", y="nb_sessions", color_discrete_sequence=["#22D3EE"],
                                 hover_data={"duree": ":.1f"}, labels={"day": "", "nb_sessions": "Sessions", "duree": "durée moy. (min)"},
                                 title="Sessions utilisateurs par jour (session window 5 min, Q4c)"), h=280), width="stretch")
    sh = T["dash_sessions_hist"][T["dash_sessions_hist"]["city"].isin(cities)].groupby("nb_trajets", as_index=False)["nb_sessions"].sum()
    s2.plotly_chart(style(px.bar(sh, x="nb_trajets", y="nb_sessions", color_discrete_sequence=["#94A3B8"], log_y=True,
                                 labels={"nb_trajets": "Trajets terminés dans la session", "nb_sessions": "Sessions (échelle log)"},
                                 title="Trajets enchaînés par session"), h=280), width="stretch")

# ------------------------------------------------------------------ 2. Qualité de service
with tabs[1]:
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown("#### Est-ce que ce véhicule est bon ?")
        cand = vs[vs["vehicle_id"].isin(T["dash_vehicle_trips"]["vehicle_id"].unique())].sort_values("nb_pannes", ascending=False)
        lab = {r.vehicle_id: f"{r.vehicle_id} · {VEH.get(r.vehicle_type, r.vehicle_type)} · {int(r.nb_pannes)}/{int(r.nb_locations)} pannes" for r in cand.itertuples()}
        vid = st.selectbox("Véhicule", list(lab), format_func=lab.get)
        r = cand.set_index("vehicle_id").loc[vid]
        flotte = 100 * vs["nb_pannes"].sum() / vs["nb_locations"].sum()
        bad = r.nb_pannes >= 5 and r.taux_pannes_pct > 3 * flotte
        st.markdown(f"{'🔴 **À retirer du service**' if bad else '🟢 **En bon état**'} · {int(r.nb_locations)} locations · "
                    f"{int(r.nb_terminees)} terminées · {int(r.nb_pannes)} pannes ({fr(r.taux_pannes_pct, 1)} %, flotte : {fr(flotte, 1)} %)")
        vt = T["dash_vehicle_trips"][T["dash_vehicle_trips"]["vehicle_id"] == vid].copy()
        vt["issue"] = vt["outcome"].map({"FAULT_REPORTED": "Panne", "ENDED": "Terminé", "CANCELLED": "Annulé", "EN_COURS": "En cours"})
        fig = px.strip(vt, x="start_ts", y="issue", color="issue", hover_data=["trip_id", "city", "start_station"],
                       category_orders={"issue": ["Panne", "Terminé", "Annulé", "En cours"]},
                       color_discrete_map={"Panne": CORAL, "Terminé": "#34D399", "Annulé": GREY, "En cours": "#94A3B8"},
                       labels={"start_ts": "", "issue": ""})
        st.plotly_chart(style(fig, h=240, showlegend=False), width="stretch")
        st.caption("Chaque point = une location du véhicule (dash_vehicle_trips). Règle « à retirer » : ≥ 5 pannes et taux > 3 × la flotte.")
    with c2:
        st.markdown("#### Où sont déclarées les pannes")
        fs = T["dash_fault_stations"][T["dash_fault_stations"]["city"].isin(cities)].copy()
        fs["r"] = 40 + np.sqrt(fs["nb_pannes"]) * 60
        st.pydeck_chart(pdk.Deck(layers=[pdk.Layer("ScatterplotLayer", fs, get_position=["lon", "lat"], get_radius="r",
                                                   get_fill_color=[251, 113, 133, 170], pickable=True)],
                                 initial_view_state=pdk.ViewState(latitude=fs["lat"].mean(), longitude=fs["lon"].mean(),
                                                                  zoom=11 if len(cities) == 1 else 5.2),
                                 map_style=pdk.map_styles.CARTO_DARK, tooltip={"text": "{start_station} : {nb_pannes} pannes"}),
                        height=330)
        top = fs.sort_values("nb_pannes", ascending=False).head(3)
        st.caption("Taille = nombre de pannes · " + " · ".join(f"{a} : {b}" for a, b in zip(top.start_station, top.nb_pannes)))
    sr = T["dash_sliding_rates"]
    sr = sr[sr["city"].isin(cities) & sr["window_start"].dt.date.between(d0, d1)]
    srh = sr.assign(h=sr["window_start"].dt.hour).groupby(["h", "city"], as_index=False)[["nb_fault", "nb_cancel", "nb_trajets"]].sum()
    srh["Pannes"], srh["Annulations"] = 100 * srh.nb_fault / srh.nb_trajets, 100 * srh.nb_cancel / srh.nb_trajets
    a, b = st.columns(2)
    for col, y in [(a, "Pannes"), (b, "Annulations")]:
        col.plotly_chart(style(px.line(srh, x="h", y=y, color="city", markers=True, color_discrete_map=CITY,
                                       labels={"h": "Heure (UTC)", y: "% des trajets"},
                                       title=f"Taux de {y.lower()} par heure de réception (fenêtre glissante 10 min / 5 min, Q4b)"), h=300),
                         width="stretch")

# ------------------------------------------------------------------ 3. Réseau
with tabs[2]:
    vm = st.selectbox("Ville sur la carte", list(CITY), index=list(CITY).index(cities[0]), key=f"vm_res_{cities[0]}")
    c1, c2 = st.columns([2.3, 1])
    with c1:
        m, sel = station_map(vm, key="map_res")
        legend(" · traits = 10 % des arêtes les plus fréquentées, épaisseur = nombre de trajets")
    with c2:
        st.markdown("#### Fiche station")
        fiche(m, sel, m.sort_values("net_ratio").iloc[0]["id"])
        st.markdown("#### Stations les plus centrales")
        st.dataframe(m.sort_values("pagerank_gf", ascending=False).head(5)[["id", "zone_type", "pagerank_gf", "pagerank_gx"]],
                     hide_index=True, width="stretch")
    c3, c4 = st.columns(2)
    co = T["graph_corridors"][T["graph_corridors"]["city"] == vm].sort_values("n_trips", ascending=False).head(8)
    c3.markdown("#### Corridors très fréquentés (99ᵉ centile)")
    c3.dataframe(co[["src", "dst", "n_trips", "avg_duration_min", "avg_distance_km"]], hide_index=True, width="stretch")
    c4.markdown("#### Boucles de 3 stations (motif GraphFrames)")
    c4.dataframe(T["graph_motif_boucle3"][T["graph_motif_boucle3"]["city"] == vm], hide_index=True, width="stretch")

# ------------------------------------------------------------------ 4. Rééquilibrage
with tabs[3]:
    f1, f2, f3 = st.columns([2, 2, 1])
    pp = f1.multiselect("Période", PERIODS, default=PERIODS)
    aa = f2.segmented_control("Action", ["reapprovisionner", "delester"], selection_mode="multi",
                              default=["reapprovisionner", "delester"], format_func=lambda x: x.replace("reapprovisionner", "Réapprovisionner").replace("delester", "Délester"))
    rr = reco[reco["period"].isin(pp) & reco["action"].isin(aa or [])]
    f3.metric("Stations distinctes", fr(rr["id"].nunique()))
    st.caption("Règle (partie 6) : |solde net / capacité| ≥ 1 sur la période · priorité = |solde / capacité| × PageRank.")
    st.dataframe(rr.sort_values("priorite", ascending=False)[["id", "city", "zone_type", "period", "action", "arrivees", "departs",
                                                              "net", "capacity", "net_ratio", "pagerank_gf", "priorite"]],
                 hide_index=True, width="stretch", height=330,
                 column_config={"priorite": st.column_config.ProgressColumn("priorité", min_value=0, max_value=float(reco["priorite"].max()), format="%.2f")})
    st.download_button("Exporter en CSV", rr.to_csv(index=False).encode("utf-8"), "rebalancing.csv")
    c1, c2 = st.columns([2.3, 1])
    with c1:
        vm2 = st.selectbox("Ville sur la carte", list(CITY), index=list(CITY).index(cities[0]), key=f"vm_ree_{cities[0]}")
        trk = T["graph_trucks"][(T["graph_trucks"]["city"] == vm2) & T["graph_trucks"]["period"].isin(pp)]
        m2, sel2 = station_map(vm2, show_edges=False, trucks=trk, key="map_ree", h=420)
        legend(" · arcs bleu → jaune = camion : station à délester → station à réapprovisionner (la plus proche)")
        st.dataframe(trk.sort_values("velos_a_deplacer", ascending=False), hide_index=True, width="stretch", height=200)
    with c2:
        nb = T["graph_net_balance"][T["graph_net_balance"]["city"].isin(cities)]
        nb = nb.assign(a=nb["net"].abs()).groupby("period", as_index=False)["a"].sum()
        st.plotly_chart(style(px.bar(nb, x="period", y="a", category_orders={"period": PERIODS}, color_discrete_sequence=["#22D3EE"],
                                     labels={"period": "", "a": "Σ |solde net| (vélos)"}, title="Déséquilibre par période"), h=320),
                        width="stretch")
        st.markdown("#### Fiche station")
        r2 = rr[rr["city"] == vm2].sort_values("priorite", ascending=False)
        fiche(m2, sel2, r2["id"].iloc[0] if len(r2) else m2["id"].iloc[0])

# ------------------------------------------------------------------ 5. Données & Delta
with tabs[4]:
    st.markdown("#### Pipeline")
    st.markdown("`producer.py` → Kafka `trips` → **Bronze** `lake/bronze/trips_raw` → **Silver** `lake/silver/trips_clean_v3` → "
                "**Gold** `kpi_city_10min` (Delta, partie 5) · `graph_analysis` (partie 6) · `dashboard` (partie 7)")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Tables lues par ce tableau de bord")
        st.dataframe(pd.DataFrame({"table": list(T), "lignes": [len(v) for v in T.values()]}), hide_index=True, width="stretch", height=420)
    with c2:
        st.markdown("#### Historique Delta · `lake/gold/kpi_city_10min_v3`")
        st.dataframe(T["kpi_city_10min_history"], hide_index=True, width="stretch")
        st.caption("Lu avec DESCRIBE HISTORY (instantané) ou deltalake (MinIO) : une version par micro-batch du stream Gold.")
    t = st.selectbox("Aperçu d'une table", sorted(T))
    st.dataframe(T[t].head(300), hide_index=True, width="stretch")
    st.download_button("Télécharger en CSV", T[t].to_csv(index=False).encode("utf-8"), f"{t}.csv")
    if st.button("🔄 Relire les tables"):
        st.cache_data.clear()
        st.rerun()
