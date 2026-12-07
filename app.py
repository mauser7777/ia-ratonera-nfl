import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import nflreadpy as nfl
import pandas as pd
import numpy as np
import lightgbm as lgb
from scipy.stats import norm, poisson

st.set_page_config(page_title="IA Ratonera NFL", layout="wide")


@st.cache_data(ttl=21600, show_spinner="Descargando temporadas NFL y entrenando IA...")
def generar_predicciones_nfl():
    temporada_actual = nfl.get_current_season()
    temporadas = [temporada_actual - 2, temporada_actual - 1, temporada_actual]

    stats = nfl.load_player_stats(temporadas).to_pandas()
    sched = nfl.load_schedules(temporadas).to_pandas()

    team_col = "team" if "team" in stats.columns else "recent_team"
    stats = stats.rename(columns={team_col: "team"})
    if "season_type" in stats.columns:
        stats = stats[stats["season_type"] == "REG"].copy()
    if "game_type" in sched.columns:
        sched = sched[sched["game_type"] == "REG"].copy()

    sched_actual = sched[sched["season"] == temporada_actual]
    pendientes = sched_actual[sched_actual["result"].isna()]
    semana_obj = int(pendientes["week"].min()) if len(pendientes) > 0 else int(sched_actual["week"].max())

    s = sched[["season", "week", "home_team", "away_team", "spread_line", "total_line", "roof"]].copy()
    s["es_domo"] = s["roof"].isin(["dome", "closed"]).astype(int)
    s["spread_line"] = s["spread_line"].fillna(0)
    s["total_line"] = s["total_line"].fillna(44.5)

    home = pd.DataFrame({
        "season": s["season"], "week": s["week"], "team": s["home_team"],
        "opponent": s["away_team"], "is_home": 1, "team_spread": s["spread_line"],
        "total_line": s["total_line"], "es_domo": s["es_domo"]
    })
    away = pd.DataFrame({
        "season": s["season"], "week": s["week"], "team": s["away_team"],
        "opponent": s["home_team"], "is_home": 0, "team_spread": -s["spread_line"],
        "total_line": s["total_line"], "es_domo": s["es_domo"]
    })
    team_games = pd.concat([home, away], ignore_index=True)
    team_games["abs_spread"] = team_games["team_spread"].abs()

    def correr_mercado(nombre_mercado, posiciones, target_col, vol_col, min_vol, paso_linea, es_conteo=False):
        df = stats[stats["position"].isin(posiciones)].copy()
        df[target_col] = df[target_col].fillna(0)
        df[vol_col] = df[vol_col].fillna(0)
        df = df.merge(team_games, on=["season", "week", "team"], how="inner")

        def_sem = df.groupby(["season", "week", "opponent"], as_index=False)[target_col].sum()
        def_sem = def_sem.sort_values(["opponent", "season", "week"])
        def_sem["def_allowed_L5"] = def_sem.groupby("opponent")[target_col].transform(
            lambda x: x.shift(1).rolling(5, min_periods=2).mean()
        )
        def_actual = def_sem.groupby("opponent")[target_col].apply(
            lambda x: x.tail(5).mean()
        ).reset_index(name="def_allowed_L5")

        df = df.merge(
            def_sem[["season", "week", "opponent", "def_allowed_L5"]],
            on=["season", "week", "opponent"], how="left"
        )
        df = df[df[vol_col] >= 1].sort_values(["player_id", "season", "week"]).copy()

        g = df.groupby("player_id")
        df["media_5"]   = g[target_col].transform(lambda x: x.shift(1).rolling(5, min_periods=3).mean())
        df["p20_6"]     = g[target_col].transform(lambda x: x.shift(1).rolling(6, min_periods=3).quantile(0.20))
        df["std_6"]     = g[target_col].transform(lambda x: x.shift(1).rolling(6, min_periods=3).std())
        df["vol_5"]     = g[vol_col].transform(lambda x: x.shift(1).rolling(5, min_periods=3).mean())
        df["vol_min_5"] = g[vol_col].transform(lambda x: x.shift(1).rolling(5, min_periods=3).min())
        df["cv_6"]      = df["std_6"] / (df["media_5"] + 1e-5)

        feats = [
            "media_5", "p20_6", "std_6", "cv_6", "vol_5", "vol_min_5",
            "def_allowed_L5", "is_home", "team_spread", "abs_spread", "total_line", "es_domo"
        ]

        train = df[(df["season"] < temporada_actual) | (df["week"] < semana_obj)].dropna(subset=feats + [target_col])
        params = dict(
            n_estimators=250, learning_rate=0.03, max_depth=4,
            min_child_samples=25, random_state=42, verbose=-1
        )
        m_p20 = lgb.LGBMRegressor(objective="quantile", alpha=0.20, **params).fit(train[feats], train[target_col])
        m_p50 = lgb.LGBMRegressor(objective="quantile", alpha=0.50, **params).fit(train[feats], train[target_col])

        hist = df[(df["season"] < temporada_actual) | (df["week"] < semana_obj)].copy()
        activos_ids = hist[
            (hist["season"] == temporada_actual) & (hist["week"] >= max(1, semana_obj - 3))
        ]["player_id"].unique()

        filas_pred = []
        for pid, grp in hist[hist["player_id"].isin(activos_ids)].groupby("player_id"):
            if len(grp) < 4:
                continue
            ult6 = grp.tail(6)
            ult5 = grp.tail(5)
            vol_5 = ult5[vol_col].mean()
            if vol_5 < min_vol:
                continue
            media_5 = ult5[target_col].mean()
            std_6 = ult6[target_col].std()
            filas_pred.append({
                "player_id": pid,
                "Jugador": grp["player_display_name"].iloc[-1],
                "team": grp["team"].iloc[-1],
                "media_5": media_5,
                "p20_6": ult6[target_col].quantile(0.20),
                "std_6": std_6,
                "cv_6": std_6 / (media_5 + 1e-5),
                "vol_5": vol_5,
                "vol_min_5": ult5[vol_col].min(),
                "ult6_vals": ult6[target_col].tolist()
            })

        if not filas_pred:
            return pd.DataFrame()

        pred_df = pd.DataFrame(filas_pred)
        juegos_obj = team_games[(team_games["season"] == temporada_actual) & (team_games["week"] == semana_obj)]
        pred_df = pred_df.merge(juegos_obj, on="team", how="inner")
        pred_df = pred_df.merge(def_actual, on="opponent", how="left")
        pred_df["def_allowed_L5"] = pred_df["def_allowed_L5"].fillna(pred_df["def_allowed_L5"].median())

        if pred_df.empty:
            return pd.DataFrame()

        pred_df["Pred_P20"] = m_p20.predict(pred_df[feats])
        pred_df["Pred_P50"] = np.maximum(m_p50.predict(pred_df[feats]), pred_df["Pred_P20"] + 0.5)

        resultados = []
        for _, r in pred_df.iterrows():
            if es_conteo:
                linea = max(2, int(np.floor(r["Pred_P20"])))
                sigma = max((r["Pred_P50"] - r["Pred_P20"]) / 0.8416, 0.75)
                prob = min(
                    1 - norm.cdf(linea - 0.5, loc=r["Pred_P50"], scale=sigma),
                    1 - poisson.cdf(linea - 1, mu=r["Pred_P50"])
                )
            else:
                linea = max(paso_linea, int(np.floor(r["Pred_P20"] / paso_linea) * paso_linea))
                sigma = max((r["Pred_P50"] - r["Pred_P20"]) / 0.8416, 1.0)
                prob = 1 - norm.cdf(linea, loc=r["Pred_P50"], scale=sigma)

            hits = sum(v >= linea for v in r["ult6_vals"])
            total_g = len(r["ult6_vals"])
            alerta = "OK"
            if r["abs_spread"] >= 10:
                alerta = "Riesgo paliza"
            elif r["cv_6"] >= 0.35:
                alerta = "Volatilidad alta"

            resultados.append({
                "Mercado": nombre_mercado,
                "Jugador": r["Jugador"],
                "Partido": f"{r['team']} vs {r['opponent']}",
                "Domo": "Sí" if r["es_domo"] == 1 else "No",
                "Linea_Ratonera": f"{linea}+",
                "Piso_IA_20": round(r["Pred_P20"], 1),
                "Mediana_IA": round(r["Pred_P50"], 1),
                "Prob_IA_%": round(prob * 100, 1),
                "Hit_L6": f"{hits}/{total_g}",
                "CV": round(r["cv_6"], 2),
                "Alerta": alerta,
                "_hit_rate": hits / total_g
            })

        out = pd.DataFrame(resultados)
        out = out[(out["Prob_IA_%"] >= 75.0) & (out["_hit_rate"] >= 0.65)]
        return out.sort_values(["Prob_IA_%", "CV"], ascending=[False, True]).drop(columns=["_hit_rate"])

    top_qb  = correr_mercado("QB Yardas Aéreas", ["QB"], "passing_yards", "attempts", min_vol=22, paso_linea=25)
    top_rec = correr_mercado("WR/TE Recepciones", ["WR", "TE"], "receptions", "targets", min_vol=5.5, paso_linea=1, es_conteo=True)
    top_rb  = correr_mercado("RB Yardas Tierra", ["RB"], "rushing_yards", "carries", min_vol=12, paso_linea=10)

    tabla = pd.concat([top_qb, top_rec, top_rb], ignore_index=True)
    return temporada_actual, semana_obj, tabla


# --- INTERFAZ WEB ---
st.title("IA Ratonera NFL")

with st.sidebar:
    st.header("Filtros")
    prob_min = st.slider("Probabilidad mínima IA (%)", 75, 95, 80)
    solo_ok = st.checkbox("Solo picks sin alertas (OK)", value=True)
    mercados_sel = st.multiselect(
        "Mercados",
        ["QB Yardas Aéreas", "WR/TE Recepciones", "RB Yardas Tierra"],
        default=["QB Yardas Aéreas", "WR/TE Recepciones", "RB Yardas Tierra"]
    )
    if st.button("Actualizar datos ahora"):
        st.cache_data.clear()
        st.rerun()

temporada, semana, df_picks = generar_predicciones_nfl()
st.caption(f"Temporada {temporada} · Semana {semana} · Los datos se guardan en caché 6 horas para carga rápida.")

if df_picks.empty:
    st.warning("No se encontraron candidatos para esta semana.")
    st.stop()

df_filtrado = df_picks[
    (df_picks["Prob_IA_%"] >= prob_min) &
    (df_picks["Mercado"].isin(mercados_sel))
].copy()

if solo_ok:
    df_filtrado = df_filtrado[df_filtrado["Alerta"] == "OK"]

st.subheader(f"Candidatos encontrados ({len(df_filtrado)})")
st.dataframe(df_filtrado, use_container_width=True, hide_index=True)

# --- CALCULADORA INTERACTIVA DE PARLAY (+EV) ---
st.divider()
st.subheader("Armador y Validador de Parlay (+EV)")

df_filtrado["Etiqueta"] = (
    df_filtrado["Jugador"] + " | " + df_filtrado["Mercado"] +
    " " + df_filtrado["Linea_Ratonera"] + " (" + df_filtrado["Prob_IA_%"].astype(str) + "%)"
)

elegidos = st.multiselect("Selecciona tus patas (recomendado 2 a 4):", df_filtrado["Etiqueta"].tolist())

if elegidos:
    prob_parlay = 1.0
    cuota_parlay = 1.0
    resumen = []

    cols = st.columns(min(len(elegidos), 4))
    for i, etiq in enumerate(elegidos):
        fila = df_filtrado[df_filtrado["Etiqueta"] == etiq].iloc[0]
        with cols[i % 4]:
            momio_us = st.number_input(
                f"Momio: {fila['Jugador']} {fila['Linea_Ratonera']}",
                value=-400, step=10, key=f"momio_{i}"
            )

        prob_ia = fila["Prob_IA_%"] / 100.0
        cuota_dec = (100 / abs(momio_us)) + 1 if momio_us < 0 else (momio_us / 100) + 1
        prob_casa = 1 / cuota_dec
        ev_ind = ((prob_ia * cuota_dec) - 1) * 100

        prob_parlay *= prob_ia
        cuota_parlay *= cuota_dec
        resumen.append({
            "Pick": f"{fila['Jugador']} ({fila['Linea_Ratonera']})",
            "Prob IA (%)": fila["Prob_IA_%"],
            "Prob Casa (%)": round(prob_casa * 100, 1),
            "EV (%)": round(ev_ind, 2),
            "Veredicto": "BUENA" if ev_ind > 0 else "CARA"
        })

    ev_total = ((prob_parlay * cuota_parlay) - 1) * 100
    momio_parlay_us = int((cuota_parlay - 1) * 100) if cuota_parlay >= 2 else int(-100 / (cuota_parlay - 1))

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Momio Parlay", f"{momio_parlay_us:+d} ({cuota_parlay:.2f})")
    m2.metric("Prob. Real Conjunta", f"{prob_parlay * 100:.1f}%")
    m3.metric("Ventaja Total (EV)", f"{ev_total:+.2f}%")
    m4.metric("Recomendación", "APROBADO" if ev_total > 0 else "DESCARTAR")

    st.dataframe(pd.DataFrame(resumen), use_container_width=True, hide_index=True)
