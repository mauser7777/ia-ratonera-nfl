import warnings
warnings.filterwarnings("ignore")

import requests
import streamlit as st
import nflreadpy as nfl
import pandas as pd
import numpy as np
import lightgbm as lgb
from scipy.stats import norm, poisson

st.set_page_config(page_title="IA Ratonera NFL", layout="wide")

NFL_TEAMS = {
    "ARI": "Arizona Cardinals", "ATL": "Atlanta Falcons", "BAL": "Baltimore Ravens",
    "BUF": "Buffalo Bills", "CAR": "Carolina Panthers", "CHI": "Chicago Bears",
    "CIN": "Cincinnati Bengals", "CLE": "Cleveland Browns", "DAL": "Dallas Cowboys",
    "DEN": "Denver Broncos", "DET": "Detroit Lions", "GB": "Green Bay Packers",
    "HOU": "Houston Texans", "IND": "Indianapolis Colts", "JAX": "Jacksonville Jaguars",
    "KC": "Kansas City Chiefs", "LA": "Los Angeles Rams", "LAR": "Los Angeles Rams",
    "LAC": "Los Angeles Chargers", "LV": "Las Vegas Raiders", "MIA": "Miami Dolphins",
    "MIN": "Minnesota Vikings", "NE": "New England Patriots", "NO": "New Orleans Saints",
    "NYG": "New York Giants", "NYJ": "New York Jets", "PHI": "Philadelphia Eagles",
    "PIT": "Pittsburgh Steelers", "SEA": "Seattle Seahawks", "SF": "San Francisco 49ers",
    "TB": "Tampa Bay Buccaneers", "TEN": "Tennessee Titans", "WAS": "Washington Commanders",
    "WSH": "Washington Commanders",
}

MARKET_TO_ODDS_API = {
    "QB Yardas Aéreas": "player_pass_yds_alternate",
    "WR/TE Recepciones": "player_receptions_alternate",
    "RB Yardas Tierra": "player_rush_yds_alternate",
    "WR/TE Yardas Rec": "player_reception_yds_alternate",
}


def dec_a_americano(dec):
    if dec <= 1.01:
        return -10000
    if dec >= 2.0:
        return int(round((dec - 1) * 100))
    return int(round(-100 / (dec - 1)))


def americano_a_dec(us):
    if us == 0:
        return 1.01
    if us < 0:
        return (100 / abs(us)) + 1
    return (us / 100) + 1


def estimar_momio_casa(prob_pct, margen=1.06):
    prob_vig = min(0.95, (prob_pct / 100.0) * margen)
    return max(1.05, round(1.0 / prob_vig, 2))


def nombres_coinciden(nombre_nfl, nombre_libro):
    a = nombre_nfl.lower().replace(".", "").replace("'", "").strip().split()
    b = nombre_libro.lower().replace(".", "").replace("'", "").strip().split()
    if not a or not b:
        return False
    if a == b:
        return True
    # Coincidencia por apellido + inicial del nombre
    return (a[-1] == b[-1]) and (a[0][0] == b[0][0])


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

    def correr_mercado(nombre_mercado, posiciones, target_col, vol_col, min_vol, paso_linea, es_conteo=False, es_aereo=False):
        if target_col not in stats.columns or vol_col not in stats.columns:
            return pd.DataFrame()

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
            hit_rate = hits / total_g
            alerta = "OK"
            if r["abs_spread"] >= 10:
                alerta = "Riesgo paliza"
            elif r["cv_6"] >= 0.35:
                alerta = "Volatilidad alta"

            # Índice de seguridad ratonera (premia alta prob, baja varianza y racha sólida)
            bono_domo = 1.5 if (es_aereo and r["es_domo"] == 1) else 0.0
            score = (prob * 100.0) - (r["cv_6"] * 22.0) + (hit_rate * 12.0) + bono_domo

            game_key = "-".join(sorted([str(r["team"]), str(r["opponent"])]))
            resultados.append({
                "Mercado": nombre_mercado,
                "Jugador": r["Jugador"],
                "Equipo": r["team"],
                "Partido": f"{r['team']} vs {r['opponent']}",
                "Domo": "Sí" if r["es_domo"] == 1 else "No",
                "Linea_Num": linea,
                "Linea_Ratonera": f"{linea}+",
                "Piso_IA_20": round(r["Pred_P20"], 1),
                "Mediana_IA": round(r["Pred_P50"], 1),
                "Prob_IA_%": round(prob * 100, 1),
                "Hit_L6": f"{hits}/{total_g}",
                "CV": round(r["cv_6"], 2),
                "Score_IA": round(score, 1),
                "Alerta": alerta,
                "_hit_rate": hit_rate,
                "_game_key": game_key,
            })

        out = pd.DataFrame(resultados)
        out = out[(out["Prob_IA_%"] >= 75.0) & (out["_hit_rate"] >= 0.65)]
        return out.sort_values(["Score_IA", "Prob_IA_%"], ascending=[False, False])

    top_qb   = correr_mercado("QB Yardas Aéreas", ["QB"], "passing_yards", "attempts", min_vol=22, paso_linea=25, es_aereo=True)
    top_rec  = correr_mercado("WR/TE Recepciones", ["WR", "TE"], "receptions", "targets", min_vol=5.5, paso_linea=1, es_conteo=True, es_aereo=True)
    top_ryds = correr_mercado("WR/TE Yardas Rec", ["WR", "TE"], "receiving_yards", "targets", min_vol=6.0, paso_linea=10, es_aereo=True)
    top_rb   = correr_mercado("RB Yardas Tierra", ["RB"], "rushing_yards", "carries", min_vol=12, paso_linea=10)

    tabla = pd.concat([top_qb, top_rec, top_ryds, top_rb], ignore_index=True)
    return temporada_actual, semana_obj, tabla


def armar_parlay_automatico(df, num_patas, modo, evitar_mismo_partido):
    if df.empty:
        return pd.DataFrame()

    if modo == "Ultra Ratonero (máxima seguridad)":
        pool = df[(df["Alerta"] == "OK") & (df["Prob_IA_%"] >= 82.0) & (df["_hit_rate"] >= 0.80)].copy()
        if len(pool) < num_patas:
            pool = df[(df["Alerta"] == "OK") & (df["Prob_IA_%"] >= 78.0)].copy()
    else:
        pool = df[(df["Alerta"] == "OK") & (df["Prob_IA_%"] >= 76.0)].copy()

    if pool.empty:
        pool = df.copy()

    pool = pool.sort_values(["Score_IA", "Prob_IA_%"], ascending=[False, False])

    elegidas = []
    jugadores_usados = set()
    partidos_usados = set()

    for _, row in pool.iterrows():
        if row["Jugador"] in jugadores_usados:
            continue
        if evitar_mismo_partido and row["_game_key"] in partidos_usados:
            continue
        elegidas.append(row)
        jugadores_usados.add(row["Jugador"])
        partidos_usados.add(row["_game_key"])
        if len(elegidas) == num_patas:
            break

    return pd.DataFrame(elegidas)


@st.cache_data(ttl=3600, show_spinner="Consultando momios en vivo (FanDuel / DraftKings)...")
def consultar_momios_vivo(api_key, picks_clave):
    """
    Consulta The Odds API únicamente para los partidos del parlay generado
    (ahorra créditos de la cuenta gratuita).
    picks_clave: tupla de (Jugador, Equipo, Mercado, Linea_Num)
    """
    base = "https://api.the-odds-api.com/v4/sports/americanfootball_nfl"
    r_ev = requests.get(f"{base}/events", params={"apiKey": api_key}, timeout=15)
    if r_ev.status_code != 200:
        return {}, None, f"Error de API ({r_ev.status_code}): revisa tu API Key."

    eventos = r_ev.json()
    eventos_por_equipo = {}
    for ev in eventos:
        eventos_por_equipo[ev["home_team"]] = ev["id"]
        eventos_por_equipo[ev["away_team"]] = ev["id"]

    # Agrupar mercados necesarios por evento para hacer el mínimo de llamadas
    mercados_por_evento = {}
    mapa_pick_evento = {}
    for jug, eq, merc, linea in picks_clave:
        nombre_eq = NFL_TEAMS.get(eq)
        ev_id = eventos_por_equipo.get(nombre_eq)
        m_key = MARKET_TO_ODDS_API.get(merc)
        if ev_id and m_key:
            mercados_por_evento.setdefault(ev_id, set()).add(m_key)
            mapa_pick_evento[(jug, merc, linea)] = (ev_id, m_key)

    resultados = {}
    restantes = None

    for ev_id, m_set in mercados_por_evento.items():
        r_odds = requests.get(
            f"{base}/events/{ev_id}/odds",
            params={
                "apiKey": api_key,
                "bookmakers": "fanduel,draftkings",
                "markets": ",".join(sorted(m_set)),
                "oddsFormat": "decimal",
            },
            timeout=15,
        )
        restantes = r_odds.headers.get("x-requests-remaining", restantes)
        if r_odds.status_code != 200:
            continue

        data = r_odds.json()
        for (jug, merc, linea), (p_ev_id, p_mkey) in mapa_pick_evento.items():
            if p_ev_id != ev_id:
                continue
            target_pt = linea - 0.5
            mejor = None
            for bk in data.get("bookmakers", []):
                for mk in bk.get("markets", []):
                    if mk.get("key") != p_mkey:
                        continue
                    for out in mk.get("outcomes", []):
                        if out.get("name") != "Over":
                            continue
                        if not nombres_coinciden(jug, out.get("description", "")):
                            continue
                        pt = out.get("point")
                        if pt is None:
                            continue
                        diff = abs(float(pt) - target_pt)
                        if diff <= 1.0:
                            cand = (diff, float(out["price"]), bk.get("title", "Libro"), float(pt))
                            if mejor is None or cand[0] < mejor[0]:
                                mejor = cand
            if mejor:
                resultados[(jug, merc, linea)] = {
                    "decimal": round(mejor[1], 2),
                    "fuente": mejor[2],
                    "linea_libro": mejor[3],
                }

    return resultados, restantes, None


# --- BARRA LATERAL ---
st.title("IA Ratonera NFL · Generador Automático")

with st.sidebar:
    st.header("Configurar Parlay IA")
    num_patas = st.slider("Número de patas", 2, 6, 3)
    modo_riesgo = st.radio(
        "Nivel de seguridad",
        ["Ultra Ratonero (máxima seguridad)", "Ratonero Balanceado"],
        index=0,
    )
    evitar_mismo_juego = st.checkbox(
        "Evitar repetir partido (recomendado en Draftea)",
        value=True,
        help="En Draftea combinar jugadas del mismo partido aplica ajuste por correlación."
    )
    formato_momio = st.radio("Formato de momios (Draftea)", ["Decimal (x)", "Americano (+/-)"], index=0)
    monto_apuesta = st.number_input("Monto a jugar ($ MXN)", min_value=10, value=100, step=50)

    st.divider()
    st.header("Momios en Vivo (Opcional)")
    api_key_secret = st.secrets.get("ODDS_API_KEY", "") if hasattr(st, "secrets") else ""
    odds_api_key = st.text_input(
        "API Key de The Odds API",
        value=api_key_secret,
        type="password",
        help="Gratis en the-odds-api.com (500 créditos/mes). Jala líneas de FanDuel/DraftKings como referencia de Draftea."
    )
    st.caption("Sin API Key, la IA estima el multiplicador justo de mercado y puedes ajustar el de Draftea en 1 clic.")

    st.divider()
    if st.button("Actualizar estadísticas NFL"):
        st.cache_data.clear()
        st.rerun()

temporada, semana, df_picks = generar_predicciones_nfl()
st.caption(f"Temporada {temporada} · Semana {semana} · Mercados: Yardas Aéreas, Recepciones, Yardas Rec y Yardas Tierra.")

if df_picks.empty:
    st.warning("No se encontraron candidatos para esta semana.")
    st.stop()

# --- SECCIÓN 1: PARLAY AUTOMÁTICO GENERADO POR LA IA ---
st.subheader(f"Parlay Recomendado por la IA ({num_patas} patas)")

parlay_ia = armar_parlay_automatico(df_picks, num_patas, modo_riesgo, evitar_mismo_juego)

if parlay_ia.empty:
    st.warning("No hay suficientes jugadas seguras con los filtros actuales.")
    st.stop()

# Botón opcional para jalar momios en vivo solo de estas patas
momios_vivo = {}
if odds_api_key:
    if st.button("Traer momios en vivo (FanDuel / DraftKings) para este parlay"):
        picks_clave = tuple(
            (r["Jugador"], r["Equipo"], r["Mercado"], int(r["Linea_Num"]))
            for _, r in parlay_ia.iterrows()
        )
        res_vivo, restantes, err = consultar_momios_vivo(odds_api_key, picks_clave)
        if err:
            st.error(err)
        else:
            st.session_state["momios_vivo"] = res_vivo
            if restantes is not None:
                st.success(f"Momios actualizados. Créditos restantes este mes: {restantes}")

momios_vivo = st.session_state.get("momios_vivo", {})

# Mostrar tarjetas limpias del parlay + ajuste rápido con lo que veas en Draftea
st.markdown("Verifica o ajusta el multiplicador exacto que te muestra **Draftea** en cada pata:")

prob_conjunta = 1.0
cuota_parlay = 1.0
detalle_ticket = []

for idx, (_, r) in enumerate(parlay_ia.iterrows()):
    clave = (r["Jugador"], r["Mercado"], int(r["Linea_Num"]))
    info_vivo = momios_vivo.get(clave)

    if info_vivo:
        dec_default = info_vivo["decimal"]
        origen = f"En vivo ({info_vivo['fuente']})"
    else:
        dec_default = estimar_momio_casa(r["Prob_IA_%"])
        origen = "Estimado mercado"

    c1, c2, c3, c4 = st.columns([3.2, 1.5, 1.6, 1.7])
    with c1:
        st.markdown(f"**{idx + 1}. {r['Jugador']} — {r['Mercado']} {r['Linea_Ratonera']}**")
        st.caption(f"{r['Partido']} · Domo: {r['Domo']} · Piso IA: {r['Piso_IA_20']} · Hit L6: {r['Hit_L6']} · CV: {r['CV']}")
    with c2:
        st.metric("Prob. IA", f"{r['Prob_IA_%']}%")
    with c3:
        if formato_momio == "Decimal (x)":
            cuota_dec = st.number_input(
                f"Momio Draftea ({origen})",
                min_value=1.01, max_value=20.0, value=float(dec_default),
                step=0.01, format="%.2f", key=f"dec_{idx}_{r['Jugador']}_{r['Mercado']}"
            )
        else:
            us_default = dec_a_americano(dec_default)
            momio_us = st.number_input(
                f"Momio Draftea ({origen})",
                value=int(us_default), step=10, key=f"us_{idx}_{r['Jugador']}_{r['Mercado']}"
            )
            cuota_dec = americano_a_dec(momio_us)
    with c4:
        prob_ia = r["Prob_IA_%"] / 100.0
        ev_ind = ((prob_ia * cuota_dec) - 1) * 100
        estado = "BUEN VALOR" if ev_ind >= 0 else "ALGO CARA"
        st.metric("Valor (+EV)", f"{ev_ind:+.1f}%", delta=estado, delta_color="normal" if ev_ind >= 0 else "inverse")

    prob_conjunta *= prob_ia
    cuota_parlay *= cuota_dec
    detalle_ticket.append({
        "Jugador": r["Jugador"],
        "Mercado": r["Mercado"],
        "Línea": r["Linea_Ratonera"],
        "Partido": r["Partido"],
        "Prob IA (%)": r["Prob_IA_%"],
        "Momio (x)": round(cuota_dec, 2),
        "Momio (US)": f"{dec_a_americano(cuota_dec):+d}",
        "EV (%)": round(ev_ind, 1),
    })

ev_total = ((prob_conjunta * cuota_parlay) - 1) * 100
momio_parlay_us = dec_a_americano(cuota_parlay)
cobro_estimado = monto_apuesta * cuota_parlay

st.divider()
m1, m2, m3, m4 = st.columns(4)
m1.metric("Multiplicador Parlay", f"{cuota_parlay:.2f}x", delta=f"US {momio_parlay_us:+d}", delta_color="off")
m2.metric("Prob. Real de Acierto", f"{prob_conjunta * 100:.1f}%")
m3.metric("Cobro Estimado", f"${cobro_estimado:,.2f} MXN", delta=f"Ganancia: +${cobro_estimado - monto_apuesta:,.2f}", delta_color="off")
m4.metric("Veredicto IA", "JUGAR" if (prob_conjunta >= 0.50 and ev_total >= -3.0) else "REVISAR MOMIOS", delta=f"EV: {ev_total:+.1f}%")

if ev_total < 0:
    st.info("Nota: Si Draftea te ofrece un multiplicador ligeramente mejor al estimado arriba, ajústalo en las cajitas para ver si pasa a positivo (+EV).")

# --- SECCIÓN 2: TABLA COMPLETA DE CANDIDATOS ---
st.divider()
with st.expander(f"Ver todos los candidatos seguros de la semana ({len(df_picks)})"):
    cols_mostrar = [
        "Mercado", "Jugador", "Partido", "Domo", "Linea_Ratonera",
        "Piso_IA_20", "Mediana_IA", "Prob_IA_%", "Hit_L6", "CV", "Score_IA", "Alerta"
    ]
    st.dataframe(df_picks[cols_mostrar], use_container_width=True, hide_index=True)
