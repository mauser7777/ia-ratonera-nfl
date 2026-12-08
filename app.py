import re
import unicodedata
import warnings
warnings.filterwarnings("ignore")

from datetime import datetime, timedelta
import requests
import streamlit as st
import nflreadpy as nfl
import pandas as pd
import numpy as np
import lightgbm as lgb
from scipy.stats import norm, poisson

st.set_page_config(page_title="IA NFL · Picks y Parlays", layout="wide")

ESTADIOS_NFL = {
    "ARI": (33.5276, -112.2626), "ATL": (33.7554, -84.4008), "BAL": (39.2780, -76.6227),
    "BUF": (42.7738, -78.7870),  "CAR": (35.2258, -80.8528), "CHI": (41.8623, -87.6167),
    "CIN": (39.0954, -84.5160),  "CLE": (41.5061, -81.6995), "DAL": (32.7473, -97.0945),
    "DEN": (39.7439, -105.0201), "DET": (42.3400, -83.0456), "GB":  (44.5013, -88.0622),
    "HOU": (29.6847, -95.4107),  "IND": (39.7601, -86.1639), "JAX": (30.3239, -81.6373),
    "KC":  (39.0489, -94.4839),  "LA":  (33.9535, -118.3390),"LAC": (33.9535, -118.3390),
    "LV":  (36.0909, -115.1833), "MIA": (25.9580, -80.2389), "MIN": (44.9736, -93.2575),
    "NE":  (42.0909, -71.2643),  "NO":  (29.9511, -90.0812), "NYG": (40.8128, -74.0742),
    "NYJ": (40.8128, -74.0742),  "PHI": (39.9008, -75.1675), "PIT": (40.4468, -80.0158),
    "SEA": (47.5952, -122.3316), "SF":  (37.4032, -121.9698),"TB":  (27.9759, -82.5033),
    "TEN": (36.1665, -86.7713),  "WAS": (38.9076, -76.8645),
}

TEAM_NAME_TO_ABBR = {
    "Arizona Cardinals": "ARI", "Atlanta Falcons": "ATL", "Baltimore Ravens": "BAL",
    "Buffalo Bills": "BUF", "Carolina Panthers": "CAR", "Chicago Bears": "CHI",
    "Cincinnati Bengals": "CIN", "Cleveland Browns": "CLE", "Dallas Cowboys": "DAL",
    "Denver Broncos": "DEN", "Detroit Lions": "DET", "Green Bay Packers": "GB",
    "Houston Texans": "HOU", "Indianapolis Colts": "IND", "Jacksonville Jaguars": "JAX",
    "Kansas City Chiefs": "KC", "Los Angeles Rams": "LA", "Los Angeles Chargers": "LAC",
    "Las Vegas Raiders": "LV", "Miami Dolphins": "MIA", "Minnesota Vikings": "MIN",
    "New England Patriots": "NE", "New Orleans Saints": "NO", "New York Giants": "NYG",
    "New York Jets": "NYJ", "Philadelphia Eagles": "PHI", "Pittsburgh Steelers": "PIT",
    "Seattle Seahawks": "SEA", "San Francisco 49ers": "SF", "Tampa Bay Buccaneers": "TB",
    "Tennessee Titans": "TEN", "Washington Commanders": "WAS",
}

ESTATUS_VETO = {
    "out", "doubtful", "injured reserve", "ir", "pup", "physically unable to perform",
    "suspended", "inactive", "nfi", "non-football injury", "covid-19", "reserve"
}

TODOS_MERCADOS = [
    "Moneyline",
    "Spread",
    "Goles de Campo Totales",
    "QB Yardas de Pase",
    "QB Pases Completos",
    "QB Pases de TD",
    "WR/TE Yardas de Recepción",
    "WR/TE Recepciones",
    "RB Yardas de Carrera",
    "RB Acarreos",
]


def norm_team(abbr):
    if not abbr:
        return ""
    mapa = {"LAR": "LA", "WSH": "WAS", "JAC": "JAX", "OAK": "LV", "STL": "LA", "SD": "LAC"}
    a = str(abbr).upper().strip()
    return mapa.get(a, a)


def norm_name(nombre):
    s = unicodedata.normalize("NFKD", str(nombre)).encode("ascii", "ignore").decode("ascii")
    s = s.lower().replace(".", "").replace("'", "").replace("-", " ")
    s = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", s)
    return " ".join(s.split())


def clave_nombre_corta(nombre):
    partes = norm_name(nombre).split()
    if len(partes) < 2:
        return norm_name(nombre)
    return f"{partes[0][0]}_{partes[-1]}"


def dec_a_americano(dec):
    if dec <= 1.01:
        return -10000
    if dec >= 2.0:
        return int(round((dec - 1) * 100))
    return int(round(-100 / (dec - 1)))


def americano_a_dec(us):
    if us is None or pd.isna(us) or us == 0:
        return None
    us = float(us)
    if us < 0:
        return (100.0 / abs(us)) + 1.0
    return (us / 100.0) + 1.0


def estimar_momio_casa(prob_pct, margen=1.05):
    prob_vig = min(0.92, max(0.15, (prob_pct / 100.0) * margen))
    return max(1.08, round(1.0 / prob_vig, 2))


def fmt_spread(val):
    if val == 0:
        return "PK"
    return f"{val:+.1f}".replace(".0", ".0")


# --- 1. LESIONADOS EN VIVO (ESPN) ---
@st.cache_data(ttl=1800, show_spinner="Consultando lesionados NFL en vivo...")
def obtener_lesionados_nfl():
    por_nombre, por_equipo_corta = {}, {}
    total_cargados, error = 0, None
    try:
        r = requests.get(
            "https://site.api.espn.com/apis/site/v2/sports/football/nfl/injuries",
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=15,
        )
        r.raise_for_status()
        data = r.json()
        for team_block in data.get("injuries", []):
            team_abbr = norm_team(TEAM_NAME_TO_ABBR.get(team_block.get("displayName", ""), ""))
            for item in team_block.get("injuries", []):
                ath = item.get("athlete", {}) or {}
                nombre = ath.get("displayName") or ath.get("fullName") or ""
                if not nombre:
                    continue
                ath_team = norm_team((ath.get("team") or {}).get("abbreviation", "")) or team_abbr
                status_raw = str(item.get("status", "")).strip()
                details = item.get("details", {}) or {}
                fantasy_st = str((details.get("fantasyStatus") or {}).get("description", "")).strip()
                lesion_tipo = str(details.get("type", "") or "").strip()
                status_eval = (status_raw or fantasy_st).lower()

                if any(v in status_eval for v in ESTATUS_VETO):
                    categoria = "OUT"
                elif "questionable" in status_eval or "day-to-day" in status_eval or "probable" in status_eval:
                    categoria = "QUESTIONABLE"
                elif status_eval in ("active", "healthy", ""):
                    continue
                else:
                    categoria = "QUESTIONABLE"

                info = {
                    "jugador": nombre, "equipo": ath_team,
                    "status": status_raw or fantasy_st or "Lesionado",
                    "categoria": categoria, "lesion": lesion_tipo,
                }
                por_nombre[norm_name(nombre)] = info
                if ath_team:
                    por_equipo_corta[(ath_team, clave_nombre_corta(nombre))] = info
                total_cargados += 1
    except Exception as e:
        error = f"No se pudo conectar al reporte de lesionados ({e})."
    return por_nombre, por_equipo_corta, total_cargados, error


def buscar_estado_lesion(jugador, equipo, por_nombre, por_equipo_corta):
    info = por_nombre.get(norm_name(jugador))
    if info:
        return info
    return por_equipo_corta.get((norm_team(equipo), clave_nombre_corta(jugador)))


# --- 2. CLIMA EN VIVO AL KICKOFF (OPEN-METEO) ---
@st.cache_data(ttl=3600, show_spinner="Consultando clima en estadios NFL...")
def obtener_clima_partidos(partidos_clave):
    clima_por_local = {}
    hoy = (datetime.utcnow() - timedelta(hours=6)).date()

    for home_team, gameday, gametime, es_domo, es_neutral in partidos_clave:
        ht = norm_team(home_team)
        if es_domo == 1:
            clima_por_local[ht] = {
                "estado": "DOMO", "texto": "Domo (Controlado)",
                "viento": 0.0, "rafagas": 0.0, "lluvia": 0.0, "temp": 21.0,
            }
            continue
        if es_neutral == 1 or ht not in ESTADIOS_NFL or not gameday:
            clima_por_local[ht] = {
                "estado": "SIN_DATOS", "texto": "Sede neutral / Sin pronóstico",
                "viento": 0.0, "rafagas": 0.0, "lluvia": 0.0, "temp": None,
            }
            continue

        try:
            fecha_juego = datetime.strptime(str(gameday)[:10], "%Y-%m-%d").date()
            dias_diff = (fecha_juego - hoy).days
            if dias_diff < -1 or dias_diff > 15:
                clima_por_local[ht] = {
                    "estado": "SIN_DATOS", "texto": f"Fuera de rango ({gameday})",
                    "viento": 0.0, "rafagas": 0.0, "lluvia": 0.0, "temp": None,
                }
                continue

            lat, lon = ESTADIOS_NFL[ht]
            r = requests.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": lat, "longitude": lon,
                    "hourly": "temperature_2m,precipitation,precipitation_probability,wind_speed_10m,wind_gusts_10m",
                    "timezone": "America/New_York",
                    "start_date": str(fecha_juego), "end_date": str(fecha_juego),
                },
                timeout=10,
            )
            r.raise_for_status()
            hourly = r.json().get("hourly", {})
            tiempos = hourly.get("time", [])
            hora_kick = int(str(gametime).split(":")[0]) if (gametime and ":" in str(gametime)) else 13
            horas_obj = [f"{fecha_juego}T{min(23, hora_kick + h):02d}:00" for h in range(3)]
            idxs = [tiempos.index(h) for h in horas_obj if h in tiempos]
            if not idxs and tiempos:
                idxs = [min(hora_kick, len(tiempos) - 1)]

            temps = [hourly["temperature_2m"][i] for i in idxs if hourly.get("temperature_2m")]
            vientos = [hourly["wind_speed_10m"][i] for i in idxs if hourly.get("wind_speed_10m")]
            rafagas = [hourly["wind_gusts_10m"][i] for i in idxs if hourly.get("wind_gusts_10m")]
            lluvias = [hourly["precipitation"][i] for i in idxs if hourly.get("precipitation")]
            prob_ll = [hourly["precipitation_probability"][i] for i in idxs if hourly.get("precipitation_probability")]

            temp_avg = round(float(np.mean(temps)), 1) if temps else None
            viento_max = round(float(np.max(vientos)), 1) if vientos else 0.0
            rafaga_max = round(float(np.max(rafagas)), 1) if rafagas else 0.0
            lluvia_max = round(float(np.max(lluvias)), 1) if lluvias else 0.0
            prob_ll_max = int(np.max(prob_ll)) if prob_ll else 0

            if viento_max >= 24.0 or rafaga_max >= 38.0 or lluvia_max >= 2.5:
                estado = "MALO"
            elif viento_max >= 18.0 or (lluvia_max >= 0.8 and prob_ll_max >= 60):
                estado = "PRECAUCION"
            elif temp_avg is not None and temp_avg <= 0.0:
                estado = "FRIO"
            else:
                estado = "OK"

            partes = []
            if temp_avg is not None:
                partes.append(f"{temp_avg:.0f}°C")
            partes.append(f"Viento {viento_max:.0f} km/h")
            if rafaga_max >= 32:
                partes.append(f"Ráf. {rafaga_max:.0f}")
            if lluvia_max >= 0.3 or prob_ll_max >= 45:
                partes.append(f"Lluvia {prob_ll_max}% ({lluvia_max:.1f}mm)")

            clima_por_local[ht] = {
                "estado": estado, "texto": " · ".join(partes),
                "viento": viento_max, "rafagas": rafaga_max,
                "lluvia": lluvia_max, "temp": temp_avg,
            }
        except Exception:
            clima_por_local[ht] = {
                "estado": "SIN_DATOS", "texto": "Clima no disponible",
                "viento": 0.0, "rafagas": 0.0, "lluvia": 0.0, "temp": None,
            }
    return clima_por_local


# --- 3. MOTOR COMPLETO NFL (10 MERCADOS CON RANGOS REALES DE CASA) ---
@st.cache_data(ttl=21600, show_spinner="Entrenando IA para los 10 mercados NFL...")
def generar_predicciones_nfl(perfil_lineas):
    es_normal = (perfil_lineas == "Normal de Casa (Estándar)")
    temporada_actual = nfl.get_current_season()
    temporadas = [temporada_actual - 2, temporada_actual - 1, temporada_actual]

    stats = nfl.load_player_stats(temporadas).to_pandas()
    sched = nfl.load_schedules(temporadas).to_pandas()

    team_col = "team" if "team" in stats.columns else "recent_team"
    stats = stats.rename(columns={team_col: "team"})
    stats["team"] = stats["team"].apply(norm_team)
    sched["home_team"] = sched["home_team"].apply(norm_team)
    sched["away_team"] = sched["away_team"].apply(norm_team)

    if "season_type" in stats.columns:
        stats = stats[stats["season_type"] == "REG"].copy()
    if "game_type" in sched.columns:
        sched = sched[sched["game_type"] == "REG"].copy()

    sched_actual = sched[sched["season"] == temporada_actual]
    pendientes = sched_actual[sched_actual["result"].isna()]
    semana_obj = int(pendientes["week"].min()) if len(pendientes) > 0 else int(sched_actual["week"].max())

    # Columnas del calendario
    cols_base = ["season", "week", "home_team", "away_team", "spread_line", "total_line", "roof", "result", "home_score", "away_score"]
    for c_opt in ["gameday", "gametime", "location", "home_moneyline", "away_moneyline", "home_rest", "away_rest"]:
        if c_opt in sched.columns:
            cols_base.append(c_opt)

    s = sched[[c for c in cols_base if c in sched.columns]].copy()
    if "gameday" not in s.columns: s["gameday"] = ""
    if "gametime" not in s.columns: s["gametime"] = "13:00"
    if "location" not in s.columns: s["location"] = "Home"
    if "home_moneyline" not in s.columns: s["home_moneyline"] = np.nan
    if "away_moneyline" not in s.columns: s["away_moneyline"] = np.nan
    if "home_rest" not in s.columns: s["home_rest"] = 7
    if "away_rest" not in s.columns: s["away_rest"] = 7

    hoy_str = (datetime.utcnow() - timedelta(hours=6)).strftime("%Y-%m-%d")
    s["gameday_str"] = s["gameday"].fillna("").astype(str).str.slice(0, 10)
    s["ya_jugado"] = s["result"].notna() | ((s["gameday_str"] != "") & (s["gameday_str"] < hoy_str))
    s["es_domo"] = s["roof"].isin(["dome", "closed"]).astype(int)
    s["es_neutral"] = (s["location"].astype(str).str.lower() == "neutral").astype(int)
    s["spread_line"] = s["spread_line"].fillna(0.0)  # En nflverse: >0 significa local favorito
    s["total_line"] = s["total_line"].fillna(44.5)
    s["home_rest"] = s["home_rest"].fillna(7)
    s["away_rest"] = s["away_rest"].fillna(7)

    def etiqueta_juego(row):
        pref = "HOY · " if row["gameday_str"] == hoy_str else (f"{row['gameday_str']} · " if row["gameday_str"] else "")
        suf = " [Finalizado]" if row["ya_jugado"] else ""
        return f"{pref}{row['away_team']} @ {row['home_team']}{suf}"

    s["partido_filtro"] = s.apply(etiqueta_juego, axis=1)

    home_tg = pd.DataFrame({
        "season": s["season"], "week": s["week"], "team": s["home_team"],
        "opponent": s["away_team"], "home_team": s["home_team"], "is_home": 1,
        "team_spread": s["spread_line"], "total_line": s["total_line"],
        "es_domo": s["es_domo"], "es_neutral": s["es_neutral"],
        "gameday": s["gameday_str"], "gametime": s["gametime"],
        "ya_jugado": s["ya_jugado"], "partido_filtro": s["partido_filtro"],
    })
    away_tg = pd.DataFrame({
        "season": s["season"], "week": s["week"], "team": s["away_team"],
        "opponent": s["home_team"], "home_team": s["home_team"], "is_home": 0,
        "team_spread": -s["spread_line"], "total_line": s["total_line"],
        "es_domo": s["es_domo"], "es_neutral": s["es_neutral"],
        "gameday": s["gameday_str"], "gametime": s["gametime"],
        "ya_jugado": s["ya_jugado"], "partido_filtro": s["partido_filtro"],
    })
    team_games = pd.concat([home_tg, away_tg], ignore_index=True)
    team_games["abs_spread"] = team_games["team_spread"].abs()

    s_obj = s[(s["season"] == temporada_actual) & (s["week"] == semana_obj)].copy()
    partidos_clave = tuple(
        (
            str(r["home_team"]), str(r["gameday_str"]),
            "13:00" if pd.isna(r["gametime"]) else str(r["gametime"]),
            int(r["es_domo"]), int(r["es_neutral"]),
        )
        for _, r in s_obj.iterrows()
    )

    # ==========================================================
    # BLOQUE A: MODELOS DE PARTIDO (MONEYLINE, SPREAD Y GOLES DE CAMPO TOTALES)
    # ==========================================================
    resultados_partido = []

    # 1) Estadísticas móviles por equipo (puntos a favor, en contra, margen y FG)
    s_hist_pts = s.dropna(subset=["home_score", "away_score"]).copy()
    eq_h = pd.DataFrame({
        "season": s_hist_pts["season"], "week": s_hist_pts["week"],
        "team": s_hist_pts["home_team"], "opp": s_hist_pts["away_team"],
        "pf": s_hist_pts["home_score"], "pa": s_hist_pts["away_score"],
        "win": (s_hist_pts["home_score"] > s_hist_pts["away_score"]).astype(float),
    })
    eq_a = pd.DataFrame({
        "season": s_hist_pts["season"], "week": s_hist_pts["week"],
        "team": s_hist_pts["away_team"], "opp": s_hist_pts["home_team"],
        "pf": s_hist_pts["away_score"], "pa": s_hist_pts["home_score"],
        "win": (s_hist_pts["away_score"] > s_hist_pts["home_score"]).astype(float),
    })
    eq_logs = pd.concat([eq_h, eq_a], ignore_index=True).sort_values(["team", "season", "week"])
    eq_logs["diff"] = eq_logs["pf"] - eq_logs["pa"]

    # Agregar FG hechos y permitidos si la columna existe
    tiene_fg = "fg_made" in stats.columns
    if tiene_fg:
        fg_team = stats.groupby(["season", "week", "team"], as_index=False)["fg_made"].sum()
        eq_logs = eq_logs.merge(fg_team, on=["season", "week", "team"], how="left")
        eq_logs["fg_made"] = eq_logs["fg_made"].fillna(0.0)
        fg_opp = fg_team.rename(columns={"team": "opp", "fg_made": "fg_allowed"})
        eq_logs = eq_logs.merge(fg_opp, on=["season", "week", "opp"], how="left")
        eq_logs["fg_allowed"] = eq_logs["fg_allowed"].fillna(0.0)
    else:
        eq_logs["fg_made"] = 1.6
        eq_logs["fg_allowed"] = 1.6

    geq = eq_logs.groupby("team")
    eq_logs["pf_L5"] = geq["pf"].transform(lambda x: x.shift(1).rolling(5, min_periods=2).mean())
    eq_logs["pa_L5"] = geq["pa"].transform(lambda x: x.shift(1).rolling(5, min_periods=2).mean())
    eq_logs["diff_L5"] = geq["diff"].transform(lambda x: x.shift(1).rolling(5, min_periods=2).mean())
    eq_logs["win_L5"] = geq["win"].transform(lambda x: x.shift(1).rolling(5, min_periods=2).mean())
    eq_logs["fg_for_L5"] = geq["fg_made"].transform(lambda x: x.shift(1).rolling(5, min_periods=2).mean())
    eq_logs["fg_alw_L5"] = geq["fg_allowed"].transform(lambda x: x.shift(1).rolling(5, min_periods=2).mean())

    # Snapshot actual (últimos 5 juegos reales antes de semana_obj)
    eq_prev = eq_logs[(eq_logs["season"] < temporada_actual) | (eq_logs["week"] < semana_obj)]
    eq_snap = eq_prev.groupby("team").tail(5).groupby("team", as_index=False).agg(
        pf_L5=("pf", "mean"), pa_L5=("pa", "mean"), diff_L5=("diff", "mean"),
        win_L5=("win", "mean"), fg_for_L5=("fg_made", "mean"), fg_alw_L5=("fg_allowed", "mean"),
    )

    # Construir dataset de partidos para entrenar ML/Spread y Total FGs
    games_df = s.copy()
    if tiene_fg:
        fg_h = fg_team.rename(columns={"team": "home_team", "fg_made": "home_fg"})
        fg_a = fg_team.rename(columns={"team": "away_team", "fg_made": "away_fg"})
        games_df = games_df.merge(fg_h, on=["season", "week", "home_team"], how="left")
        games_df = games_df.merge(fg_a, on=["season", "week", "away_team"], how="left")
        games_df["total_fg"] = games_df["home_fg"].fillna(0) + games_df["away_fg"].fillna(0)
        games_df.loc[games_df["result"].isna(), "total_fg"] = np.nan

    cols_roll = ["season", "week", "team", "pf_L5", "pa_L5", "diff_L5", "win_L5", "fg_for_L5", "fg_alw_L5"]
    h_roll = eq_logs[cols_roll].rename(columns={
        "team": "home_team", "pf_L5": "h_pf", "pa_L5": "h_pa", "diff_L5": "h_diff",
        "win_L5": "h_win", "fg_for_L5": "h_fg_for", "fg_alw_L5": "h_fg_alw"
    })
    a_roll = eq_logs[cols_roll].rename(columns={
        "team": "away_team", "pf_L5": "a_pf", "pa_L5": "a_pa", "diff_L5": "a_diff",
        "win_L5": "a_win", "fg_for_L5": "a_fg_for", "fg_alw_L5": "a_fg_alw"
    })
    games_df = games_df.merge(h_roll, on=["season", "week", "home_team"], how="left")
    games_df = games_df.merge(a_roll, on=["season", "week", "away_team"], how="left")
    games_df["rest_diff"] = games_df["home_rest"] - games_df["away_rest"]
    games_df["abs_spread"] = games_df["spread_line"].abs()

    feats_game = [
        "spread_line", "total_line", "es_domo", "es_neutral", "rest_diff",
        "h_pf", "h_pa", "h_diff", "h_win", "a_pf", "a_pa", "a_diff", "a_win"
    ]
    train_g = games_df[
        ((games_df["season"] < temporada_actual) | (games_df["week"] < semana_obj)) &
        games_df["result"].notna()
    ].dropna(subset=feats_game + ["result"])

    # Entrenar modelo de margen (Home - Away)
    m_margin = lgb.LGBMRegressor(
        n_estimators=180, learning_rate=0.03, max_depth=3,
        min_child_samples=25, random_state=42, verbose=-1
    ).fit(train_g[feats_game], train_g["result"])

    # Desviación estándar real de márgenes NFL (~13.2 pts)
    resid_std = float(np.clip(np.std(train_g["result"] - m_margin.predict(train_g[feats_game])), 11.5, 14.5))

    # Entrenar modelo de Goles de Campo Totales del partido
    feats_fg = [
        "total_line", "abs_spread", "es_domo",
        "h_pf", "h_pa", "a_pf", "a_pa",
        "h_fg_for", "h_fg_alw", "a_fg_for", "a_fg_alw"
    ]
    m_fg = None
    if tiene_fg:
        train_fg = games_df[
            ((games_df["season"] < temporada_actual) | (games_df["week"] < semana_obj)) &
            games_df["total_fg"].notna()
        ].dropna(subset=feats_fg + ["total_fg"])
        if len(train_fg) > 50:
            m_fg = lgb.LGBMRegressor(
                objective="poisson", n_estimators=160, learning_rate=0.03,
                max_depth=3, min_child_samples=25, random_state=42, verbose=-1
            ).fit(train_fg[feats_fg], train_fg["total_fg"])

    # Predecir juegos de semana objetivo
    g_obj = s_obj.copy()
    g_obj = g_obj.merge(
        eq_snap.rename(columns={
            "team": "home_team", "pf_L5": "h_pf", "pa_L5": "h_pa", "diff_L5": "h_diff",
            "win_L5": "h_win", "fg_for_L5": "h_fg_for", "fg_alw_L5": "h_fg_alw"
        }), on="home_team", how="left"
    )
    g_obj = g_obj.merge(
        eq_snap.rename(columns={
            "team": "away_team", "pf_L5": "a_pf", "pa_L5": "a_pa", "diff_L5": "a_diff",
            "win_L5": "a_win", "fg_for_L5": "a_fg_for", "fg_alw_L5": "a_fg_alw"
        }), on="away_team", how="left"
    )
    g_obj["rest_diff"] = g_obj["home_rest"] - g_obj["away_rest"]
    g_obj["abs_spread"] = g_obj["spread_line"].abs()
    for c in feats_game + feats_fg:
        if c in g_obj.columns:
            g_obj[c] = g_obj[c].fillna(train_g[c].median() if c in train_g.columns else 0.0)

    if not g_obj.empty:
        # Mezcla 65% IA + 35% línea de Vegas para estabilidad realista
        pred_raw = m_margin.predict(g_obj[feats_game])
        g_obj["pred_margin"] = 0.65 * pred_raw + 0.35 * g_obj["spread_line"]
        if m_fg is not None:
            g_obj["pred_fg"] = np.clip(m_fg.predict(g_obj[feats_fg]), 1.8, 5.2)
        else:
            g_obj["pred_fg"] = 3.2

        for _, r in g_obj.iterrows():
            ht, at = r["home_team"], r["away_team"]
            gkey = "-".join(sorted([ht, at]))
            margen = float(r["pred_margin"])
            vegas_sp = float(r["spread_line"])  # >0 = local favorito

            # --- A1. MONEYLINE ---
            prob_home_win = float(1 - norm.cdf(0.0, loc=margen, scale=resid_std))
            prob_away_win = 1.0 - prob_home_win
            if prob_home_win >= prob_away_win:
                ganador, prob_ml, ml_us = ht, prob_home_win, r["home_moneyline"]
                racha_txt = f"Win L5: {int(round(r['h_win']*5))}/5"
            else:
                ganador, prob_ml, ml_us = at, prob_away_win, r["away_moneyline"]
                racha_txt = f"Win L5: {int(round(r['a_win']*5))}/5"

            ml_dec = americano_a_dec(ml_us)
            if ml_dec is None:
                ml_dec = estimar_momio_casa(prob_ml * 100)

            prob_ml_pct = round(prob_ml * 100, 1)
            # Evitar picks de moneda al aire (<56%) en ML
            if prob_ml_pct >= 56.0:
                resultados_partido.append({
                    "Tipo": "PARTIDO",
                    "Mercado": "Moneyline",
                    "Jugador": f"{ganador} (Ganador)",
                    "Equipo": ganador,
                    "Local_Estadio": ht,
                    "Partido": f"{at} @ {ht}",
                    "Partido_Filtro": r["partido_filtro"],
                    "Ya_Jugado": bool(r["ya_jugado"]),
                    "Total_Vegas": r["total_line"],
                    "Spread_Abs": abs(vegas_sp),
                    "Domo": "Sí" if r["es_domo"] == 1 else "No",
                    "Linea_Ratonera": f"{ganador} ML",
                    "Piso_IA_20": round(abs(margen), 1),
                    "Mediana_IA": round(abs(margen), 1),
                    "Prob_IA_%": prob_ml_pct,
                    "Hit_L6": racha_txt,
                    "CV": 0.22,
                    "Momio_Ref_Dec": round(ml_dec, 2),
                    "Score_Base": round(prob_ml_pct + 4.0, 1),
                    "Alerta_Base": "OK",
                    "_es_aereo": False,
                    "_es_fg": False,
                    "_dir_fg": "",
                    "_hit_rate": max(r["h_win"], r["a_win"]),
                    "_game_key": gkey,
                })

            # --- A2. SPREAD (Normal: línea Vegas | Ratonero: +3.5 pts alternativos reales) ---
            colchon = 0.0 if es_normal else 3.5
            # Probabilidad de cubrir para local (result > vegas_sp - colchon) y visita (result < vegas_sp + colchon)
            p_home_cov = float(1 - norm.cdf(vegas_sp - colchon, loc=margen, scale=resid_std))
            p_away_cov = float(norm.cdf(vegas_sp + colchon, loc=margen, scale=resid_std))

            if p_home_cov >= p_away_cov:
                eq_sp = ht
                linea_sp_num = -vegas_sp + colchon
                prob_sp = p_home_cov
            else:
                eq_sp = at
                linea_sp_num = vegas_sp + colchon
                prob_sp = p_away_cov

            # Redondear a .5 real de casa de apuestas
            linea_sp_num = round(linea_sp_num * 2) / 2.0
            prob_sp_pct = round(prob_sp * 100, 1)
            momio_sp = 1.91 if es_normal else estimar_momio_casa(prob_sp_pct, margen=1.06)
            etiqueta_sp = f"{eq_sp} {fmt_spread(linea_sp_num)}" + ("" if es_normal else " (Alt)")

            if prob_sp_pct >= (53.5 if es_normal else 63.0):
                resultados_partido.append({
                    "Tipo": "PARTIDO",
                    "Mercado": "Spread",
                    "Jugador": f"{eq_sp} (Hándicap)",
                    "Equipo": eq_sp,
                    "Local_Estadio": ht,
                    "Partido": f"{at} @ {ht}",
                    "Partido_Filtro": r["partido_filtro"],
                    "Ya_Jugado": bool(r["ya_jugado"]),
                    "Total_Vegas": r["total_line"],
                    "Spread_Abs": abs(vegas_sp),
                    "Domo": "Sí" if r["es_domo"] == 1 else "No",
                    "Linea_Ratonera": etiqueta_sp,
                    "Piso_IA_20": round(margen, 1),
                    "Mediana_IA": round(vegas_sp, 1),
                    "Prob_IA_%": prob_sp_pct,
                    "Hit_L6": f"Margen IA: {margen:+.1f}",
                    "CV": 0.25,
                    "Momio_Ref_Dec": round(momio_sp, 2),
                    "Score_Base": round(prob_sp_pct + 2.0, 1),
                    "Alerta_Base": "OK",
                    "_es_aereo": False,
                    "_es_fg": False,
                    "_dir_fg": "",
                    "_hit_rate": 0.70,
                    "_game_key": gkey,
                })

            # --- A3. GOLES DE CAMPO TOTALES DEL PARTIDO ---
            mu_fg = float(r["pred_fg"])
            if es_normal:
                # Línea principal típica de casas: 3.5 (o 2.5 si proyecta muy bajo)
                linea_fg = 3.5 if mu_fg >= 3.0 else 2.5
                p_over = float(1 - poisson.cdf(int(np.floor(linea_fg)), mu=mu_fg))
                p_under = 1.0 - p_over
                if p_over >= p_under:
                    dir_fg, prob_fg = "Over", p_over
                else:
                    dir_fg, prob_fg = "Under", p_under
            else:
                # Ratonero realista: Over 2.5 FG (3+ en el juego) o Under 4.5 FG (<=4 en el juego)
                p_o25 = float(1 - poisson.cdf(2, mu=mu_fg))
                p_u45 = float(poisson.cdf(4, mu=mu_fg))
                if p_o25 >= p_u45:
                    dir_fg, linea_fg, prob_fg = "Over", 2.5, p_o25
                else:
                    dir_fg, linea_fg, prob_fg = "Under", 4.5, p_u45

            prob_fg_pct = round(prob_fg * 100, 1)
            if prob_fg_pct >= (56.0 if es_normal else 65.0):
                resultados_partido.append({
                    "Tipo": "PARTIDO",
                    "Mercado": "Goles de Campo Totales",
                    "Jugador": f"Total FG ({at} @ {ht})",
                    "Equipo": ht,
                    "Local_Estadio": ht,
                    "Partido": f"{at} @ {ht}",
                    "Partido_Filtro": r["partido_filtro"],
                    "Ya_Jugado": bool(r["ya_jugado"]),
                    "Total_Vegas": r["total_line"],
                    "Spread_Abs": abs(vegas_sp),
                    "Domo": "Sí" if r["es_domo"] == 1 else "No",
                    "Linea_Ratonera": f"{dir_fg} {linea_fg} FG",
                    "Piso_IA_20": round(max(0, mu_fg - 1.0), 1),
                    "Mediana_IA": round(mu_fg, 2),
                    "Prob_IA_%": prob_fg_pct,
                    "Hit_L6": f"Prom. conj: {r['h_fg_for'] + r['a_fg_for']:.1f} FG",
                    "CV": 0.28,
                    "Momio_Ref_Dec": estimar_momio_casa(prob_fg_pct),
                    "Score_Base": round(prob_fg_pct + (2.0 if r["es_domo"] == 1 and dir_fg == "Over" else 0.0), 1),
                    "Alerta_Base": "OK",
                    "_es_aereo": False,
                    "_es_fg": True,
                    "_dir_fg": dir_fg,
                    "_hit_rate": prob_fg,
                    "_game_key": gkey,
                })

    # ==========================================================
    # BLOQUE B: 7 MERCADOS DE JUGADORES CON RANGOS REALES DE CASA
    # ==========================================================
    def correr_mercado_jugador(cfg):
        target_col = cfg["target"]
        vol_col = cfg["vol"]
        if target_col not in stats.columns or vol_col not in stats.columns:
            return pd.DataFrame()

        df = stats[stats["position"].isin(cfg["pos"])].copy()
        df[target_col] = df[target_col].fillna(0.0)
        df[vol_col] = df[vol_col].fillna(0.0)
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
        df["p30_6"]     = g[target_col].transform(lambda x: x.shift(1).rolling(6, min_periods=3).quantile(0.30))
        df["std_6"]     = g[target_col].transform(lambda x: x.shift(1).rolling(6, min_periods=3).std())
        df["vol_5"]     = g[vol_col].transform(lambda x: x.shift(1).rolling(5, min_periods=3).mean())
        df["vol_min_5"] = g[vol_col].transform(lambda x: x.shift(1).rolling(5, min_periods=3).min())
        df["cv_6"]      = df["std_6"] / (df["media_5"] + 1e-5)

        feats = [
            "media_5", "p30_6", "std_6", "cv_6", "vol_5", "vol_min_5",
            "def_allowed_L5", "is_home", "team_spread", "abs_spread", "total_line", "es_domo"
        ]

        train = df[(df["season"] < temporada_actual) | (df["week"] < semana_obj)].dropna(subset=feats + [target_col])
        params = dict(
            n_estimators=180, learning_rate=0.035, max_depth=4,
            min_child_samples=25, random_state=42, verbose=-1
        )

        # Cuantil objetivo según estilo elegido: Normal usa 0.40 (cerca de línea estándar), Ratonero Realista usa 0.28
        alpha_obj = 0.40 if es_normal else 0.28
        if cfg.get("usa_poisson", False):
            m_low = lgb.LGBMRegressor(objective="poisson", **params).fit(train[feats], np.maximum(train[target_col], 0))
            m_med = m_low
        else:
            m_low = lgb.LGBMRegressor(objective="quantile", alpha=alpha_obj, **params).fit(train[feats], train[target_col])
            m_med = lgb.LGBMRegressor(objective="quantile", alpha=0.50, **params).fit(train[feats], train[target_col])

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
            if vol_5 < cfg["min_vol"]:
                continue
            media_5 = ult5[target_col].mean()
            std_6 = ult6[target_col].std()
            filas_pred.append({
                "player_id": pid,
                "Jugador": grp["player_display_name"].iloc[-1],
                "team": grp["team"].iloc[-1],
                "media_5": media_5,
                "p30_6": ult6[target_col].quantile(0.30),
                "std_6": std_6,
                "cv_6": std_6 / (media_5 + 1e-5),
                "vol_5": vol_5,
                "vol_min_5": ult5[vol_col].min(),
                "ult6_vals": ult6[target_col].tolist(),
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

        pred_df["Pred_Low"] = m_low.predict(pred_df[feats])
        if cfg.get("usa_poisson", False):
            pred_df["Pred_Med"] = np.maximum(pred_df["Pred_Low"], 0.2)
        else:
            pred_df["Pred_Med"] = np.maximum(m_med.predict(pred_df[feats]), pred_df["Pred_Low"] + 0.5)

        z_alpha = abs(norm.ppf(alpha_obj))
        min_casa = cfg["min_normal"] if es_normal else cfg["min_ratonero"]
        paso = cfg["paso_normal"] if es_normal else cfg["paso_ratonero"]

        resultados = []
        for _, r in pred_df.iterrows():
            if cfg.get("usa_poisson", False):
                # Ejemplo: QB Pases de TD -> líneas reales 0.5 (1+ TD), 1.5 (2+ TDs), 2.5 (3+ TDs)
                mu = float(r["Pred_Med"])
                if es_normal:
                    linea_casa = 1.5 if mu >= 1.55 else 0.5
                else:
                    linea_casa = 1.5 if mu >= 2.05 else 0.5
                linea_casa = max(min_casa, linea_casa)
                prob = float(1 - poisson.cdf(int(np.floor(linea_casa)), mu=mu))
                etiqueta_linea = f"Over {linea_casa}"
                umbral_hit = linea_casa
            else:
                # Forzar rango real de casa de apuestas (nunca líneas imposibles)
                if es_normal:
                    # Línea .5 realista cercana al rango estándar
                    base = max(min_casa, np.floor(r["Pred_Low"] / paso) * paso + 0.5)
                    linea_casa = round(base, 1)
                    etiqueta_linea = f"Over {linea_casa}"
                    umbral_hit = linea_casa
                else:
                    # Línea alternativa realista (ej. 200+, 40+, 3.5+)
                    if cfg["es_conteo"]:
                        base = max(min_casa, np.floor(r["Pred_Low"]) - 0.5)
                        linea_casa = round(max(min_casa, base), 1)
                        etiqueta_linea = f"Over {linea_casa}"
                        umbral_hit = linea_casa
                    else:
                        base = max(min_casa, np.floor(r["Pred_Low"] / paso) * paso)
                        linea_casa = int(base)
                        etiqueta_linea = f"{linea_casa}+"
                        umbral_hit = linea_casa

                sigma_q = (r["Pred_Med"] - r["Pred_Low"]) / max(z_alpha, 0.25)
                sigma = max(sigma_q, float(r["std_6"]) * 0.75, cfg["min_sigma"])
                if cfg["es_conteo"]:
                    prob_n = float(1 - norm.cdf(linea_casa, loc=r["Pred_Med"], scale=sigma))
                    prob_p = float(1 - poisson.cdf(int(np.floor(linea_casa)), mu=max(0.5, r["Pred_Med"])))
                    prob = 0.65 * prob_n + 0.35 * prob_p
                else:
                    prob = float(1 - norm.cdf(linea_casa, loc=r["Pred_Med"], scale=sigma))

            # Cap realista para evitar 99.9% irreales
            prob = float(np.clip(prob, 0.05, 0.90))
            prob_pct = round(prob * 100, 1)

            hits = sum(v >= umbral_hit for v in r["ult6_vals"])
            total_g = len(r["ult6_vals"])
            hit_rate = hits / total_g

            min_prob_ok = 58.0 if es_normal else 67.0
            min_hit_ok = 0.50 if es_normal else 0.65
            if prob_pct < min_prob_ok or hit_rate < min_hit_ok:
                continue

            alerta_base = "OK"
            if r["abs_spread"] >= 10.5 and cfg["es_aereo"]:
                alerta_base = "Riesgo paliza"
            elif r["cv_6"] >= 0.42:
                alerta_base = "Volatilidad alta"

            bono_domo = 1.5 if (cfg["es_aereo"] and r["es_domo"] == 1) else 0.0
            score = prob_pct - (min(r["cv_6"], 0.6) * 16.0) + (hit_rate * 12.0) + bono_domo

            gkey = "-".join(sorted([str(r["team"]), str(r["opponent"])]))
            resultados.append({
                "Tipo": "JUGADOR",
                "Mercado": cfg["nombre"],
                "Jugador": r["Jugador"],
                "Equipo": r["team"],
                "Local_Estadio": r["home_team"],
                "Partido": f"{r['team']} vs {r['opponent']}",
                "Partido_Filtro": r["partido_filtro"],
                "Ya_Jugado": bool(r["ya_jugado"]),
                "Total_Vegas": r["total_line"],
                "Spread_Abs": r["abs_spread"],
                "Domo": "Sí" if r["es_domo"] == 1 else "No",
                "Linea_Ratonera": etiqueta_linea,
                "Piso_IA_20": round(float(r["Pred_Low"]), 1),
                "Mediana_IA": round(float(r["Pred_Med"]), 1),
                "Prob_IA_%": prob_pct,
                "Hit_L6": f"{hits}/{total_g}",
                "CV": round(float(r["cv_6"]), 2),
                "Momio_Ref_Dec": estimar_momio_casa(prob_pct),
                "Score_Base": round(score, 1),
                "Alerta_Base": alerta_base,
                "_es_aereo": cfg["es_aereo"],
                "_es_fg": False,
                "_dir_fg": "",
                "_hit_rate": hit_rate,
                "_game_key": gkey,
            })

        return pd.DataFrame(resultados)

    configs_jugadores = [
        dict(nombre="QB Yardas de Pase", pos=["QB"], target="passing_yards", vol="attempts",
             min_vol=24, min_normal=195.5, min_ratonero=175, paso_normal=10, paso_ratonero=25,
             min_sigma=28.0, es_conteo=False, es_aereo=True),
        dict(nombre="QB Pases Completos", pos=["QB"], target="completions", vol="attempts",
             min_vol=24, min_normal=17.5, min_ratonero=15.5, paso_normal=1, paso_ratonero=1,
             min_sigma=2.5, es_conteo=True, es_aereo=True),
        dict(nombre="QB Pases de TD", pos=["QB"], target="passing_tds", vol="attempts",
             min_vol=24, min_normal=0.5, min_ratonero=0.5, paso_normal=1, paso_ratonero=1,
             min_sigma=0.7, es_conteo=True, es_aereo=True, usa_poisson=True),
        dict(nombre="WR/TE Yardas de Recepción", pos=["WR", "TE"], target="receiving_yards", vol="targets",
             min_vol=5.5, min_normal=35.5, min_ratonero=25, paso_normal=5, paso_ratonero=10,
             min_sigma=14.0, es_conteo=False, es_aereo=True),
        dict(nombre="WR/TE Recepciones", pos=["WR", "TE"], target="receptions", vol="targets",
             min_vol=5.5, min_normal=3.5, min_ratonero=2.5, paso_normal=1, paso_ratonero=1,
             min_sigma=1.1, es_conteo=True, es_aereo=True),
        dict(nombre="RB Yardas de Carrera", pos=["RB"], target="rushing_yards", vol="carries",
             min_vol=11, min_normal=45.5, min_ratonero=35, paso_normal=5, paso_ratonero=10,
             min_sigma=16.0, es_conteo=False, es_aereo=False),
        dict(nombre="RB Acarreos", pos=["RB"], target="carries", vol="carries",
             min_vol=11, min_normal=11.5, min_ratonero=9.5, paso_normal=1, paso_ratonero=1,
             min_sigma=2.2, es_conteo=True, es_aereo=False),
    ]

    bloques = [pd.DataFrame(resultados_partido)]
    for cfg in configs_jugadores:
        res_m = correr_mercado_jugador(cfg)
        if not res_m.empty:
            bloques.append(res_m)

    tabla = pd.concat([b for b in bloques if not b.empty], ignore_index=True) if bloques else pd.DataFrame()
    return temporada_actual, semana_obj, tabla, partidos_clave


def aplicar_filtros_en_vivo(df, por_nombre, por_equipo_corta, clima_por_local, vetar_cuestionables, vetar_mal_clima):
    if df.empty:
        return df, pd.DataFrame()

    df = df.copy()
    estados_salud, climas_txt, alertas_finales, scores_finales, vetados, motivos_veto = [], [], [], [], [], []

    for _, r in df.iterrows():
        score = float(r["Score_Base"])
        alerta = r["Alerta_Base"]
        es_vetado = False
        motivo = []

        # 1) Lesiones (solo aplica a mercados de jugador)
        if r["Tipo"] == "JUGADOR":
            les = buscar_estado_lesion(r["Jugador"], r["Equipo"], por_nombre, por_equipo_corta)
            if les:
                detalle = f" ({les['lesion']})" if les["lesion"] else ""
                if les["categoria"] == "OUT":
                    salud_txt = f"FUERA: {les['status']}{detalle}"
                    es_vetado = True
                    motivo.append(f"Lesión ({les['status']}{detalle})")
                else:
                    salud_txt = f"Duda: {les['status']}{detalle}"
                    score -= 6.0
                    if vetar_cuestionables:
                        es_vetado = True
                        motivo.append(f"Cuestionable ({les['status']}{detalle})")
                    elif alerta == "OK":
                        alerta = f"Duda: {les['status']}"
            else:
                salud_txt = "Sano"
        else:
            salud_txt = "Mercado equipo"

        # 2) Clima
        c = clima_por_local.get(norm_team(r["Local_Estadio"]), {"estado": "SIN_DATOS", "texto": "Sin datos"})
        climas_txt.append(c["texto"])

        if r["_es_aereo"]:
            if c["estado"] == "MALO":
                score -= 10.0
                if vetar_mal_clima:
                    es_vetado = True
                    motivo.append(f"Clima adverso aéreo ({c['texto']})")
                else:
                    alerta = "Clima adverso"
            elif c["estado"] == "PRECAUCION":
                score -= 3.0
                if alerta == "OK":
                    alerta = "Viento/Lluvia moderada"
        elif r["_es_fg"]:
            if c["estado"] == "MALO":
                if r["_dir_fg"] == "Over":
                    score -= 10.0
                    if vetar_mal_clima:
                        es_vetado = True
                        motivo.append(f"Viento/Lluvia contra Over FG ({c['texto']})")
                    else:
                        alerta = "Mal clima p/ patadas"
                else:
                    score += 3.0  # El viento favorece Under de goles de campo
        elif r["Mercado"] in ("RB Yardas de Carrera", "RB Acarreos"):
            if c["estado"] == "MALO" and c.get("viento", 0) >= 24.0:
                score += 2.0

        estados_salud.append(salud_txt)
        alertas_finales.append(alerta)
        scores_finales.append(round(score, 1))
        vetados.append(es_vetado)
        motivos_veto.append(" | ".join(motivo))

    df["Salud"] = estados_salud
    df["Clima"] = climas_txt
    df["Alerta"] = alertas_finales
    df["Score_IA"] = scores_finales
    df["Motivo_Veto"] = motivos_veto

    df_vetados = df[vetados].sort_values("Prob_IA_%", ascending=False).copy()
    df_activos = df[[not v for v in vetados]].sort_values(["Score_IA", "Prob_IA_%"], ascending=[False, False]).copy()
    return df_activos, df_vetados


def armar_parlay_automatico(df, num_patas, evitar_mismo_partido, diversificar_mercados=True):
    if df.empty:
        return pd.DataFrame()

    pool = df[df["Alerta"] == "OK"].copy()
    if len(pool) < num_patas:
        pool = df.copy()
    pool = pool.sort_values(["Score_IA", "Prob_IA_%"], ascending=[False, False])

    elegidas = []
    jugadores_usados = set()
    partidos_usados = set()
    ml_spread_por_juego = set()
    mercados_usados = {}

    for pasadas in (1, 2):
        for _, row in pool.iterrows():
            if len(elegidas) == num_patas:
                break
            id_unico = (row["Jugador"], row["Mercado"])
            if id_unico in jugadores_usados:
                continue
            # No repetir mismo jugador en 2 mercados distintos del parlay
            if row["Tipo"] == "JUGADOR" and any(j == row["Jugador"] for j, _ in jugadores_usados):
                continue
            if evitar_mismo_partido and row["_game_key"] in partidos_usados:
                continue
            # No mezclar Moneyline y Spread del mismo partido (evita contradicción/redundancia)
            if row["Mercado"] in ("Moneyline", "Spread") and row["_game_key"] in ml_spread_por_juego:
                continue
            # Primera pasada: máximo 1 pick por mercado para variedad; segunda pasada relaja si faltan patas
            if pasadas == 1 and diversificar_mercados and mercados_usados.get(row["Mercado"], 0) >= 1:
                continue

            elegidas.append(row)
            jugadores_usados.add(id_unico)
            partidos_usados.add(row["_game_key"])
            if row["Mercado"] in ("Moneyline", "Spread"):
                ml_spread_por_juego.add(row["_game_key"])
            mercados_usados[row["Mercado"]] = mercados_usados.get(row["Mercado"], 0) + 1

    return pd.DataFrame(elegidas)


# --- INTERFAZ WEB ---
st.title("IA NFL · Parlays con Líneas Reales de Casa")

with st.sidebar:
    st.header("Estilo de Líneas")
    perfil_lineas = st.radio(
        "Rango de líneas",
        ["Normal de Casa (Estándar)", "Ratonero Realista (Altas alcanzables)"],
        index=0,
        help="Normal usa líneas .5 estándar de casa; Ratonero Realista baja un escalón dentro de rangos reales."
    )

temporada, semana, df_raw, partidos_clave = generar_predicciones_nfl(perfil_lineas)
por_nombre, por_equipo_corta, total_les, err_les = obtener_lesionados_nfl()
clima_por_local = obtener_clima_partidos(partidos_clave)

with st.sidebar:
    st.divider()
    st.header("Seleccionar Partido")
    ocultar_finalizados = st.checkbox("Ocultar juegos ya finalizados", value=True)
    df_base_menu = df_raw[~df_raw["Ya_Jugado"]] if (not df_raw.empty and ocultar_finalizados) else df_raw
    if df_base_menu.empty:
        df_base_menu = df_raw

    lista_partidos = sorted(df_base_menu["Partido_Filtro"].unique().tolist()) if not df_base_menu.empty else []
    lista_partidos.sort(key=lambda x: (0 if x.startswith("HOY") else 1, x))
    opciones_partido = ["Todos los partidos disponibles"] + lista_partidos
    idx_default = 1 if len(lista_partidos) == 1 else 0
    partido_sel = st.selectbox("Enfoque de análisis", opciones_partido, index=idx_default)
    es_un_solo_partido = (partido_sel != "Todos los partidos disponibles")

    st.divider()
    st.header("Mercados Activos (10)")
    mercados_sel = st.multiselect("Incluir en la IA:", TODOS_MERCADOS, default=TODOS_MERCADOS)

    st.divider()
    st.header("Configurar Parlay IA")
    num_patas = st.slider("Número de patas", 2, 6, 3)
    diversificar = st.checkbox("Variar mercados en el parlay", value=True)
    evitar_mismo_juego = False if es_un_solo_partido else st.checkbox(
        "Evitar repetir partido", value=True
    )

    st.divider()
    st.header("Blindaje en Vivo")
    vetar_cuestionables = st.checkbox("Excluir jugadores Questionable (Duda)", value=True)
    vetar_mal_clima = st.checkbox("Vetar pases y Over FG con mal clima", value=True)

    st.divider()
    st.header("Calculadora de Pago")
    formato_momio = st.radio("Formato de momios", ["Decimal (x)", "Americano (+/-)"], index=0)
    monto_apuesta = st.number_input("Monto a jugar ($ MXN)", min_value=10, value=100, step=50)

    st.divider()
    if st.button("Refrescar Lesionados y Clima"):
        obtener_lesionados_nfl.clear()
        obtener_clima_partidos.clear()
        st.rerun()
    if st.button("Recalcular IA completa"):
        st.cache_data.clear()
        st.rerun()

if df_raw.empty:
    st.warning("No se encontraron datos para esta jornada.")
    st.stop()

df_trabajo = df_raw[~df_raw["Ya_Jugado"]].copy() if ocultar_finalizados else df_raw.copy()
if df_trabajo.empty:
    df_trabajo = df_raw.copy()
if es_un_solo_partido:
    df_trabajo = df_trabajo[df_trabajo["Partido_Filtro"] == partido_sel].copy()
df_trabajo = df_trabajo[df_trabajo["Mercado"].isin(mercados_sel)].copy()

df_picks, df_vetados = aplicar_filtros_en_vivo(
    df_trabajo, por_nombre, por_equipo_corta, clima_por_local,
    vetar_cuestionables, vetar_mal_clima
)

st.caption(
    f"Temporada {temporada} · Semana {semana} · Estilo: **{perfil_lineas}** · "
    f"Enfoque: **{partido_sel}** · Lesionados en vivo: {total_les} · Descartados: {len(df_vetados)}"
)
if err_les:
    st.warning(err_les)

if es_un_solo_partido and not df_trabajo.empty:
    ref = df_trabajo.iloc[0]
    clima_j = clima_por_local.get(norm_team(ref["Local_Estadio"]), {"texto": "Sin datos"})
    st.info(
        f"**{partido_sel}** · Clima al kickoff: **{clima_j['texto']}** · "
        f"Total Vegas: **{ref['Total_Vegas']} pts** · Spread Vegas: **{ref['Spread_Abs']} pts**"
    )

if df_picks.empty:
    st.warning("No quedaron picks con los filtros actuales. Prueba activar más mercados o desmarcar un filtro de blindaje.")
    st.stop()

# --- SECCIÓN 1: PARLAY AUTOMÁTICO ---
titulo_parlay = f"Parlay IA · {partido_sel}" if es_un_solo_partido else f"Parlay Recomendado por la IA ({num_patas} patas)"
st.subheader(titulo_parlay)

parlay_ia = armar_parlay_automatico(df_picks, num_patas, evitar_mismo_juego, diversificar)

prob_conjunta = 1.0
cuota_parlay = 1.0

for idx, (_, r) in enumerate(parlay_ia.iterrows()):
    dec_default = float(r["Momio_Ref_Dec"])
    c1, c2, c3, c4 = st.columns([3.6, 1.2, 1.5, 1.7])

    with c1:
        alerta_badge = f" · ⚠️ {r['Alerta']}" if r["Alerta"] != "OK" else ""
        st.markdown(f"**{idx + 1}. {r['Jugador']} — `{r['Mercado']}`: {r['Linea_Ratonera']}**")
        st.caption(
            f"{r['Partido']} · Salud: **{r['Salud']}** · Clima: **{r['Clima']}**{alerta_badge}  \n"
            f"Proyección IA: {r['Mediana_IA']} · Referencia: {r['Hit_L6']}"
        )
    with c2:
        st.metric("Prob. IA", f"{r['Prob_IA_%']}%")
    with c3:
        if formato_momio == "Decimal (x)":
            cuota_dec = st.number_input(
                "Momio casa", min_value=1.01, max_value=25.0, value=dec_default,
                step=0.01, format="%.2f", key=f"dec_{perfil_lineas}_{idx}_{r['Jugador']}_{r['Mercado']}"
            )
        else:
            momio_us = st.number_input(
                "Momio casa", value=int(dec_a_americano(dec_default)), step=10,
                key=f"us_{perfil_lineas}_{idx}_{r['Jugador']}_{r['Mercado']}"
            )
            cuota_dec = americano_a_dec(momio_us) or dec_default
    with c4:
        prob_ia = r["Prob_IA_%"] / 100.0
        ev_ind = ((prob_ia * cuota_dec) - 1) * 100
        estado = "VALOR (+EV)" if ev_ind >= 0 else "CARA"
        st.metric("Ventaja", f"{ev_ind:+.1f}%", delta=estado, delta_color="normal" if ev_ind >= 0 else "inverse")

    prob_conjunta *= prob_ia
    cuota_parlay *= cuota_dec

ev_total = ((prob_conjunta * cuota_parlay) - 1) * 100
momio_parlay_us = dec_a_americano(cuota_parlay)
cobro_estimado = monto_apuesta * cuota_parlay

st.divider()
m1, m2, m3, m4 = st.columns(4)
m1.metric("Momio Parlay", f"{cuota_parlay:.2f}x", delta=f"US {momio_parlay_us:+d}", delta_color="off")
m2.metric("Prob. Real Acierto", f"{prob_conjunta * 100:.1f}%")
m3.metric("Cobro Estimado", f"${cobro_estimado:,.2f} MXN", delta=f"Ganancia: +${cobro_estimado - monto_apuesta:,.2f}", delta_color="off")
umbral_jugar = 0.28 if perfil_lineas.startswith("Normal") else 0.42
m4.metric("Veredicto IA", "JUGAR" if (prob_conjunta >= umbral_jugar and ev_total >= -3.0) else "REVISAR MOMIOS", delta=f"EV: {ev_total:+.1f}%")

# --- SECCIÓN 2: EXPLORADOR POR MERCADO ---
st.divider()
st.subheader(f"Explorar todos los picks por mercado ({len(df_picks)})")

tab_todos, tab_partido, tab_qb, tab_wr, tab_rb = st.tabs([
    "Top General", "Partido (ML / Spread / FG)", "QB (Pase / Comp / TD)", "WR/TE (Yds / Rec)", "RB (Carrera / Acarreos)"
])

cols_ver = [
    "Mercado", "Jugador", "Partido", "Linea_Ratonera", "Mediana_IA",
    "Prob_IA_%", "Hit_L6", "Momio_Ref_Dec", "Salud", "Clima", "Alerta"
]

with tab_todos:
    st.dataframe(df_picks[cols_ver], use_container_width=True, hide_index=True)
with tab_partido:
    st.dataframe(df_picks[df_picks["Mercado"].isin(["Moneyline", "Spread", "Goles de Campo Totales"])][cols_ver], use_container_width=True, hide_index=True)
with tab_qb:
    st.dataframe(df_picks[df_picks["Mercado"].isin(["QB Yardas de Pase", "QB Pases Completos", "QB Pases de TD"])][cols_ver], use_container_width=True, hide_index=True)
with tab_wr:
    st.dataframe(df_picks[df_picks["Mercado"].isin(["WR/TE Yardas de Recepción", "WR/TE Recepciones"])][cols_ver], use_container_width=True, hide_index=True)
with tab_rb:
    st.dataframe(df_picks[df_picks["Mercado"].isin(["RB Yardas de Carrera", "RB Acarreos"])][cols_ver], use_container_width=True, hide_index=True)

with st.expander(f"Descartados automáticamente por lesión o clima ({len(df_vetados)})"):
    if df_vetados.empty:
        st.info("Ningún pick fue descartado por lesión o clima en este filtro.")
    else:
        st.dataframe(
            df_vetados[["Mercado", "Jugador", "Partido", "Linea_Ratonera", "Prob_IA_%", "Salud", "Clima", "Motivo_Veto"]],
            use_container_width=True, hide_index=True
        )
