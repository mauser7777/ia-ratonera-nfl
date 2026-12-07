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

st.set_page_config(page_title="IA Ratonera NFL", layout="wide")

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
    if us == 0:
        return 1.01
    if us < 0:
        return (100 / abs(us)) + 1
    return (us / 100) + 1


def estimar_momio_casa(prob_pct, margen=1.06):
    prob_vig = min(0.95, (prob_pct / 100.0) * margen)
    return max(1.05, round(1.0 / prob_vig, 2))


# --- 1. LESIONADOS EN VIVO (ESPN) ---
@st.cache_data(ttl=1800, show_spinner="Consultando reporte de lesionados NFL en vivo...")
def obtener_lesionados_nfl():
    por_nombre = {}
    por_equipo_corta = {}
    total_cargados = 0
    error = None

    try:
        r = requests.get(
            "https://site.api.espn.com/apis/site/v2/sports/football/nfl/injuries",
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=15,
        )
        r.raise_for_status()
        data = r.json()

        for team_block in data.get("injuries", []):
            team_name = team_block.get("displayName", "")
            team_abbr = norm_team(TEAM_NAME_TO_ABBR.get(team_name, ""))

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
                    "jugador": nombre,
                    "equipo": ath_team,
                    "status": status_raw or fantasy_st or "Lesionado",
                    "categoria": categoria,
                    "lesion": lesion_tipo,
                }
                por_nombre[norm_name(nombre)] = info
                if ath_team:
                    por_equipo_corta[(ath_team, clave_nombre_corta(nombre))] = info
                total_cargados += 1

    except Exception as e:
        error = f"No se pudo conectar al reporte de lesionados de ESPN ({e})."

    return por_nombre, por_equipo_corta, total_cargados, error


def buscar_estado_lesion(jugador, equipo, por_nombre, por_equipo_corta):
    info = por_nombre.get(norm_name(jugador))
    if info:
        return info
    return por_equipo_corta.get((norm_team(equipo), clave_nombre_corta(jugador)))


# --- 2. CLIMA EN VIVO AL KICKOFF (OPEN-METEO) ---
@st.cache_data(ttl=3600, show_spinner="Consultando clima real en estadios NFL...")
def obtener_clima_partidos(partidos_clave):
    clima_por_local = {}
    hoy = (datetime.utcnow() - timedelta(hours=6)).date()

    for home_team, gameday, gametime, es_domo, es_neutral in partidos_clave:
        ht = norm_team(home_team)
        if es_domo == 1:
            clima_por_local[ht] = {
                "estado": "DOMO",
                "texto": "Domo (Controlado)",
                "viento": 0.0, "rafagas": 0.0, "lluvia": 0.0, "temp": 21.0,
            }
            continue

        if es_neutral == 1 or ht not in ESTADIOS_NFL or not gameday:
            clima_por_local[ht] = {
                "estado": "SIN_DATOS",
                "texto": "Sede neutral / Sin pronóstico",
                "viento": 0.0, "rafagas": 0.0, "lluvia": 0.0, "temp": None,
            }
            continue

        try:
            fecha_juego = datetime.strptime(str(gameday)[:10], "%Y-%m-%d").date()
            dias_diff = (fecha_juego - hoy).days
            if dias_diff < -1 or dias_diff > 15:
                clima_por_local[ht] = {
                    "estado": "SIN_DATOS",
                    "texto": f"Fuera de rango ({gameday})",
                    "viento": 0.0, "rafagas": 0.0, "lluvia": 0.0, "temp": None,
                }
                continue

            lat, lon = ESTADIOS_NFL[ht]
            r = requests.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "hourly": "temperature_2m,precipitation,precipitation_probability,wind_speed_10m,wind_gusts_10m",
                    "timezone": "America/New_York",
                    "start_date": str(fecha_juego),
                    "end_date": str(fecha_juego),
                },
                timeout=10,
            )
            r.raise_for_status()
            hourly = r.json().get("hourly", {})
            tiempos = hourly.get("time", [])

            hora_kick = 13
            if gametime and ":" in str(gametime):
                hora_kick = int(str(gametime).split(":")[0])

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

            partes_txt = []
            if temp_avg is not None:
                partes_txt.append(f"{temp_avg:.0f}°C")
            partes_txt.append(f"Viento {viento_max:.0f} km/h")
            if rafaga_max >= 32:
                partes_txt.append(f"Ráf. {rafaga_max:.0f}")
            if lluvia_max >= 0.3 or prob_ll_max >= 45:
                partes_txt.append(f"Lluvia {prob_ll_max}% ({lluvia_max:.1f}mm)")

            clima_por_local[ht] = {
                "estado": estado,
                "texto": " · ".join(partes_txt),
                "viento": viento_max, "rafagas": rafaga_max,
                "lluvia": lluvia_max, "temp": temp_avg,
            }
        except Exception:
            clima_por_local[ht] = {
                "estado": "SIN_DATOS",
                "texto": "Clima no disponible",
                "viento": 0.0, "rafagas": 0.0, "lluvia": 0.0, "temp": None,
            }

    return clima_por_local


# --- 3. MODELO IA DE PISO (LIGHTGBM QUANTILE) ---
@st.cache_data(ttl=21600, show_spinner="Descargando temporadas NFL y entrenando IA...")
def generar_predicciones_nfl():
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

    cols_sched = ["season", "week", "home_team", "away_team", "spread_line", "total_line", "roof", "result"]
    for c_opt in ["gameday", "gametime", "location"]:
        if c_opt in sched.columns:
            cols_sched.append(c_opt)

    s = sched[cols_sched].copy()
    if "gameday" not in s.columns:
        s["gameday"] = ""
    if "gametime" not in s.columns:
        s["gametime"] = "13:00"
    if "location" not in s.columns:
        s["location"] = "Home"

    hoy_str = (datetime.utcnow() - timedelta(hours=6)).strftime("%Y-%m-%d")
    s["gameday_str"] = s["gameday"].fillna("").astype(str).str.slice(0, 10)
    s["ya_jugado"] = s["result"].notna() | ((s["gameday_str"] != "") & (s["gameday_str"] < hoy_str))
    s["es_domo"] = s["roof"].isin(["dome", "closed"]).astype(int)
    s["es_neutral"] = (s["location"].astype(str).str.lower() == "neutral").astype(int)
    s["spread_line"] = s["spread_line"].fillna(0)
    s["total_line"] = s["total_line"].fillna(44.5)

    def etiqueta_juego(row):
        pref = "HOY · " if row["gameday_str"] == hoy_str else (f"{row['gameday_str']} · " if row["gameday_str"] else "")
        suf = " [Finalizado]" if row["ya_jugado"] else ""
        return f"{pref}{row['away_team']} @ {row['home_team']}{suf}"

    s["partido_filtro"] = s.apply(etiqueta_juego, axis=1)

    home = pd.DataFrame({
        "season": s["season"], "week": s["week"], "team": s["home_team"],
        "opponent": s["away_team"], "home_team": s["home_team"], "is_home": 1,
        "team_spread": s["spread_line"], "total_line": s["total_line"],
        "es_domo": s["es_domo"], "es_neutral": s["es_neutral"],
        "gameday": s["gameday_str"], "gametime": s["gametime"],
        "ya_jugado": s["ya_jugado"], "partido_filtro": s["partido_filtro"],
    })
    away = pd.DataFrame({
        "season": s["season"], "week": s["week"], "team": s["away_team"],
        "opponent": s["home_team"], "home_team": s["home_team"], "is_home": 0,
        "team_spread": -s["spread_line"], "total_line": s["total_line"],
        "es_domo": s["es_domo"], "es_neutral": s["es_neutral"],
        "gameday": s["gameday_str"], "gametime": s["gametime"],
        "ya_jugado": s["ya_jugado"], "partido_filtro": s["partido_filtro"],
    })
    team_games = pd.concat([home, away], ignore_index=True)
    team_games["abs_spread"] = team_games["team_spread"].abs()

    s_obj = s[(s["season"] == temporada_actual) & (s["week"] == semana_obj)]
    partidos_clave = tuple(
        (
            str(r["home_team"]),
            str(r["gameday_str"]),
            "13:00" if pd.isna(r["gametime"]) else str(r["gametime"]),
            int(r["es_domo"]),
            int(r["es_neutral"]),
        )
        for _, r in s_obj.iterrows()
    )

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

            alerta_base = "OK"
            if r["abs_spread"] >= 10:
                alerta_base = "Riesgo paliza"
            elif r["cv_6"] >= 0.35:
                alerta_base = "Volatilidad alta"

            bono_domo = 1.5 if (es_aereo and r["es_domo"] == 1) else 0.0
            score = (prob * 100.0) - (r["cv_6"] * 22.0) + (hit_rate * 12.0) + bono_domo

            game_key = "-".join(sorted([str(r["team"]), str(r["opponent"])]))
            resultados.append({
                "Mercado": nombre_mercado,
                "Jugador": r["Jugador"],
                "Equipo": r["team"],
                "Local_Estadio": r["home_team"],
                "Partido": f"{r['team']} vs {r['opponent']}",
                "Partido_Filtro": r["partido_filtro"],
                "Gameday": r["gameday"],
                "Ya_Jugado": bool(r["ya_jugado"]),
                "Total_Vegas": r["total_line"],
                "Spread_Abs": r["abs_spread"],
                "Domo": "Sí" if r["es_domo"] == 1 else "No",
                "Linea_Num": linea,
                "Linea_Ratonera": f"{linea}+",
                "Piso_IA_20": round(r["Pred_P20"], 1),
                "Mediana_IA": round(r["Pred_P50"], 1),
                "Prob_IA_%": round(prob * 100, 1),
                "Hit_L6": f"{hits}/{total_g}",
                "CV": round(r["cv_6"], 2),
                "Score_Base": round(score, 1),
                "Alerta_Base": alerta_base,
                "_es_aereo": es_aereo,
                "_hit_rate": hit_rate,
                "_game_key": game_key,
            })

        out = pd.DataFrame(resultados)
        out = out[(out["Prob_IA_%"] >= 68.0) & (out["_hit_rate"] >= 0.50)]
        return out

    top_qb   = correr_mercado("QB Yardas Aéreas", ["QB"], "passing_yards", "attempts", min_vol=22, paso_linea=25, es_aereo=True)
    top_rec  = correr_mercado("WR/TE Recepciones", ["WR", "TE"], "receptions", "targets", min_vol=4.5, paso_linea=1, es_conteo=True, es_aereo=True)
    top_ryds = correr_mercado("WR/TE Yardas Rec", ["WR", "TE"], "receiving_yards", "targets", min_vol=5.0, paso_linea=10, es_aereo=True)
    top_rb   = correr_mercado("RB Yardas Tierra", ["RB"], "rushing_yards", "carries", min_vol=10, paso_linea=10, es_aereo=False)

    tabla = pd.concat([top_qb, top_rec, top_ryds, top_rb], ignore_index=True)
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
                score -= 3.5
                if alerta == "OK":
                    alerta = "Viento/Lluvia moderada"
            elif c["estado"] == "FRIO":
                score -= 1.5
        else:
            if c["estado"] == "MALO" and c.get("viento", 0) >= 24.0 and c.get("lluvia", 0) < 4.0:
                score += 1.5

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


def armar_parlay_automatico(df, num_patas, modo, evitar_mismo_partido):
    if df.empty:
        return pd.DataFrame()

    if modo == "Ultra Ratonero (máxima seguridad)":
        pool = df[(df["Alerta"] == "OK") & (df["Prob_IA_%"] >= 80.0) & (df["_hit_rate"] >= 0.75)].copy()
    else:
        pool = df[(df["Alerta"] == "OK") & (df["Prob_IA_%"] >= 75.0)].copy()

    # Si es un solo partido y no alcanzan los ultra estrictos, rellena con los siguientes más sólidos
    if len(pool) < num_patas:
        pool = df.sort_values(["Score_IA", "Prob_IA_%"], ascending=[False, False]).copy()
    else:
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


# --- INTERFAZ WEB ---
st.title("IA Ratonera NFL · Blindada (Lesionados + Clima)")

temporada, semana, df_raw, partidos_clave = generar_predicciones_nfl()
por_nombre, por_equipo_corta, total_les, err_les = obtener_lesionados_nfl()
clima_por_local = obtener_clima_partidos(partidos_clave)

with st.sidebar:
    st.header("Seleccionar Partido")
    ocultar_finalizados = st.checkbox("Ocultar juegos ya finalizados", value=True)

    df_base_menu = df_raw[~df_raw["Ya_Jugado"]] if ocultar_finalizados else df_raw
    if df_base_menu.empty:
        df_base_menu = df_raw

    lista_partidos = sorted(df_base_menu["Partido_Filtro"].unique().tolist())
    # Poner primero los partidos de HOY
    lista_partidos.sort(key=lambda x: (0 if x.startswith("HOY") else 1, x))
    opciones_partido = ["Todos los partidos disponibles"] + lista_partidos

    # Si solo queda 1 partido pendiente (ej. Monday Night Football), preseleccionarlo
    idx_default = 1 if len(lista_partidos) == 1 else 0
    partido_sel = st.selectbox("Enfoque de análisis", opciones_partido, index=idx_default)
    es_un_solo_partido = (partido_sel != "Todos los partidos disponibles")

    st.divider()
    st.header("Configurar Parlay IA")
    num_patas = st.slider("Número de patas", 2, 6, 3)
    modo_riesgo = st.radio(
        "Nivel de seguridad",
        ["Ultra Ratonero (máxima seguridad)", "Ratonero Balanceado"],
        index=0,
    )
    evitar_mismo_juego = False if es_un_solo_partido else st.checkbox(
        "Evitar repetir partido (ideal en Draftea)", value=True
    )

    st.divider()
    st.header("Filtros de Blindaje")
    vetar_cuestionables = st.checkbox("Excluir jugadores Questionable (Duda)", value=True)
    vetar_mal_clima = st.checkbox("Vetar pases/recepciones con viento o lluvia fuerte", value=True)

    st.divider()
    st.header("Calculadora Draftea")
    formato_momio = st.radio("Formato de momios", ["Decimal (x)", "Americano (+/-)"], index=0)
    monto_apuesta = st.number_input("Monto a jugar ($ MXN)", min_value=10, value=100, step=50)

    st.divider()
    if st.button("Refrescar Lesionados y Clima (rápido)"):
        obtener_lesionados_nfl.clear()
        obtener_clima_partidos.clear()
        st.rerun()
    if st.button("Recalcular IA completa"):
        st.cache_data.clear()
        st.rerun()

# Filtrar por juegos pendientes y partido elegido antes de aplicar blindaje
df_trabajo = df_raw[~df_raw["Ya_Jugado"]].copy() if ocultar_finalizados else df_raw.copy()
if df_trabajo.empty:
    df_trabajo = df_raw.copy()

if es_un_solo_partido:
    df_trabajo = df_trabajo[df_trabajo["Partido_Filtro"] == partido_sel].copy()

df_picks, df_vetados = aplicar_filtros_en_vivo(
    df_trabajo, por_nombre, por_equipo_corta, clima_por_local,
    vetar_cuestionables, vetar_mal_clima
)

st.caption(
    f"Temporada {temporada} · Semana {semana} · Enfoque: **{partido_sel}** · "
    f"Lesionados monitoreados: {total_les} · Descartados aquí: {len(df_vetados)}"
)
if err_les:
    st.warning(err_les)

if es_un_solo_partido and not df_trabajo.empty:
    ref = df_trabajo.iloc[0]
    clima_j = clima_por_local.get(norm_team(ref["Local_Estadio"]), {"texto": "Sin datos"})
    st.info(
        f"**Contexto del partido ({partido_sel})** · "
        f"Clima al kickoff: **{clima_j['texto']}** · "
        f"Total Vegas: **{ref['Total_Vegas']} pts** · "
        f"Diferencia esperada (Spread): **{ref['Spread_Abs']} pts**  \n"
        f"*Nota Draftea:* Al armar Same-Game Parlay (jugadas del mismo partido), Draftea puede ajustar ligeramente el multiplicador final por correlación."
    )

if df_picks.empty:
    st.warning("No quedaron candidatos tras los filtros de salud/clima. Prueba desactivar 'Excluir Questionable' o 'Vetar mal clima' en la barra lateral.")
    st.stop()

# --- PARLAY AUTOMÁTICO ---
titulo_parlay = f"Same-Game Parlay IA · {partido_sel}" if es_un_solo_partido else f"Parlay Recomendado por la IA ({num_patas} patas)"
st.subheader(titulo_parlay)

parlay_ia = armar_parlay_automatico(df_picks, num_patas, modo_riesgo, evitar_mismo_juego)

prob_conjunta = 1.0
cuota_parlay = 1.0

for idx, (_, r) in enumerate(parlay_ia.iterrows()):
    dec_default = estimar_momio_casa(r["Prob_IA_%"])

    c1, c2, c3, c4 = st.columns([3.5, 1.3, 1.5, 1.7])
    with c1:
        alerta_badge = f" · ⚠️ {r['Alerta']}" if r["Alerta"] != "OK" else ""
        st.markdown(f"**{idx + 1}. {r['Jugador']} ({r['Equipo']}) — {r['Mercado']} {r['Linea_Ratonera']}**")
        st.caption(
            f"{r['Partido']} · Salud: **{r['Salud']}** · Clima: **{r['Clima']}**{alerta_badge}  \n"
            f"Piso IA: {r['Piso_IA_20']} · Mediana: {r['Mediana_IA']} · Hit L6: {r['Hit_L6']} · CV: {r['CV']}"
        )
    with c2:
        st.metric("Prob. IA", f"{r['Prob_IA_%']}%")
    with c3:
        if formato_momio == "Decimal (x)":
            cuota_dec = st.number_input(
                "Momio Draftea",
                min_value=1.01, max_value=20.0, value=float(dec_default),
                step=0.01, format="%.2f", key=f"dec_{idx}_{r['Jugador']}_{r['Mercado']}"
            )
        else:
            momio_us = st.number_input(
                "Momio Draftea",
                value=int(dec_a_americano(dec_default)), step=10,
                key=f"us_{idx}_{r['Jugador']}_{r['Mercado']}"
            )
            cuota_dec = americano_a_dec(momio_us)
    with c4:
        prob_ia = r["Prob_IA_%"] / 100.0
        ev_ind = ((prob_ia * cuota_dec) - 1) * 100
        estado = "BUEN VALOR" if ev_ind >= 0 else "ALGO CARA"
        st.metric("Valor (+EV)", f"{ev_ind:+.1f}%", delta=estado, delta_color="normal" if ev_ind >= 0 else "inverse")

    prob_conjunta *= prob_ia
    cuota_parlay *= cuota_dec

ev_total = ((prob_conjunta * cuota_parlay) - 1) * 100
momio_parlay_us = dec_a_americano(cuota_parlay)
cobro_estimado = monto_apuesta * cuota_parlay

st.divider()
m1, m2, m3, m4 = st.columns(4)
m1.metric("Multiplicador Parlay", f"{cuota_parlay:.2f}x", delta=f"US {momio_parlay_us:+d}", delta_color="off")
m2.metric("Prob. Real de Acierto", f"{prob_conjunta * 100:.1f}%")
m3.metric("Cobro Estimado", f"${cobro_estimado:,.2f} MXN", delta=f"Ganancia: +${cobro_estimado - monto_apuesta:,.2f}", delta_color="off")
m4.metric("Veredicto IA", "JUGAR" if (prob_conjunta >= 0.50 and ev_total >= -3.0) else "REVISAR MOMIOS", delta=f"EV: {ev_total:+.1f}%")

# --- TABLAS DE DETALLE ---
st.divider()
with st.expander(f"Ver todos los jugadores proyectados ({len(df_picks)})", expanded=es_un_solo_partido):
    cols_ver = [
        "Mercado", "Jugador", "Equipo", "Salud", "Clima", "Linea_Ratonera",
        "Piso_IA_20", "Mediana_IA", "Prob_IA_%", "Hit_L6", "CV", "Score_IA", "Alerta"
    ]
    st.dataframe(df_picks[cols_ver], use_container_width=True, hide_index=True)

with st.expander(f"Descartados automáticamente por lesión o clima ({len(df_vetados)})"):
    if df_vetados.empty:
        st.info("Ningún jugador fue descartado por lesión o mal clima en este filtro.")
    else:
        cols_veto = ["Mercado", "Jugador", "Equipo", "Linea_Ratonera", "Prob_IA_%", "Salud", "Clima", "Motivo_Veto"]
        st.dataframe(df_vetados[cols_veto], use_container_width=True, hide_index=True)
