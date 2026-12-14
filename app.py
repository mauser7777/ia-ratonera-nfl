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

st.set_page_config(page_title="IA NFL · Parlay, Tarjeta y Libreta L10", layout="wide")

# --- ESTILOS DARK + BARRAS VERDES + LIBRETA RAYADA ---
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Caveat:wght@600;700&family=Inter:wght@400;600;700;800&display=swap');

.stApp { background-color: #121417; color: #e8eaed; font-family: 'Inter', sans-serif; }

.parlay-banner {
    background: linear-gradient(135deg, #16241d 0%, #1a1f28 100%);
    border: 1px solid #2e6644;
    border-radius: 16px;
    padding: 16px 20px;
    margin-bottom: 14px;
}
.parlay-tag { font-size: 11px; font-weight: 700; color: #86efac; letter-spacing: 1px; text-transform: uppercase; }
.parlay-title { font-size: 21px; font-weight: 800; color: #ffffff; margin: 3px 0 4px 0; }

.match-card {
    background: #1a1d22;
    border: 1px solid #2b3038;
    border-radius: 16px;
    padding: 18px 20px;
    margin-bottom: 14px;
}
.match-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1px solid #2a2f37;
    padding-bottom: 12px;
    margin-bottom: 6px;
}
.team-code { font-size: 26px; font-weight: 800; color: #ffffff; letter-spacing: 0.5px; line-height: 1.1; }
.team-sub { font-size: 11px; color: #9aa0a6; text-transform: uppercase; letter-spacing: 1px; }
.proj-pill { font-size: 13px; color: #9ee6b8; font-weight: 600; }

.bar-wrap { padding: 4px 0 6px 0; }
.bar-title { font-size: 14px; font-weight: 600; color: #f1f3f4; }
.bar-fair { font-size: 11px; color: #9aa0a6; margin-left: 6px; }
.bar-sub { font-size: 11px; color: #9aa0a6; margin-top: 2px; }
.bar-track {
    width: 100%;
    height: 9px;
    background: #272c33;
    border-radius: 999px;
    overflow: hidden;
    margin-top: 5px;
}
.bar-fill { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #1b6b3a 0%, #34d399 100%); }
.bar-fill-high { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #15803d 0%, #4ade80 100%); }
.pct-txt { font-size: 15px; font-weight: 700; color: #ffffff; text-align: right; padding-top: 6px; }
.ev-pos { font-size: 11px; font-weight: 700; color: #4ade80; text-align: right; }
.ev-neg { font-size: 11px; font-weight: 600; color: #f87171; text-align: right; }

.suggest-box {
    background: linear-gradient(135deg, #172b20 0%, #1d3226 100%);
    border: 1px solid #2e6644;
    border-radius: 14px;
    padding: 16px 18px;
    margin-top: 12px;
}
.suggest-top { display: flex; justify-content: space-between; align-items: center; }
.suggest-tag { font-size: 11px; font-weight: 700; color: #86efac; letter-spacing: 1px; text-transform: uppercase; }
.suggest-pick { font-size: 20px; font-weight: 800; color: #ffffff; margin: 4px 0 8px 0; }
.suggest-pct { font-size: 20px; font-weight: 800; color: #86efac; }
.suggest-desc { font-size: 13px; color: #d1e7d8; line-height: 1.45; margin-bottom: 12px; }
.suggest-foot {
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-top: 1px solid #2b543b;
    padding-top: 10px;
}
.bank-badge { font-size: 16px; font-weight: 800; color: #facc15; }

.chips-row { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 12px; }
.chip-green {
    background: rgba(34, 197, 94, 0.14); border: 1px solid #22c55e;
    color: #86efac; font-size: 11px; font-weight: 600; padding: 3px 10px; border-radius: 999px;
}
.chip-blue {
    background: rgba(56, 189, 248, 0.12); border: 1px solid #38bdf8;
    color: #bae6fd; font-size: 11px; font-weight: 600; padding: 3px 10px; border-radius: 999px;
}
.chip-inj {
    background: rgba(234, 179, 8, 0.10); border: 1px solid #b48a1e;
    color: #fde047; font-size: 11px; padding: 3px 10px; border-radius: 999px;
}

.libreta-card {
    background-color: #211e1a;
    background-image: repeating-linear-gradient(to bottom, transparent, transparent 29px, rgba(255,255,255,0.055) 30px);
    border: 1px solid #3a342d;
    border-radius: 16px;
    padding: 20px 22px 20px 44px;
    position: relative;
    color: #f3ede4;
}
.libreta-card::before {
    content: "";
    position: absolute;
    left: 28px;
    top: 0;
    bottom: 0;
    width: 1.5px;
    background: rgba(239, 108, 108, 0.45);
}
.lib-title { font-family: 'Caveat', cursive; font-size: 32px; font-weight: 700; color: #7ee2a8; line-height: 1.1; margin-bottom: 2px; }
.lib-sub { font-size: 12px; color: #c7bfb3; margin-bottom: 12px; }
.lib-repeat { border: 1.5px dashed #b48a1e; background: rgba(234,179,8,0.07); border-radius: 10px; padding: 10px 14px; margin-bottom: 14px; }
.lib-repeat-hdr { font-family: 'Caveat', cursive; font-size: 20px; color: #fbbf24; font-weight: 700; margin-bottom: 4px; }
.lib-team-hdr { display: flex; align-items: center; gap: 12px; margin: 10px 0 12px 0; }
.lib-avatar {
    background: #c4b5fd; color: #1e1b2e; font-weight: 800; font-size: 15px;
    width: 46px; height: 46px; border-radius: 10px; display: flex; align-items: center; justify-content: center;
}
.lib-team-name { font-family: 'Caveat', cursive; font-size: 28px; font-weight: 700; color: #ffffff; line-height: 1.05; }
.lib-bullet { font-size: 13.5px; margin: 5px 0; color: #ece6dc; line-height: 1.45; }
.hl-green { background: rgba(34, 197, 94, 0.28); color: #bbf7d0; padding: 1px 6px; border-radius: 4px; font-weight: 600; }
.hl-yellow { background: rgba(234, 179, 8, 0.28); color: #fef08a; padding: 1px 6px; border-radius: 4px; font-weight: 600; }
.hl-pink { background: rgba(244, 114, 182, 0.28); color: #fbcfe8; padding: 1px 6px; border-radius: 4px; font-weight: 600; }
.lib-legend { font-size: 11px; color: #c7bfb3; margin: 12px 0 8px 0; }
.lib-table { width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 6px; }
.lib-table th { font-family: 'Caveat', cursive; font-size: 18px; color: #7ee2a8; text-align: left; border-bottom: 1.5px solid #4a4239; padding: 5px 6px; }
.lib-table td { padding: 6px 6px; border-bottom: 1px solid rgba(255,255,255,0.07); color: #f3ede4; }
.badge-g { background: #16a34a; color: #fff; font-weight: 700; padding: 1px 7px; border-radius: 5px; font-size: 11px; }
.badge-p { background: #dc2626; color: #fff; font-weight: 700; padding: 1px 7px; border-radius: 5px; font-size: 11px; }
.badge-y { background: rgba(234, 179, 8, 0.30); color: #fef08a; font-weight: 700; padding: 1px 7px; border-radius: 5px; font-size: 12px; }
.lib-foot-row td { font-weight: 700; border-top: 1.5px solid #594f44; color: #ffffff; padding-top: 8px; }
.lib-note { font-size: 11px; color: #a89f93; margin-top: 12px; border-top: 1px solid rgba(255,255,255,0.08); padding-top: 8px; }
</style>
""", unsafe_allow_html=True)

BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
}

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

NFL_TEAMS_FULL = {
    "ARI": "Arizona Cardinals", "ATL": "Atlanta Falcons", "BAL": "Baltimore Ravens",
    "BUF": "Buffalo Bills", "CAR": "Carolina Panthers", "CHI": "Chicago Bears",
    "CIN": "Cincinnati Bengals", "CLE": "Cleveland Browns", "DAL": "Dallas Cowboys",
    "DEN": "Denver Broncos", "DET": "Detroit Lions", "GB": "Green Bay Packers",
    "HOU": "Houston Texans", "IND": "Indianapolis Colts", "JAX": "Jacksonville Jaguars",
    "KC": "Kansas City Chiefs", "LA": "Los Angeles Rams", "LAC": "Los Angeles Chargers",
    "LV": "Las Vegas Raiders", "MIA": "Miami Dolphins", "MIN": "Minnesota Vikings",
    "NE": "New England Patriots", "NO": "New Orleans Saints", "NYG": "New York Giants",
    "NYJ": "New York Jets", "PHI": "Philadelphia Eagles", "PIT": "Pittsburgh Steelers",
    "SEA": "Seattle Seahawks", "SF": "San Francisco 49ers", "TB": "Tampa Bay Buccaneers",
    "TEN": "Tennessee Titans", "WAS": "Washington Commanders",
}
TEAM_NAME_TO_NFL = {v: k for k, v in NFL_TEAMS_FULL.items()}
ESTATUS_FUERA = {"out", "doubtful", "injured reserve", "ir", "pup", "suspended", "inactive", "nfi", "reserve"}


def norm_team(abbr):
    a = str(abbr or "").upper().strip()
    mapa = {"LAR": "LA", "WSH": "WAS", "JAC": "JAX", "OAK": "LV", "STL": "LA", "SD": "LAC"}
    return mapa.get(a, a)


def norm_name(nombre):
    s = unicodedata.normalize("NFKD", str(nombre or "")).encode("ascii", "ignore").decode("ascii")
    s = s.lower().replace(".", "").replace("'", "").replace("-", " ")
    s = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", s)
    return " ".join(s.split())


def clave_corta(nombre):
    partes = norm_name(nombre).split()
    return f"{partes[0][0]}_{partes[-1]}" if len(partes) >= 2 else norm_name(nombre)


def clamp_cuota(val):
    try:
        v = float(val)
        if np.isnan(v) or np.isinf(v):
            return 1.90
        return round(float(np.clip(v, 1.01, 25.0)), 2)
    except Exception:
        return 1.90


def americano_a_dec(us):
    if us is None or pd.isna(us) or us == 0:
        return None
    try:
        us = float(us)
        dec = (100.0 / abs(us)) + 1.0 if us < 0 else (us / 100.0) + 1.0
        return clamp_cuota(dec)
    except Exception:
        return None


def cuota_justa(prob_pct):
    return round(100.0 / max(2.0, float(prob_pct)), 2)


def momio_realista_casa(prob_pct, tipo="main"):
    """Curva Power-Vig calibrada a márgenes reales de Draftea / Caliente / FanDuel."""
    p = float(np.clip(prob_pct / 100.0, 0.05, 0.94))
    gamma = {"main": 0.93, "prop": 0.89, "alt": 0.84}.get(tipo, 0.91)
    p_casa = min(0.955, p ** gamma)
    return clamp_cuota(1.0 / p_casa)


def kelly_pct_bank(prob_pct, cuota_dec):
    p = float(prob_pct) / 100.0
    b = float(cuota_dec) - 1.0
    if b <= 0.02:
        return 0.0
    f = (p * b - (1.0 - p)) / b
    return round(float(np.clip(f * 0.25 * 100.0, 1.0, 5.0)), 1) if f > 0 else 0.0


def fmt_signed(val):
    return "PK" if val == 0 else f"{val:+.1f}"


# --- 1. DATOS BASE, MOMIOS ESPN EN VIVO, LESIONADOS Y CLIMA ---
@st.cache_data(ttl=14400, show_spinner="Descargando temporadas NFL (nflverse)...")
def cargar_datos_nfl():
    temp_act = nfl.get_current_season()
    temps = [temp_act - 2, temp_act - 1, temp_act]
    stats = nfl.load_player_stats(temps).to_pandas()
    sched = nfl.load_schedules(temps).to_pandas()

    tcol = "team" if "team" in stats.columns else "recent_team"
    stats = stats.rename(columns={tcol: "team"})
    stats["team"] = stats["team"].apply(norm_team)
    sched["home_team"] = sched["home_team"].apply(norm_team)
    sched["away_team"] = sched["away_team"].apply(norm_team)
    if "season_type" in stats.columns:
        stats = stats[stats["season_type"] == "REG"].copy()
    if "game_type" in sched.columns:
        sched = sched[sched["game_type"] == "REG"].copy()
    return temp_act, stats, sched


@st.cache_data(ttl=1200, show_spinner=False)
def obtener_momios_espn_nfl():
    momios = {}
    try:
        r = requests.get(
            "https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard",
            headers=BROWSER_HEADERS, timeout=12,
        )
        r.raise_for_status()
        for ev in r.json().get("events", []):
            comp = (ev.get("competitions") or [{}])[0]
            if not isinstance(comp, dict):
                continue
            ht, at = "", ""
            for c in comp.get("competitors") or []:
                ab = norm_team((c.get("team") or {}).get("abbreviation", ""))
                if c.get("homeAway") == "home":
                    ht = ab
                elif c.get("homeAway") == "away":
                    at = ab
            odds_list = [x for x in (comp.get("odds") or []) if isinstance(x, dict)]
            if not ht or not at or not odds_list:
                continue
            od = odds_list[0]
            h_od = od.get("homeTeamOdds") if isinstance(od.get("homeTeamOdds"), dict) else {}
            a_od = od.get("awayTeamOdds") if isinstance(od.get("awayTeamOdds"), dict) else {}

            sp_home_fav = None
            if od.get("spread") is not None:
                try:
                    sp_f = float(od["spread"])
                    if h_od.get("favorite") is True:
                        sp_home_fav = abs(sp_f)
                    elif a_od.get("favorite") is True:
                        sp_home_fav = -abs(sp_f)
                    else:
                        sp_home_fav = -sp_f
                except Exception:
                    sp_home_fav = None

            ou_val = None
            if od.get("overUnder") is not None:
                try:
                    ou_val = float(od["overUnder"])
                except Exception:
                    ou_val = None

            momios[(at, ht)] = {
                "spread_line": sp_home_fav,
                "total_line": ou_val,
                "home_ml": americano_a_dec(h_od.get("moneyLine")),
                "away_ml": americano_a_dec(a_od.get("moneyLine")),
                "home_sp_odds": americano_a_dec(h_od.get("spreadOdds")),
                "away_sp_odds": americano_a_dec(a_od.get("spreadOdds")),
                "over_odds": americano_a_dec(od.get("overOdds")),
                "under_odds": americano_a_dec(od.get("underOdds")),
                "fuente": (od.get("provider") or {}).get("name", "ESPN"),
            }
    except Exception:
        pass
    return momios


@st.cache_data(ttl=1800, show_spinner=False)
def obtener_lesionados_nfl():
    por_eq, por_nom = {}, {}
    try:
        r = requests.get(
            "https://site.api.espn.com/apis/site/v2/sports/football/nfl/injuries",
            headers=BROWSER_HEADERS, timeout=15,
        )
        r.raise_for_status()
        for tblk in r.json().get("injuries", []):
            t_ab = norm_team(TEAM_NAME_TO_NFL.get(tblk.get("displayName", ""), ""))
            for item in tblk.get("injuries", []):
                ath = item.get("athlete") if isinstance(item.get("athlete"), dict) else {}
                nom = ath.get("displayName") or ath.get("fullName") or ""
                if not nom:
                    continue
                eq = norm_team((ath.get("team") or {}).get("abbreviation", "")) or t_ab
                pos = str((ath.get("position") or {}).get("abbreviation", "") or "").upper()
                st_raw = str(item.get("status", "")).strip()
                st_low = st_raw.lower()
                if st_low in ("active", "healthy", ""):
                    continue
                es_fuera = any(k in st_low for k in ESTATUS_FUERA)
                info = {
                    "nombre": nom, "equipo": eq, "pos": pos or "JUG",
                    "estado": "fuera" if es_fuera else "dudoso", "es_fuera": es_fuera,
                }
                por_eq.setdefault(eq, []).append(info)
                por_nom[norm_name(nom)] = info
                if eq:
                    por_nom[(eq, clave_corta(nom))] = info
    except Exception:
        pass
    return por_eq, por_nom


@st.cache_data(ttl=3600, show_spinner=False)
def obtener_clima_nfl(partidos_clave):
    clima = {}
    hoy = (datetime.utcnow() - timedelta(hours=6)).date()
    for ht, gday, gtime, es_domo, es_neut in partidos_clave:
        ht = norm_team(ht)
        if es_domo == 1:
            clima[ht] = {"estado": "DOMO", "texto": "Domo (Controlado)", "viento": 0.0, "lluvia": 0.0}
            continue
        if es_neut == 1 or ht not in ESTADIOS_NFL or not gday:
            clima[ht] = {"estado": "OK", "texto": "Exterior (sin datos)", "viento": 0.0, "lluvia": 0.0}
            continue
        try:
            f_j = datetime.strptime(str(gday)[:10], "%Y-%m-%d").date()
            if (f_j - hoy).days < -1 or (f_j - hoy).days > 14:
                clima[ht] = {"estado": "OK", "texto": f"Histórico ({gday})", "viento": 0.0, "lluvia": 0.0}
                continue
            lat, lon = ESTADIOS_NFL[ht]
            r = requests.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": lat, "longitude": lon,
                    "hourly": "temperature_2m,precipitation,wind_speed_10m,wind_gusts_10m",
                    "timezone": "America/New_York",
                    "start_date": str(f_j), "end_date": str(f_j),
                },
                timeout=8,
            )
            r.raise_for_status()
            hr = r.json().get("hourly", {})
            times = hr.get("time", [])
            h_k = int(str(gtime).split(":")[0]) if (gtime and ":" in str(gtime)) else 13
            idxs = [times.index(f"{f_j}T{min(23, h_k + d):02d}:00") for d in range(3) if f"{f_j}T{min(23, h_k + d):02d}:00" in times]
            if not idxs and times:
                idxs = [min(h_k, len(times) - 1)]
            t_v = float(np.mean([hr["temperature_2m"][i] for i in idxs]))
            w_v = float(np.max([hr["wind_speed_10m"][i] for i in idxs]))
            g_v = float(np.max([hr["wind_gusts_10m"][i] for i in idxs]))
            p_v = float(np.max([hr["precipitation"][i] for i in idxs]))
            est = "MALO" if (w_v >= 24.0 or g_v >= 38.0 or p_v >= 2.5) else ("PRECAUCION" if w_v >= 18.0 else "OK")
            txt = f"{t_v:.0f}°C · Viento {w_v:.0f} km/h" + (f" · Lluvia {p_v:.1f}mm" if p_v >= 0.4 else "")
            clima[ht] = {"estado": est, "texto": txt, "viento": w_v, "lluvia": p_v}
        except Exception:
            clima[ht] = {"estado": "OK", "texto": "Clima no disponible", "viento": 0.0, "lluvia": 0.0}
    return clima


# --- 2. MODELO NFL POR SEMANA (PARTIDOS + PROPS + L10 SIN FUGA DE DATOS) ---
@st.cache_data(ttl=7200, show_spinner="Entrenando IA NFL (Partidos, Props y Libreta L10)...")
def generar_modelo_nfl_semana(semana_obj, es_alta_prob, usar_espn_vivo):
    temp_act, stats, sched = cargar_datos_nfl()
    s = sched.copy()
    for c_opt, val_d in [("gameday", ""), ("gametime", "13:00"), ("location", "Home"),
                         ("home_moneyline", np.nan), ("away_moneyline", np.nan),
                         ("home_rest", 7), ("away_rest", 7)]:
        if c_opt not in s.columns:
            s[c_opt] = val_d

    s["gameday_str"] = s["gameday"].fillna("").astype(str).str.slice(0, 10)
    s["es_domo"] = s["roof"].isin(["dome", "closed"]).astype(int)
    s["es_neutral"] = (s["location"].astype(str).str.lower() == "neutral").astype(int)
    s["spread_line"] = s["spread_line"].fillna(0.0)
    s["total_line"] = s["total_line"].fillna(44.5)
    s["home_rest"] = s["home_rest"].fillna(7)
    s["away_rest"] = s["away_rest"].fillna(7)

    espn_odds = obtener_momios_espn_nfl() if usar_espn_vivo else {}

    # Historial estrictamente ANTERIOR a (temp_act, semana_obj)
    s_prev = s[((s["season"] < temp_act) | (s["week"] < semana_obj)) & s["home_score"].notna() & s["away_score"].notna()].copy()
    eq_h = pd.DataFrame({
        "season": s_prev["season"], "week": s_prev["week"], "team": s_prev["home_team"],
        "opp": s_prev["away_team"], "es_home": True, "pf": s_prev["home_score"],
        "pa": s_prev["away_score"], "win": (s_prev["home_score"] > s_prev["away_score"]).astype(float),
    })
    eq_a = pd.DataFrame({
        "season": s_prev["season"], "week": s_prev["week"], "team": s_prev["away_team"],
        "opp": s_prev["home_team"], "es_home": False, "pf": s_prev["away_score"],
        "pa": s_prev["home_score"], "win": (s_prev["away_score"] > s_prev["home_score"]).astype(float),
    })
    eq_logs = pd.concat([eq_h, eq_a], ignore_index=True).sort_values(["team", "season", "week"])
    eq_logs["diff"] = eq_logs["pf"] - eq_logs["pa"]

    tiene_fg = "fg_made" in stats.columns
    stats_prev = stats[(stats["season"] < temp_act) | (stats["week"] < semana_obj)].copy()
    if tiene_fg:
        fg_t = stats_prev.groupby(["season", "week", "team"], as_index=False)["fg_made"].sum()
        eq_logs = eq_logs.merge(fg_t, on=["season", "week", "team"], how="left")
        eq_logs["fg_made"] = eq_logs["fg_made"].fillna(0.0)
    else:
        eq_logs["fg_made"] = 1.6

    # L10 real por equipo para la Libreta
    l10_map = {}
    for eq, grp in eq_logs.groupby("team"):
        ult = grp.tail(10).iloc[::-1]
        l10_map[eq] = [
            {
                "rival_txt": f"vs {r['opp']}" if r["es_home"] else f"@ {r['opp']}",
                "es_home": bool(r["es_home"]),
                "pf": int(r["pf"]), "pa": int(r["pa"]),
                "dif": int(r["pf"] - r["pa"]), "tot": int(r["pf"] + r["pa"]),
                "gano": bool(r["pf"] > r["pa"]),
            }
            for _, r in ult.iterrows()
        ]

    geq = eq_logs.groupby("team")
    eq_logs["pf_L5"] = geq["pf"].transform(lambda x: x.shift(1).rolling(5, min_periods=2).mean())
    eq_logs["pa_L5"] = geq["pa"].transform(lambda x: x.shift(1).rolling(5, min_periods=2).mean())
    eq_logs["diff_L5"] = geq["diff"].transform(lambda x: x.shift(1).rolling(5, min_periods=2).mean())
    eq_logs["win_L5"] = geq["win"].transform(lambda x: x.shift(1).rolling(5, min_periods=2).mean())
    eq_logs["fg_L5"] = geq["fg_made"].transform(lambda x: x.shift(1).rolling(5, min_periods=2).mean())

    eq_snap = eq_logs.groupby("team").tail(5).groupby("team", as_index=False).agg(
        pf_L5=("pf", "mean"), pa_L5=("pa", "mean"), diff_L5=("diff", "mean"),
        win_L5=("win", "mean"), fg_L5=("fg_made", "mean"),
    )

    # Entrenar LightGBM para Margen y Total de Puntos
    cols_r = ["season", "week", "team", "pf_L5", "pa_L5", "diff_L5", "win_L5", "fg_L5"]
    g_tr = s_prev.merge(
        eq_logs[cols_r].rename(columns={"team": "home_team", "pf_L5": "h_pf", "pa_L5": "h_pa", "diff_L5": "h_diff", "win_L5": "h_win", "fg_L5": "h_fg"}),
        on=["season", "week", "home_team"], how="left"
    ).merge(
        eq_logs[cols_r].rename(columns={"team": "away_team", "pf_L5": "a_pf", "pa_L5": "a_pa", "diff_L5": "a_diff", "win_L5": "a_win", "fg_L5": "a_fg"}),
        on=["season", "week", "away_team"], how="left"
    )
    g_tr["rest_diff"] = g_tr["home_rest"] - g_tr["away_rest"]
    g_tr["tot_pts"] = g_tr["home_score"] + g_tr["away_score"]

    feats_g = ["spread_line", "total_line", "es_domo", "rest_diff", "h_pf", "h_pa", "h_diff", "h_win", "a_pf", "a_pa", "a_diff", "a_win"]
    tr_ok = g_tr.dropna(subset=feats_g + ["result", "tot_pts"])

    sig_m, sig_t = 12.8, 13.2
    m_margin, m_total = None, None
    if len(tr_ok) >= 50:
        m_margin = lgb.LGBMRegressor(n_estimators=160, learning_rate=0.03, max_depth=3, min_child_samples=25, random_state=42, verbose=-1).fit(tr_ok[feats_g], tr_ok["result"])
        m_total = lgb.LGBMRegressor(n_estimators=160, learning_rate=0.03, max_depth=3, min_child_samples=25, random_state=42, verbose=-1).fit(tr_ok[feats_g], tr_ok["tot_pts"])
        sig_m = float(np.clip(np.std(tr_ok["result"] - m_margin.predict(tr_ok[feats_g])), 11.5, 14.2))
        sig_t = float(np.clip(np.std(tr_ok["tot_pts"] - m_total.predict(tr_ok[feats_g])), 12.0, 14.5))

    # Juegos de la semana objetivo
    s_obj = s[(s["season"] == temp_act) & (s["week"] == semana_obj)].copy()
    s_obj = s_obj.merge(
        eq_snap.rename(columns={"team": "home_team", "pf_L5": "h_pf", "pa_L5": "h_pa", "diff_L5": "h_diff", "win_L5": "h_win", "fg_L5": "h_fg"}),
        on="home_team", how="left"
    ).merge(
        eq_snap.rename(columns={"team": "away_team", "pf_L5": "a_pf", "pa_L5": "a_pa", "diff_L5": "a_diff", "win_L5": "a_win", "fg_L5": "a_fg"}),
        on="away_team", how="left"
    )
    s_obj["rest_diff"] = s_obj["home_rest"] - s_obj["away_rest"]
    for c in feats_g:
        med_v = float(tr_ok[c].median()) if (c in tr_ok.columns and len(tr_ok) > 0) else 0.0
        s_obj[c] = s_obj[c].fillna(med_v)
    s_obj["h_fg"] = s_obj["h_fg"].fillna(1.6)
    s_obj["a_fg"] = s_obj["a_fg"].fillna(1.6)

    s_obj["fuente_odds"] = "Vegas (nflverse)"
    for idx_s, r in s_obj.iterrows():
        if pd.isna(r["result"]) and (r["away_team"], r["home_team"]) in espn_odds:
            eo = espn_odds[(r["away_team"], r["home_team"])]
            if eo["spread_line"] is not None:
                s_obj.at[idx_s, "spread_line"] = eo["spread_line"]
            if eo["total_line"] is not None:
                s_obj.at[idx_s, "total_line"] = eo["total_line"]
            s_obj.at[idx_s, "fuente_odds"] = f"En vivo ({eo['fuente']})"

    if not s_obj.empty:
        if m_margin is not None and m_total is not None:
            s_obj["pred_m"] = 0.60 * m_margin.predict(s_obj[feats_g]) + 0.40 * s_obj["spread_line"]
            s_obj["pred_t"] = 0.60 * m_total.predict(s_obj[feats_g]) + 0.40 * s_obj["total_line"]
        else:
            s_obj["pred_m"] = s_obj["spread_line"]
            s_obj["pred_t"] = s_obj["total_line"]

    partidos_clave = tuple(
        (str(r["home_team"]), str(r["gameday_str"]), str(r["gametime"] or "13:00"), int(r["es_domo"]), int(r["es_neutral"]))
        for _, r in s_obj.iterrows()
    )

    # --- PROPS DE JUGADORES (7 MERCADOS REALES CON LIGHTGBM) ---
    tg_h = pd.DataFrame({
        "season": s["season"], "week": s["week"], "team": s["home_team"], "opponent": s["away_team"],
        "is_home": 1, "team_spread": s["spread_line"], "total_line": s["total_line"], "es_domo": s["es_domo"],
    })
    tg_a = pd.DataFrame({
        "season": s["season"], "week": s["week"], "team": s["away_team"], "opponent": s["home_team"],
        "is_home": 0, "team_spread": -s["spread_line"], "total_line": s["total_line"], "es_domo": s["es_domo"],
    })
    team_games = pd.concat([tg_h, tg_a], ignore_index=True)
    team_games["abs_spread"] = team_games["team_spread"].abs()

    stats_sem_real = stats[(stats["season"] == temp_act) & (stats["week"] == semana_obj)].copy()
    real_pid_map = stats_sem_real.set_index(stats_sem_real["player_id"].astype(str)).to_dict("index") if not stats_sem_real.empty else {}
    fg_real_eq = stats_sem_real.groupby("team")["fg_made"].sum().to_dict() if (not stats_sem_real.empty and tiene_fg) else {}

    name_col = "player_display_name" if "player_display_name" in stats_prev.columns else "player_name"

    cfgs_props = [
        dict(nombre="QB Yardas Pase", pos=["QB"], target="passing_yards", vol="attempts", min_vol=24,
             min_n=195.5, min_r=175.0, paso_n=10, paso_r=25, sig=28.0, count=False, aereo=True),
        dict(nombre="QB Completos", pos=["QB"], target="completions", vol="attempts", min_vol=24,
             min_n=17.5, min_r=15.5, paso_n=1, paso_r=1, sig=2.5, count=True, aereo=True),
        dict(nombre="QB Pases TD", pos=["QB"], target="passing_tds", vol="attempts", min_vol=24,
             min_n=0.5, min_r=0.5, paso_n=1, paso_r=1, sig=0.7, count=True, aereo=True, pois=True),
        dict(nombre="WR/TE Yardas Rec", pos=["WR", "TE"], target="receiving_yards", vol="targets", min_vol=5.5,
             min_n=35.5, min_r=25.0, paso_n=5, paso_r=10, sig=14.0, count=False, aereo=True),
        dict(nombre="WR/TE Recepciones", pos=["WR", "TE"], target="receptions", vol="targets", min_vol=5.5,
             min_n=3.5, min_r=2.5, paso_n=1, paso_r=1, sig=1.1, count=True, aereo=True),
        dict(nombre="RB Yardas Tierra", pos=["RB"], target="rushing_yards", vol="carries", min_vol=11,
             min_n=45.5, min_r=35.0, paso_n=5, paso_r=10, sig=16.0, count=False, aereo=False),
        dict(nombre="RB Acarreos", pos=["RB"], target="carries", vol="carries", min_vol=11,
             min_n=11.5, min_r=9.5, paso_n=1, paso_r=1, sig=2.2, count=True, aereo=False),
    ]

    props_por_equipo = {}
    alpha_q = 0.28 if es_alta_prob else 0.40
    z_q = abs(norm.ppf(alpha_q))
    juegos_sem = team_games[(team_games["season"] == temp_act) & (team_games["week"] == semana_obj)]

    for cfg in cfgs_props:
        tc, vc = cfg["target"], cfg["vol"]
        if tc not in stats_prev.columns or vc not in stats_prev.columns:
            continue
        df = stats_prev[stats_prev["position"].isin(cfg["pos"])].copy()
        df[tc] = df[tc].fillna(0.0)
        df[vc] = df[vc].fillna(0.0)
        df = df.merge(team_games, on=["season", "week", "team"], how="inner")

        def_s = df.groupby(["season", "week", "opponent"], as_index=False)[tc].sum().sort_values(["opponent", "season", "week"])
        def_s["def_L5"] = def_s.groupby("opponent")[tc].transform(lambda x: x.shift(1).rolling(5, min_periods=2).mean())
        def_act = def_s.groupby("opponent")[tc].apply(lambda x: x.tail(5).mean()).reset_index(name="def_L5")
        df = df.merge(def_s[["season", "week", "opponent", "def_L5"]], on=["season", "week", "opponent"], how="left")
        df = df[df[vc] >= 1].sort_values(["player_id", "season", "week"])

        gp = df.groupby("player_id")
        df["m5"] = gp[tc].transform(lambda x: x.shift(1).rolling(5, min_periods=3).mean())
        df["p30"] = gp[tc].transform(lambda x: x.shift(1).rolling(6, min_periods=3).quantile(0.30))
        df["sd6"] = gp[tc].transform(lambda x: x.shift(1).rolling(6, min_periods=3).std())
        df["v5"] = gp[vc].transform(lambda x: x.shift(1).rolling(5, min_periods=3).mean())

        f_p = ["m5", "p30", "sd6", "v5", "def_L5", "is_home", "team_spread", "abs_spread", "total_line", "es_domo"]
        tr_p = df.dropna(subset=f_p + [tc])
        if len(tr_p) < 60:
            continue
        p_lgb = dict(n_estimators=130, learning_rate=0.04, max_depth=3, min_child_samples=25, random_state=42, verbose=-1)
        if cfg.get("pois"):
            m_med = lgb.LGBMRegressor(objective="poisson", **p_lgb).fit(tr_p[f_p], np.maximum(tr_p[tc], 0))
            m_low = m_med
        else:
            m_low = lgb.LGBMRegressor(objective="quantile", alpha=alpha_q, **p_lgb).fit(tr_p[f_p], tr_p[tc])
            m_med = lgb.LGBMRegressor(objective="quantile", alpha=0.50, **p_lgb).fit(tr_p[f_p], tr_p[tc])

        act_ids = df[(df["season"] == temp_act) & (df["week"] >= max(1, semana_obj - 3))]["player_id"].unique()
        rows_p = []
        for pid, grp in df[df["player_id"].isin(act_ids)].groupby("player_id"):
            if len(grp) < 4:
                continue
            u5, u6 = grp.tail(5), grp.tail(6)
            if u5[vc].mean() < cfg["min_vol"]:
                continue
            rows_p.append({
                "pid": str(pid), "jug": grp[name_col].iloc[-1], "team": grp["team"].iloc[-1],
                "m5": u5[tc].mean(), "p30": u6[tc].quantile(0.30), "sd6": float(u6[tc].std() or 1.0),
                "v5": u5[vc].mean(), "vals": u6[tc].tolist(),
            })
        if not rows_p:
            continue
        pdf = pd.DataFrame(rows_p).merge(juegos_sem, on="team", how="inner").merge(def_act, on="opponent", how="left")
        if pdf.empty:
            continue
        pdf["def_L5"] = pdf["def_L5"].fillna(pdf["def_L5"].median())
        pdf["pl"] = m_low.predict(pdf[f_p])
        pdf["pm"] = np.maximum(pdf["pl"], 0.2) if cfg.get("pois") else np.maximum(m_med.predict(pdf[f_p]), pdf["pl"] + 0.5)

        min_c = cfg["min_r"] if es_alta_prob else cfg["min_n"]
        paso = cfg["paso_r"] if es_alta_prob else cfg["paso_n"]
        for _, r in pdf.iterrows():
            if cfg.get("pois"):
                mu = float(r["pm"])
                ln = (1.5 if mu >= 2.05 else 0.5) if es_alta_prob else (1.5 if mu >= 1.55 else 0.5)
                ln = max(min_c, ln)
                prob = float(1.0 - poisson.cdf(int(np.floor(ln)), mu=mu))
                etiq = f"↑ {ln:.1f}"
            else:
                if es_alta_prob and not cfg["count"]:
                    ln = float(int(max(min_c, np.floor(r["pl"] / paso) * paso)))
                    etiq = f"{int(ln)}+"
                else:
                    ln = round(max(min_c, np.floor(r["pl"] / paso) * paso + 0.5), 1)
                    etiq = f"↑ {ln:.1f}"
                sig = max((r["pm"] - r["pl"]) / max(z_q, 0.25), float(r["sd6"]) * 0.75, cfg["sig"])
                if cfg["count"]:
                    prob = 0.65 * float(1.0 - norm.cdf(ln, loc=r["pm"], scale=sig)) + 0.35 * float(1.0 - poisson.cdf(int(np.floor(ln)), mu=max(0.5, r["pm"])))
                else:
                    prob = float(1.0 - norm.cdf(ln, loc=r["pm"], scale=sig))

            p_pct = round(float(np.clip(prob * 100.0, 5.0, 90.0)), 1)
            hits = sum(v >= ln for v in r["vals"])
            tot_g = len(r["vals"])
            hr = hits / max(1, tot_g)
            if p_pct < (67.0 if es_alta_prob else 58.0) or hr < (0.65 if es_alta_prob else 0.50):
                continue

            st_r = real_pid_map.get(r["pid"])
            est_r, val_r = None, None
            if st_r is not None:
                val_r = float(st_r.get(tc, 0.0) or 0.0)
                est_r = "✅ GANADA" if val_r >= ln else "❌ PERDIDA"

            props_por_equipo.setdefault(r["team"], []).append({
                "mercado": cfg["nombre"], "jugador": r["jug"], "equipo": r["team"],
                "label": f"{r['jug']} ({r['team']}) · {cfg['nombre']} {etiq}",
                "sub": f"Proy IA: {r['pm']:.1f} · Hit L{tot_g}: {hits}/{tot_g}",
                "prob": p_pct, "cuota_est": momio_realista_casa(p_pct, "alt" if es_alta_prob else "prop"),
                "aereo": cfg["aereo"], "score": p_pct + hr * 12.0,
                "est_real": est_r, "val_real": val_r,
            })

    return temp_act, s_obj, l10_map, partidos_clave, props_por_equipo, sig_m, sig_t, espn_odds, fg_real_eq


# --- 3. LIBRETA L10 NFL ---
def analizar_libreta_nfl(logs, linea_tot):
    if not logs:
        return None
    n = len(logs)
    wins = sum(1 for x in logs if x["gano"])
    prim = logs[0]["gano"]
    racha = 0
    for x in logs:
        if x["gano"] == prim:
            racha += 1
        else:
            break
    hg = [x for x in logs if x["es_home"]]
    ag = [x for x in logs if not x["es_home"]]
    pf_sum = sum(x["pf"] for x in logs)
    pa_sum = sum(x["pa"] for x in logs)
    return {
        "n": n, "wins": wins, "losses": n - wins,
        "racha_tipo": "G" if prim else "P", "racha_len": racha,
        "home_w": sum(1 for x in hg if x["gano"]), "home_n": len(hg),
        "away_w": sum(1 for x in ag if x["gano"]), "away_n": len(ag),
        "over_cnt": sum(1 for x in logs if x["tot"] > linea_tot),
        "anoto_24": sum(1 for x in logs if x["pf"] >= 24),
        "perm_17": sum(1 for x in logs if x["pa"] <= 17),
        "gano_7": sum(1 for x in logs if x["dif"] >= 7),
        "pf_sum": pf_sum, "pa_sum": pa_sum, "dif_sum": pf_sum - pa_sum, "tot_sum": pf_sum + pa_sum,
        "pf_avg": pf_sum / n, "pa_avg": pa_sum / n, "dif_avg": (pf_sum - pa_sum) / n,
        "tot_avg": (pf_sum + pa_sum) / n,
        "pf_l3": sum(x["pf"] for x in logs[:3]) / min(3, n),
    }


def render_libreta_nfl_html(ht, at, logs_eq, eq_sel, es_h_sel, linea_tot, patrones):
    st_eq = analizar_libreta_nfl(logs_eq, linea_tot)
    if not st_eq:
        return "<div class='libreta-card'>Sin historial reciente disponible.</div>"
    n = st_eq["n"]
    pat_html = "".join(f"<div style='margin:2px 0;'>{p}</div>" for p in patrones) if patrones else "<div style='color:#c7bfb3;'>Duelo parejo sin tendencia extrema dominante.</div>"

    bullets = []
    if st_eq["racha_len"] >= 2:
        cls = "hl-green" if st_eq["racha_tipo"] == "G" else "hl-pink"
        txt = "victorias seguidas" if st_eq["racha_tipo"] == "G" else "derrotas seguidas"
        bullets.append(f"Viene de <span class='{cls}'>{st_eq['racha_len']} {txt}</span>.")

    rec_txt = f"{st_eq['wins']}-{st_eq['losses']}"
    if st_eq["wins"] >= 7:
        rec_html = f"<span class='hl-green'>{rec_txt}</span>"
    elif st_eq["wins"] <= 3:
        rec_html = f"<span class='hl-pink'>{rec_txt}</span>"
    else:
        rec_html = f"<b>{rec_txt}</b>"
    bullets.append(f"Récord en los últimos {n}: {rec_html}.")

    if st_eq["home_n"] > 0:
        if st_eq["home_w"] / st_eq["home_n"] >= 0.7:
            bullets.append(f"En casa: <span class='hl-yellow'>{st_eq['home_w']} de {st_eq['home_n']} ganados</span>.")
        else:
            bullets.append(f"En casa: {st_eq['home_w']} de {st_eq['home_n']} ganados.")
    if st_eq["away_n"] > 0:
        if st_eq["away_w"] / st_eq["away_n"] >= 0.7:
            bullets.append(f"De visita: <span class='hl-yellow'>{st_eq['away_w']} de {st_eq['away_n']} ganados</span>.")
        else:
            bullets.append(f"De visita: {st_eq['away_w']} de {st_eq['away_n']} ganados.")

    bullets.append(f"{st_eq['over_cnt']} de {n} pasaron de {linea_tot:.1f} puntos.")
    if st_eq["anoto_24"] >= 5:
        bullets.append(f"<span class='hl-green'>Anotó 24 o más puntos en {st_eq['anoto_24']} de {n}</span>.")
    if st_eq["perm_17"] >= 5:
        bullets.append(f"<span class='hl-green'>Permitió 17 puntos o menos en {st_eq['perm_17']} de {n}</span>.")
    if st_eq["gano_7"] >= 4:
        bullets.append(f"<span class='hl-green'>Ganó por 7 o más puntos en {st_eq['gano_7']} de {n}</span>.")

    dl3 = st_eq["pf_l3"] - st_eq["pf_avg"]
    if dl3 >= 3.5:
        bullets.append(f"Ofensiva <span class='hl-yellow'>en alza</span>: {st_eq['pf_l3']:.1f} pts en los últimos 3 contra {st_eq['pf_avg']:.1f} de promedio.")
    elif dl3 <= -3.5:
        bullets.append(f"Ofensiva <span class='hl-pink'>a la baja</span>: {st_eq['pf_l3']:.1f} pts en los últimos 3 contra {st_eq['pf_avg']:.1f} de promedio.")
    bullets.append(f"Promedio: anota <b>{st_eq['pf_avg']:.1f}</b> y permite <b>{st_eq['pa_avg']:.1f}</b>.")

    rows_html = []
    for i, g in enumerate(logs_eq):
        jl = "Último" if i == 0 else f"Hace {i + 1}"
        rb = "<span class='badge-g'>G</span>" if g["gano"] else "<span class='badge-p'>P</span>"
        dc = f"<span class='badge-y'>{g['dif']:+d}</span>" if abs(g["dif"]) <= 7 else f"{g['dif']:+d}"
        tc = f"<span class='badge-y'>{g['tot']}</span>" if g["tot"] > linea_tot else f"{g['tot']}"
        rows_html.append(f"<tr><td>{jl}</td><td>{g['rival_txt']}</td><td>{rb}</td><td>{g['pf']}-{g['pa']}</td><td>{dc}</td><td>{tc}</td></tr>")

    rol_txt = "Local" if es_h_sel else "Visita"
    bullets_html = "".join(f"<div class='lib-bullet'>✎ {b}</div>" for b in bullets)
    tabla_html = "".join(rows_html)

    return (
        f"<div class='libreta-card'>"
        f"<div class='lib-title'>📒 Libreta · {ht} vs {at}</div>"
        f"<div class='lib-sub'>Últimos {n} partidos reales de temporada regular. Línea total usada: {linea_tot:.1f} pts.</div>"
        f"<div class='lib-repeat'><div class='lib-repeat-hdr'>Lo que se repite en este partido</div>{pat_html}</div>"
        f"<div class='lib-team-hdr'><div class='lib-avatar'>{eq_sel}</div>"
        f"<div><div class='lib-team-name'>{NFL_TEAMS_FULL.get(eq_sel, eq_sel)}</div>"
        f"<div class='lib-sub' style='margin:0;'>{rol_txt} · últimos {n} partidos</div></div></div>"
        f"{bullets_html}"
        f"<div class='lib-legend'><span class='hl-yellow'>amarillo</span> = patrón / pasa la línea / juego de 1 posesión (≤7 pts) &nbsp; "
        f"<span class='hl-green'>verde</span> = racha ganadora &nbsp; <span class='hl-pink'>rosa</span> = racha perdedora</div>"
        f"<table class='lib-table'><thead><tr><th>Juego</th><th>Rival</th><th>Res.</th><th>Marcador</th><th>Dif.</th><th>Total</th></tr></thead>"
        f"<tbody>{tabla_html}"
        f"<tr class='lib-foot-row'><td colspan='3'>SUMA {n} juegos</td><td>{st_eq['pf_sum']}-{st_eq['pa_sum']}</td><td>{st_eq['dif_sum']:+d}</td><td>{st_eq['tot_sum']}</td></tr>"
        f"<tr><td colspan='3' style='color:#c7bfb3;'>Promedio por juego</td><td>{st_eq['pf_avg']:.1f}-{st_eq['pa_avg']:.1f}</td><td>{st_eq['dif_avg']:+.1f}</td><td>{st_eq['tot_avg']:.1f}</td></tr>"
        f"</tbody></table><div class='lib-note'>Marcadores oficiales de nflverse anteriores a la semana seleccionada.</div></div>"
    )


def evaluar_pick_nfl(m, row_j, fg_tot_real=None):
    if pd.isna(row_j["home_score"]) or pd.isna(row_j["away_score"]):
        return None, None
    hs, as_ = int(row_j["home_score"]), int(row_j["away_score"])
    marc = f"{row_j['home_team']} {hs}-{as_} {row_j['away_team']}"
    k, v = m.get("eval_key", ""), float(m.get("eval_val", 0.0))

    if k == "ml_h":
        return ("⚪ PUSH" if hs == as_ else ("✅ GANADA" if hs > as_ else "❌ PERDIDA")), marc
    if k == "ml_a":
        return ("⚪ PUSH" if hs == as_ else ("✅ GANADA" if as_ > hs else "❌ PERDIDA")), marc
    if k == "sp_h":
        mc = (hs - as_) + v
        return ("⚪ PUSH" if mc == 0 else ("✅ GANADA" if mc > 0 else "❌ PERDIDA")), marc
    if k == "sp_a":
        mc = (as_ - hs) + v
        return ("⚪ PUSH" if mc == 0 else ("✅ GANADA" if mc > 0 else "❌ PERDIDA")), marc
    if k == "over_tot":
        t = hs + as_
        return ("⚪ PUSH" if t == v else ("✅ GANADA" if t > v else "❌ PERDIDA")), marc
    if k == "under_tot":
        t = hs + as_
        return ("⚪ PUSH" if t == v else ("✅ GANADA" if t < v else "❌ PERDIDA")), marc
    if k == "h_over":
        return ("✅ GANADA" if hs > v else "❌ PERDIDA"), marc
    if k == "a_over":
        return ("✅ GANADA" if as_ > v else "❌ PERDIDA"), marc
    if k == "fg_over" and fg_tot_real is not None:
        return ("✅ GANADA" if fg_tot_real > v else "❌ PERDIDA"), f"{fg_tot_real} FG"
    if k == "fg_under" and fg_tot_real is not None:
        return ("✅ GANADA" if fg_tot_real < v else "❌ PERDIDA"), f"{fg_tot_real} FG"
    return None, marc


# --- INTERFAZ PRINCIPAL ---
if "nfl_boleto" not in st.session_state:
    st.session_state["nfl_boleto"] = []

temp_act, _, sched_base = cargar_datos_nfl()
sched_t = sched_base[sched_base["season"] == temp_act]
pend = sched_t[sched_t["result"].isna()]
semana_activa = int(pend["week"].min()) if len(pend) > 0 else int(sched_t["week"].max())
semanas_disp = sorted([int(w) for w in sched_t["week"].dropna().unique() if 5 <= int(w) <= min(18, semana_activa + 1)])

with st.sidebar:
    st.header("Configuración NFL")
    idx_s = semanas_disp.index(semana_activa) if semana_activa in semanas_disp else len(semanas_disp) - 1
    semana_sel = st.selectbox(
        "Semana", semanas_disp, index=idx_s,
        format_func=lambda w: f"Semana {w} (Actual)" if w == semana_activa else (f"Semana {w} (Pasada - Auditar)" if w < semana_activa else f"Semana {w} (Próxima)")
    )
    es_pasada = (semana_sel < semana_activa)

    modo_pick = st.radio(
        "Estrategia IA",
        ["Alta Probabilidad (72%–82% real)", "Normal de Casa (55%–70%)"],
        index=0,
    )
    es_alta_prob = modo_pick.startswith("Alta Probabilidad")
    num_patas_auto = st.slider("Patas en Parlay Automático", 2, 5, 3)
    incluir_props_parlay = st.checkbox("Incluir Props de Jugadores en Parlay Auto", value=True)
    bank_total = st.number_input("Tu Bankroll ($ MXN)", min_value=100, value=1000, step=100)

    if st.button("Actualizar NFL (ESPN + Clima + Lesiones)"):
        st.cache_data.clear()
        st.rerun()

    st.divider()
    st.subheader(f"🧾 Tu Boleto NFL ({len(st.session_state['nfl_boleto'])})")
    if st.session_state["nfl_boleto"]:
        pt, ct = 1.0, 1.0
        for bi, b in enumerate(st.session_state["nfl_boleto"]):
            pt *= (b["prob"] / 100.0)
            ct *= b["cuota"]
            st.caption(f"**{bi+1}. {b['partido']}** · {b['pick']} ({b['prob']:.1f}% @ `{b['cuota']:.2f}x`)")
        ev_b = ((pt * ct) - 1.0) * 100.0
        st_s = round(bank_total * (kelly_pct_bank(pt * 100, ct) / 100.0), 0)
        st.metric("Cuota Parlay", f"{ct:.2f}x", delta=f"Prob real: {pt*100:.1f}%")
        st.metric("Valor (+EV)", f"{ev_b:+.1f}%", delta=f"Sugerido: ${st_s:,.0f} MXN" if st_s > 0 else "Cuota justa/cara")
        if st.button("Limpiar boleto NFL"):
            st.session_state["nfl_boleto"] = []
            st.rerun()
    else:
        st.caption("Usa `＋` o `Pasar Parlay al Boleto` para armar tu ticket.")

temp_act, s_obj, l10_map, partidos_clave, props_por_eq, sig_m, sig_t, espn_odds, fg_real_eq = generar_modelo_nfl_semana(
    semana_sel, es_alta_prob, usar_espn_vivo=(not es_pasada)
)
clima_map = obtener_clima_nfl(partidos_clave) if not es_pasada else {}
inj_por_eq, inj_por_nom = obtener_lesionados_nfl() if not es_pasada else ({}, {})

# --- CONSTRUIR ANÁLISIS POR PARTIDO Y CANDIDATOS AL PARLAY AUTOMÁTICO ---
partidos_analizados = []
candidatos_parlay = []

for _, r in s_obj.iterrows():
    ht, at = r["home_team"], r["away_team"]
    terminado = pd.notna(r["home_score"]) and pd.notna(r["away_score"])
    cl = clima_map.get(ht, {"estado": "DOMO" if r["es_domo"] == 1 else "OK", "texto": "Domo" if r["es_domo"] == 1 else "Histórico", "viento": 0.0, "lluvia": 0.0})
    eo = espn_odds.get((at, ht), {})

    margen = float(r["pred_m"])
    tot_fin = float(r["pred_t"])
    if cl["estado"] == "MALO":
        tot_fin -= 3.0
    exp_h = (tot_fin + margen) / 2.0
    exp_a = (tot_fin - margen) / 2.0

    sp_ref = round(float(r["spread_line"]) * 2.0) / 2.0
    tot_ref = round(float(r["total_line"]) * 2.0) / 2.0

    p_ml_h = round(float(np.clip((1.0 - norm.cdf(0.0, loc=margen, scale=sig_m)) * 100.0, 6.0, 94.0)), 1)
    p_ml_a = round(100.0 - p_ml_h, 1)
    fav_es_h = (margen >= 0)
    fav_c, dog_c = (ht, at) if fav_es_h else (at, ht)
    abs_sp = max(0.5, abs(sp_ref))

    mu_fav = abs(margen)
    p_sp_fav = round(float(np.clip((1.0 - norm.cdf(abs_sp, loc=mu_fav, scale=sig_m)) * 100.0, 6.0, 92.0)), 1)
    p_sp_dog = round(100.0 - p_sp_fav, 1)
    p_ov = round(float(np.clip((1.0 - norm.cdf(tot_ref, loc=tot_fin, scale=sig_t)) * 100.0, 6.0, 92.0)), 1)
    p_un = round(100.0 - p_ov, 1)

    c_ml_h = clamp_cuota(eo.get("home_ml") or americano_a_dec(r.get("home_moneyline")) or momio_realista_casa(p_ml_h, "main"))
    c_ml_a = clamp_cuota(eo.get("away_ml") or americano_a_dec(r.get("away_moneyline")) or momio_realista_casa(p_ml_a, "main"))
    c_sp_fav = clamp_cuota((eo.get("home_sp_odds") if fav_es_h else eo.get("away_sp_odds")) or 1.91)
    c_sp_dog = clamp_cuota((eo.get("away_sp_odds") if fav_es_h else eo.get("home_sp_odds")) or 1.91)
    c_ov = clamp_cuota(eo.get("over_odds") or 1.91)
    c_un = clamp_cuota(eo.get("under_odds") or 1.91)

    mercados_main = [
        {"label": f"{ht} gana (ML)", "prob": p_ml_h, "cuota_est": c_ml_h, "eval_key": "ml_h", "eval_val": 0.0},
        {"label": f"{at} gana (ML)", "prob": p_ml_a, "cuota_est": c_ml_a, "eval_key": "ml_a", "eval_val": 0.0},
        {"label": f"{fav_c} {-abs_sp:+.1f}", "prob": p_sp_fav, "cuota_est": c_sp_fav, "eval_key": "sp_h" if fav_es_h else "sp_a", "eval_val": -abs_sp},
        {"label": f"{dog_c} {+abs_sp:+.1f}", "prob": p_sp_dog, "cuota_est": c_sp_dog, "eval_key": "sp_a" if fav_es_h else "sp_h", "eval_val": +abs_sp},
        {"label": f"Over {tot_ref:.1f} pts", "prob": p_ov, "cuota_est": c_ov, "eval_key": "over_tot", "eval_val": tot_ref},
        {"label": f"Under {tot_ref:.1f} pts", "prob": p_un, "cuota_est": c_un, "eval_key": "under_tot", "eval_val": tot_ref},
    ]

    sp_fav_alt = round((-abs_sp + 6.5) * 2.0) / 2.0
    p_sp_fav_alt = round(float(np.clip((1.0 - norm.cdf(-sp_fav_alt, loc=mu_fav, scale=sig_m)) * 100.0, 6.0, 91.0)), 1)
    tot_ov_alt = round((tot_ref - 7.5) * 2.0) / 2.0
    p_ov_alt = round(float(np.clip((1.0 - norm.cdf(tot_ov_alt, loc=tot_fin, scale=sig_t)) * 100.0, 6.0, 91.0)), 1)
    tot_un_alt = round((tot_ref + 7.5) * 2.0) / 2.0
    p_un_alt = round(float(np.clip(norm.cdf(tot_un_alt, loc=tot_fin, scale=sig_t) * 100.0, 6.0, 91.0)), 1)

    ln_h_eq = np.floor(exp_h - 4.5) + 0.5
    ln_a_eq = np.floor(exp_a - 4.5) + 0.5
    p_h_eq = round(float(np.clip((1.0 - norm.cdf(ln_h_eq, loc=exp_h, scale=8.8)) * 100.0, 6.0, 90.0)), 1)
    p_a_eq = round(float(np.clip((1.0 - norm.cdf(ln_a_eq, loc=exp_a, scale=8.8)) * 100.0, 6.0, 90.0)), 1)

    mu_fg = float(np.clip(r["h_fg"] + r["a_fg"], 2.0, 4.8))
    if cl["estado"] == "MALO":
        mu_fg *= 0.85
    p_fg_o25 = round(float(np.clip((1.0 - poisson.cdf(2, mu=mu_fg)) * 100.0, 6.0, 90.0)), 1)
    p_fg_u45 = round(float(np.clip(poisson.cdf(4, mu=mu_fg) * 100.0, 6.0, 90.0)), 1)
    fg_tot_real = (int(fg_real_eq.get(ht, 0) + fg_real_eq.get(at, 0))) if (terminado and ht in fg_real_eq and at in fg_real_eq) else None

    mercados_extra = [
        {"label": f"{fav_c} {fmt_signed(sp_fav_alt)} (Spread Alt)", "prob": p_sp_fav_alt, "cuota_est": momio_realista_casa(p_sp_fav_alt, "alt"),
         "eval_key": "sp_h" if fav_es_h else "sp_a", "eval_val": sp_fav_alt, "tag": "ALTA PROB · SPREAD ALT"},
        {"label": f"Over {tot_ov_alt:.1f} pts (Total Alt)", "prob": p_ov_alt, "cuota_est": momio_realista_casa(p_ov_alt, "alt"),
         "eval_key": "over_tot", "eval_val": tot_ov_alt, "tag": "ALTA PROB · OVER ALT"},
        {"label": f"Under {tot_un_alt:.1f} pts (Total Alt)", "prob": p_un_alt, "cuota_est": momio_realista_casa(p_un_alt, "alt"),
         "eval_key": "under_tot", "eval_val": tot_un_alt, "tag": "ALTA PROB · UNDER ALT"},
        {"label": f"{ht} ↑ {ln_h_eq:.1f} pts (Equipo)", "prob": p_h_eq, "cuota_est": momio_realista_casa(p_h_eq, "alt"),
         "eval_key": "h_over", "eval_val": ln_h_eq, "tag": "PUNTOS EQUIPO"},
        {"label": f"{at} ↑ {ln_a_eq:.1f} pts (Equipo)", "prob": p_a_eq, "cuota_est": momio_realista_casa(p_a_eq, "alt"),
         "eval_key": "a_over", "eval_val": ln_a_eq, "tag": "PUNTOS EQUIPO"},
        {"label": "Over 2.5 Goles de Campo", "prob": p_fg_o25, "cuota_est": momio_realista_casa(p_fg_o25, "prop"),
         "eval_key": "fg_over", "eval_val": 2.5, "tag": "GOLES DE CAMPO"},
        {"label": "Under 4.5 Goles de Campo", "prob": p_fg_u45, "cuota_est": momio_realista_casa(p_fg_u45, "prop"),
         "eval_key": "fg_under", "eval_val": 4.5, "tag": "GOLES DE CAMPO"},
    ]

    props_juego = []
    for pr in (props_por_eq.get(ht, []) + props_por_eq.get(at, [])):
        if not es_pasada:
            les = inj_por_nom.get(norm_name(pr["jugador"])) or inj_por_nom.get((pr["equipo"], clave_corta(pr["jugador"])))
            if les and les["es_fuera"]:
                continue
            if cl["estado"] == "MALO" and pr["aereo"]:
                continue
            pr = dict(pr)
            if les:
                pr["sub"] += " · ⚠️ DUDA"
                pr["score"] -= 8.0
        props_juego.append(pr)
    props_juego.sort(key=lambda x: x["score"], reverse=True)

    if es_alta_prob:
        cands = [m for m in mercados_extra[:5] if 72.0 <= m["prob"] <= 84.0]
        if max(p_ml_h, p_ml_a) >= 72.0:
            cands.append(mercados_main[0] if fav_es_h else mercados_main[1])
        pick_sug = max(cands, key=lambda x: x["prob"] - (10.0 if x["prob"] > 85.0 else 0.0)) if cands else mercados_extra[0]
        tag_sug = pick_sug.get("tag", "ALTA PROBABILIDAD · NFL")
    else:
        pick_sug = mercados_main[2] if max(p_ml_h, p_ml_a) >= 65.0 else (mercados_main[0] if fav_es_h else mercados_main[1])
        tag_sug = "PICK PRINCIPAL · VALOR"

    cuota_min = round(cuota_justa(pick_sug["prob"]) * 1.03, 2)
    desc_sug = f"Proyección IA: {ht} {exp_h:.1f} - {exp_a:.1f} {at} (Total {tot_fin:.1f}). Clima: {cl['texto']}. Juégala solo si tu casa paga {cuota_min:.2f} o más."

    logs_h, logs_a = l10_map.get(ht, []), l10_map.get(at, [])
    lh, la = analizar_libreta_nfl(logs_h, tot_ref), analizar_libreta_nfl(logs_a, tot_ref)
    patrones = []
    if lh and lh["home_n"] >= 3 and lh["home_w"] / lh["home_n"] >= 0.75:
        patrones.append(f"<span class='hl-green'>{ht} es fuerte en casa</span> ({lh['home_w']}/{lh['home_n']}).")
    if la and la["away_n"] >= 3 and la["away_w"] / la["away_n"] >= 0.75:
        patrones.append(f"<span class='hl-green'>{at} gana fuera</span> ({la['away_w']}/{la['away_n']}).")
    if lh and la and lh["over_cnt"] >= 6 and la["over_cnt"] >= 6:
        patrones.append(f"<span class='hl-yellow'>Ambos superan {tot_ref:.1f} pts</span> ({lh['over_cnt']}/10 y {la['over_cnt']}/10).")
    if cl["estado"] == "MALO":
        patrones.append(f"<span class='hl-pink'>Alerta de clima</span> ({cl['texto']}): favorece acarreos y bajas.")

    titulo_tab = f"{ht} {int(r['home_score'])}-{int(r['away_score'])} {at}" if terminado else f"{r['gameday_str'][5:]} · {at} @ {ht}"
    partidos_analizados.append({
        "titulo": titulo_tab, "row": r, "ht": ht, "at": at, "terminado": terminado,
        "exp_h": exp_h, "exp_a": exp_a, "tot_fin": tot_fin, "tot_ref": tot_ref,
        "clima": cl, "mercados_main": mercados_main, "mercados_extra": mercados_extra,
        "props": props_juego, "fg_tot_real": fg_tot_real,
        "pick_sug": pick_sug, "tag_sug": tag_sug, "desc_sug": desc_sug, "cuota_min": cuota_min,
        "inj_h": inj_por_eq.get(ht, []), "inj_a": inj_por_eq.get(at, []),
        "logs_h": logs_h, "logs_a": logs_a, "patrones": patrones,
    })

    if es_pasada or (not terminado):
        est_s, _ = evaluar_pick_nfl(pick_sug, r, fg_tot_real)
        candidatos_parlay.append({
            "gkey": f"{at}_{ht}", "partido": f"{at} @ {ht}", "tipo": "Partido",
            "label": pick_sug["label"], "sub": f"{r['fuente_odds']} · Clima: {cl['texto']}",
            "prob": pick_sug["prob"], "cuota_est": clamp_cuota(pick_sug["cuota_est"]),
            "score": pick_sug["prob"] + (2.5 if cl["estado"] in ("OK", "DOMO") else -3.0),
            "est_real": est_s,
        })
        if incluir_props_parlay and props_juego:
            top_pr = props_juego[0]
            candidatos_parlay.append({
                "gkey": f"{at}_{ht}", "partido": f"{at} @ {ht}", "tipo": "Prop Jugador",
                "label": top_pr["label"], "sub": top_pr["sub"],
                "prob": top_pr["prob"], "cuota_est": clamp_cuota(top_pr["cuota_est"]),
                "score": top_pr["score"] - 2.0,
                "est_real": top_pr["est_real"],
            })

# --- TÍTULO ---
st.title(f"🏈 IA NFL · Semana {semana_sel}")
st.caption(f"Temporada {temp_act} · Modo: **{modo_pick}** · Momios en vivo ESPN + Curva Power-Vig calibrada")

# ==========================================================
# SECCIÓN 1: PARLAY AUTOMÁTICO DE LA SEMANA (NFL)
# ==========================================================
candidatos_parlay.sort(key=lambda x: x["score"], reverse=True)
parlay_auto, usados_g = [], set()
for c in candidatos_parlay:
    if c["gkey"] in usados_g:
        continue
    parlay_auto.append(c)
    usados_g.add(c["gkey"])
    if len(parlay_auto) == num_patas_auto:
        break

if parlay_auto:
    st.markdown(
        f"<div class='parlay-banner'>"
        f"<div class='parlay-tag'>{'AUDITORÍA PARLAY AUTOMÁTICO' if es_pasada else 'PARLAY RECOMENDADO DE LA SEMANA · IA NFL'}</div>"
        f"<div class='parlay-title'>Ticket Automático de {len(parlay_auto)} Patas (Partidos Distintos)</div>"
        f"<div style='font-size:12px;color:#b8d4c2;'>Cuotas pre-cargadas con ESPN en vivo y curva realista de casa; ajusta cualquier número si Draftea paga distinto.</div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    p_conj, c_conj = 1.0, 1.0
    g_ok, g_bad = 0, 0
    for i_pa, leg in enumerate(parlay_auto):
        justa = cuota_justa(leg["prob"])
        c1, c2, c3 = st.columns([4.7, 1.15, 1.25])
        with c3:
            c_usr = st.number_input(
                "cuota", min_value=1.01, max_value=25.0, value=clamp_cuota(leg["cuota_est"]),
                step=0.01, format="%.2f", key=f"nfl_auto_{semana_sel}_{es_alta_prob}_{i_pa}_{leg['gkey']}",
                label_visibility="collapsed"
            )
        ev_i = ((leg["prob"] / 100.0) * c_usr - 1.0) * 100.0
        fill_c = "bar-fill-high" if leg["prob"] >= 75.0 else "bar-fill"
        br = f" &nbsp; <b style='color:#4ade80;'>{leg['est_real']}</b>" if leg["est_real"] == "✅ GANADA" else (f" &nbsp; <b style='color:#f87171;'>{leg['est_real']}</b>" if leg["est_real"] == "❌ PERDIDA" else "")
        with c1:
            st.markdown(
                f"<div class='bar-wrap'>"
                f"<div><span class='bar-title'>{i_pa+1}. [{leg['partido']}] {leg['label']}</span>"
                f"<span class='bar-fair'>justa {justa:.2f}</span>{br}</div>"
                f"<div class='bar-sub'>{leg['tipo']} · {leg['sub']}</div>"
                f"<div class='bar-track'><div class='{fill_c}' style='width:{min(100, leg['prob']):.1f}%;'></div></div>"
                f"</div>",
                unsafe_allow_html=True,
            )
        with c2:
            ev_h = f"<div class='ev-pos'>+{ev_i:.1f}% EV</div>" if ev_i >= 0 else f"<div class='ev-neg'>{ev_i:.1f}%</div>"
            st.markdown(f"<div class='pct-txt'>{leg['prob']:.1f}%</div>{ev_h}", unsafe_allow_html=True)

        p_conj *= (leg["prob"] / 100.0)
        c_conj *= c_usr
        if leg["est_real"] == "✅ GANADA":
            g_ok += 1
        elif leg["est_real"] == "❌ PERDIDA":
            g_bad += 1

    ev_tot = ((p_conj * c_conj) - 1.0) * 100.0
    k_auto = kelly_pct_bank(p_conj * 100, c_conj)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Cuota Parlay Est.", f"{c_conj:.2f}x")
    m2.metric("Prob. Real Conjunta", f"{p_conj * 100:.1f}%")
    if g_bad > 0:
        m3.metric("Patas Acertadas", f"{g_ok}/{len(parlay_auto)}")
        m4.metric("Resultado", "❌ PERDIDO")
    elif g_ok == len(parlay_auto) and g_ok > 0:
        m3.metric("Patas Acertadas", f"{g_ok}/{len(parlay_auto)}")
        m4.metric("Resultado", "✅ GANADO")
    else:
        m3.metric("Valor (+EV)", f"{ev_tot:+.1f}%")
        m4.metric("Stake Sugerido", f"{k_auto:.1f}% (${bank_total * k_auto / 100:,.0f})" if k_auto > 0 else "Ajustar cuotas")

    if st.button("＋ Pasar este Parlay Automático a mi Boleto", type="primary"):
        st.session_state["nfl_boleto"] = [
            {"partido": l["partido"], "pick": l["label"], "prob": l["prob"], "cuota": l["cuota_est"]}
            for l in parlay_auto
        ]
        st.toast("Parlay automático cargado al boleto.")
        st.rerun()

st.divider()

# ==========================================================
# SECCIÓN 2: TARJETA DEL PARTIDO + LIBRETA L10
# ==========================================================
if not partidos_analizados:
    st.warning("No hay partidos disponibles en esta semana.")
    st.stop()

titulos = [p["titulo"] for p in partidos_analizados]
sel_idx = st.selectbox("Analizar partido individual:", range(len(titulos)), format_func=lambda i: titulos[i])
P = partidos_analizados[sel_idx]

vista = st.radio("Vista", ["📊 Tarjeta de Partido y Props", "📒 Libreta (Últimos 10 Partidos)"], horizontal=True, label_visibility="collapsed")

if vista.startswith("📊"):
    ht, at, rj = P["ht"], P["at"], P["row"]
    est_sug, marc_r = evaluar_pick_nfl(P["pick_sug"], rj, P["fg_tot_real"])

    hdr_pill = f"<div class='proj-pill'>Final: {marc_r}</div>" if P["terminado"] else f"<div class='proj-pill'>Proy {P['exp_h']:.1f} - {P['exp_a']:.1f} · Total {P['tot_fin']:.1f}</div>"
    st.markdown(
        f"<div class='match-card'><div class='match-header'>"
        f"<div><div class='team-code'>{ht}</div><div class='team-sub'>LOCAL · {rj['gameday_str']}</div></div>"
        f"<div style='color:#9aa0a6;font-weight:700;font-size:13px;'>VS</div>"
        f"<div style='text-align:right;'><div class='team-code'>{at}</div><div class='team-sub'>VISITA</div>{hdr_pill}</div>"
        f"</div></div>",
        unsafe_allow_html=True,
    )

    def render_barra_nfl(label, prob, cuota_est, idx_k, sub_txt="", est_r=None, val_r=""):
        justa = cuota_justa(prob)
        c_add, c_bar, c_pct, c_inp = st.columns([0.65, 4.4, 1.15, 1.25])
        with c_inp:
            c_u = st.number_input("cuota", min_value=1.01, max_value=25.0, value=clamp_cuota(cuota_est),
                                  step=0.01, format="%.2f", key=f"nfl_b_{semana_sel}_{ht}_{at}_{idx_k}", label_visibility="collapsed")
        ev_p = ((prob / 100.0) * c_u - 1.0) * 100.0
        fc = "bar-fill-high" if prob >= 72.0 else "bar-fill"
        br = f" &nbsp; <b style='color:#4ade80;'>{est_r}{val_r}</b>" if est_r == "✅ GANADA" else (f" &nbsp; <b style='color:#f87171;'>{est_r}{val_r}</b>" if est_r == "❌ PERDIDA" else "")
        with c_add:
            if st.button("＋", key=f"nfl_add_{semana_sel}_{ht}_{at}_{idx_k}"):
                st.session_state["nfl_boleto"].append({"partido": f"{at} @ {ht}", "pick": label, "prob": prob, "cuota": c_u})
                st.toast(f"Agregado: {label}")
                st.rerun()
        sh = f"<div class='bar-sub'>{sub_txt}</div>" if sub_txt else ""
        with c_bar:
            st.markdown(
                f"<div class='bar-wrap'><div><span class='bar-title'>{label}</span><span class='bar-fair'>justa {justa:.2f}</span>{br}</div>"
                f"{sh}<div class='bar-track'><div class='{fc}' style='width:{min(100, prob):.1f}%;'></div></div></div>",
                unsafe_allow_html=True,
            )
        with c_pct:
            eh = f"<div class='ev-pos'>+{ev_p:.1f}% EV</div>" if ev_p >= 0.3 else f"<div class='ev-neg'>{ev_p:.1f}%</div>"
            st.markdown(f"<div class='pct-txt'>{prob:.1f}%</div>{eh}", unsafe_allow_html=True)

    for i_m, m in enumerate(P["mercados_main"]):
        er, _ = evaluar_pick_nfl(m, rj, P["fg_tot_real"])
        render_barra_nfl(m["label"], m["prob"], m["cuota_est"], f"m_{i_m}", est_r=er)

    with st.expander("▶ MÁS MERCADOS DE PARTIDO (SPREAD ALT · TOTALES ALT · PUNTOS EQUIPO · GOLES DE CAMPO)"):
        for i_e, me in enumerate(P["mercados_extra"]):
            er, _ = evaluar_pick_nfl(me, rj, P["fg_tot_real"])
            render_barra_nfl(me["label"], me["prob"], me["cuota_est"], f"e_{i_e}", est_r=er)

    with st.expander(f"▶ PROPS DE JUGADORES DEL PARTIDO ({len(P['props'])} · QB / WR / TE / RB)"):
        if not P["props"]:
            st.caption("Sin props de alta confianza tras filtros de salud y clima.")
        else:
            for i_p, pr in enumerate(P["props"][:14]):
                vr = f" ({pr['val_real']:.0f})" if pr["val_real"] is not None else ""
                render_barra_nfl(pr["label"], pr["prob"], pr["cuota_est"], f"p_{i_p}_{pr['jugador']}", sub_txt=pr["sub"], est_r=pr["est_real"], val_r=vr)

    ps = P["pick_sug"]
    k_s = kelly_pct_bank(ps["prob"], P["cuota_min"]) or 2.5
    eb = f" · {est_sug}" if est_sug else ""
    st.markdown(
        f"<div class='suggest-box'><div class='suggest-top'>"
        f"<div><div class='suggest-tag'>{P['tag_sug']}{eb}</div><div class='suggest-pick'>{ps['label']}</div></div>"
        f"<div class='suggest-pct'>{ps['prob']:.1f}%</div></div>"
        f"<div class='suggest-desc'>{P['desc_sug']}</div>"
        f"<div class='suggest-foot'><div><div style='font-size:11px;font-weight:700;color:#86efac;'>APUESTA SUGERIDA · SOLO CON VALOR</div>"
        f"<div style='font-size:12px;color:#c8dfd0;'>Modelo {ps['prob']:.1f}% · cuota est. casa <b>{ps['cuota_est']:.2f}x</b> · rentable desde <b>{P['cuota_min']:.2f}x</b></div></div>"
        f"<div class='bank-badge'>{k_s:.1f}% del bank (${bank_total * k_s / 100:,.0f})</div></div></div>",
        unsafe_allow_html=True,
    )

    chips = f"<span class='chip-blue'>Clima: {P['clima']['texto']}</span>"
    chips += f"<span class='chip-green'>Fuente: {rj['fuente_odds']}</span>"
    for inj in P["inj_h"][:6]:
        chips += f"<span class='chip-inj'>{ht} · {inj['nombre']} ({inj['pos']}) {inj['estado']}</span>"
    for inj in P["inj_a"][:6]:
        chips += f"<span class='chip-inj'>{at} · {inj['nombre']} ({inj['pos']}) {inj['estado']}</span>"
    st.markdown(f"<div class='chips-row'>{chips}</div>", unsafe_allow_html=True)

else:
    ht, at = P["ht"], P["at"]
    ek = f"nfl_lib_{semana_sel}_{ht}_{at}"
    if ek not in st.session_state:
        st.session_state[ek] = ht
    c1, c2 = st.columns(2)
    with c1:
        if st.button(f"{ht} (Local)", use_container_width=True, type="primary" if st.session_state[ek] == ht else "secondary"):
            st.session_state[ek] = ht
            st.rerun()
    with c2:
        if st.button(f"{at} (Visita)", use_container_width=True, type="primary" if st.session_state[ek] == at else "secondary"):
            st.session_state[ek] = at
            st.rerun()
    eq_a = st.session_state[ek]
    st.markdown(render_libreta_nfl_html(ht, at, P["logs_h"] if eq_a == ht else P["logs_a"], eq_a, eq_a == ht, P["tot_ref"], P["patrones"]), unsafe_allow_html=True)
