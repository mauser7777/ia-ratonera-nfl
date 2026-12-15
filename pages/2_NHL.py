import re
import unicodedata
import warnings
warnings.filterwarnings("ignore")

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
import requests
import streamlit as st
import pandas as pd
import numpy as np
import lightgbm as lgb
from scipy.stats import poisson, nbinom

st.set_page_config(page_title="IA NHL · Parlay Combinado, SGP y Libreta L10", layout="wide")

# --- ESTILOS DARK + BARRAS VERDES + SGP AZUL + LIBRETA RAYADA (IDÉNTICO A NFL) ---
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

.sgp-banner {
    background: linear-gradient(135deg, #16202c 0%, #1a1f28 100%);
    border: 1px solid #38bdf8;
    border-radius: 16px;
    padding: 16px 20px;
    margin: 12px 0 14px 0;
}
.sgp-tag { font-size: 11px; font-weight: 700; color: #7dd3fc; letter-spacing: 1px; text-transform: uppercase; }
.sgp-title { font-size: 20px; font-weight: 800; color: #ffffff; margin: 3px 0 4px 0; }

.match-card {
    background: #1a1d22;
    border: 1px solid #2b3038;
    border-radius: 16px;
    padding: 18px 20px;
    margin-bottom: 12px;
}
.match-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1px solid #2a2f37;
    padding-bottom: 12px;
    margin-bottom: 4px;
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
.bar-fill-blue { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #0284c7 0%, #38bdf8 100%); }
.pct-txt { font-size: 15px; font-weight: 700; color: #ffffff; text-align: right; padding-top: 6px; }
.ev-pos { font-size: 11px; font-weight: 700; color: #4ade80; text-align: right; }
.ev-neg { font-size: 11px; font-weight: 600; color: #f87171; text-align: right; }

.chips-row { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; margin-bottom: 10px; }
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
.cat-pill {
    display: inline-block;
    background: rgba(56, 189, 248, 0.15);
    border: 1px solid #38bdf8;
    color: #bae6fd;
    font-size: 10px;
    font-weight: 700;
    padding: 1px 7px;
    border-radius: 999px;
    margin-right: 6px;
    text-transform: uppercase;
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
    "Accept-Language": "es-MX,es;q=0.9,en;q=0.8",
    "Referer": "https://www.nhl.com/",
}

NHL_TEAMS_FULL = {
    "ANA": "Anaheim Ducks", "BOS": "Boston Bruins", "BUF": "Buffalo Sabres",
    "CGY": "Calgary Flames", "CAR": "Carolina Hurricanes", "CHI": "Chicago Blackhawks",
    "COL": "Colorado Avalanche", "CBJ": "Columbus Blue Jackets", "DAL": "Dallas Stars",
    "DET": "Detroit Red Wings", "EDM": "Edmonton Oilers", "FLA": "Florida Panthers",
    "LAK": "Los Angeles Kings", "MIN": "Minnesota Wild", "MTL": "Montreal Canadiens",
    "NSH": "Nashville Predators", "NJD": "New Jersey Devils", "NYI": "New York Islanders",
    "NYR": "New York Rangers", "OTT": "Ottawa Senators", "PHI": "Philadelphia Flyers",
    "PIT": "Pittsburgh Penguins", "SJS": "San Jose Sharks", "SEA": "Seattle Kraken",
    "STL": "St. Louis Blues", "TBL": "Tampa Bay Lightning", "TOR": "Toronto Maple Leafs",
    "UTA": "Utah Hockey Club", "VAN": "Vancouver Canucks", "VGK": "Vegas Golden Knights",
    "WSH": "Washington Capitals", "WPG": "Winnipeg Jets",
}
TEAM_NAME_TO_NHL = {v: k for k, v in NHL_TEAMS_FULL.items()}
TEAM_NAME_TO_NHL["Utah Mammoth"] = "UTA"

NHL_TO_ESPN = {
    "LAK": "la", "NJD": "nj", "SJS": "sj", "TBL": "tb",
    "UTA": "utah", "WSH": "wsh", "MTL": "mtl", "CBJ": "cbj", "NSH": "nsh"
}

ESTATUS_FUERA = {"out", "injured reserve", "ir", "ltir", "long-term", "suspended", "inactive", "scratched"}

MERCADOS_PROPS_NHL = [
    "Tiros a Puerta (SOG)",
    "Puntos (1+)",
    "Asistencias (1+)",
    "Goles (Anota)",
]
MERCADOS_GOLES_DRAFTEA = [
    "Goles Totales",
    "Total Goles Equipo",
    "Ambos Anotan (Sin TE)",
    "¿Habrá Tiempo Extra?",
]
MERCADOS_RES_DRAFTEA = [
    "Money Line",
    "1x2 (Sin TE)",
    "Spread",
]
TODOS_MERCADOS_NHL = MERCADOS_PROPS_NHL + MERCADOS_GOLES_DRAFTEA + MERCADOS_RES_DRAFTEA

GRUPO_LABEL = {
    "SOG": "Tiros SOG",
    "PTS": "Puntos/Ast",
    "GOL": "Goleador",
    "TOT": "Goles Totales",
    "EQG": "Goles Equipo",
    "ESP": "Especiales (TE/BTTS)",
    "RES": "ML/Spread/1x2",
}


def get_str(val):
    if isinstance(val, dict):
        return str(val.get("default", "") or "").strip()
    return str(val or "").strip()


def norm_nhl_team(abbr):
    a = get_str(abbr).upper()
    mapa = {
        "LA": "LAK", "NJ": "NJD", "SJ": "SJS", "TB": "TBL",
        "UTAH": "UTA", "ARI": "UTA", "PHX": "UTA",
        "WAS": "WSH", "MON": "MTL", "CLB": "CBJ", "NAS": "NSH",
    }
    return mapa.get(a, a)


def short_lbl(abbr):
    inv = {"LAK": "LA", "NJD": "NJ", "SJS": "SJ", "TBL": "TB"}
    return inv.get(abbr, abbr)


def norm_name(nombre):
    s = unicodedata.normalize("NFKD", str(nombre or "")).encode("ascii", "ignore").decode("ascii")
    s = s.lower().replace(".", "").replace("'", "").replace("-", " ")
    s = re.sub(r"\b(jr|sr|ii|iii|iv)\b", "", s)
    return " ".join(s.split())


def clave_corta(nombre):
    partes = norm_name(nombre).split()
    return f"{partes[0][0]}_{partes[-1]}" if len(partes) >= 2 else norm_name(nombre)


def parse_toi_min(toi_val):
    if isinstance(toi_val, (int, float)):
        return float(toi_val) / 60.0 if toi_val > 60 else float(toi_val)
    s = str(toi_val or "0:00")
    if ":" in s:
        try:
            m, sec = s.split(":")[:2]
            return float(m) + float(sec) / 60.0
        except Exception:
            return 0.0
    return 0.0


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
        return clamp_cuota((100.0 / abs(us)) + 1.0 if us < 0 else (us / 100.0) + 1.0)
    except Exception:
        return None


def cuota_justa(prob_pct):
    return round(100.0 / max(2.0, float(prob_pct)), 2)


def momio_realista_casa(prob_pct, tipo="prop"):
    p = float(np.clip(prob_pct / 100.0, 0.05, 0.94))
    gamma = {"main": 0.93, "prop": 0.89, "alt": 0.84, "sgp": 0.82}.get(tipo, 0.89)
    return clamp_cuota(1.0 / min(0.955, p ** gamma))


def kelly_pct_bank(prob_pct, cuota_dec):
    p = float(prob_pct) / 100.0
    b = float(cuota_dec) - 1.0
    if b <= 0.02:
        return 0.0
    f = (p * b - (1.0 - p)) / b
    return round(float(np.clip(f * 0.25 * 100.0, 1.0, 5.0)), 1) if f > 0 else 0.0


def fmt_signed(val):
    return f"{val:+.1f}"


def iso_a_hora_cst(iso_str):
    if not iso_str:
        return "-"
    try:
        dt = datetime.fromisoformat(str(iso_str).replace("Z", "+00:00"))
        return (dt.replace(tzinfo=None) - timedelta(hours=6)).strftime("%I:%M %p")
    except Exception:
        return "-"


def http_get_json(url, params=None, timeout=12):
    r = requests.get(url, params=params, headers=BROWSER_HEADERS, timeout=timeout)
    r.raise_for_status()
    return r.json()


def resumen_grupos(legs):
    orden = ["SOG", "PTS", "GOL", "EQG", "TOT", "RES", "ESP"]
    presentes = [GRUPO_LABEL[g] for g in orden if any(l.get("grupo") == g for l in legs)]
    return " + ".join(presentes) if presentes else "Picks NHL"


def prob_nbinom_over(mu, var, linea):
    k = int(np.floor(float(linea)))
    mu = max(0.15, float(mu))
    if var <= mu * 1.05:
        return float(1.0 - poisson.cdf(k, mu=mu))
    p_nb = mu / var
    r_nb = (mu ** 2) / (var - mu)
    return float(1.0 - nbinom.cdf(k, r_nb, p_nb))


# --- 1. APIS NHL + RESPALDO ESPN (PARTIDOS, MOMIOS, STANDINGS, LESIONES, L10) ---
@st.cache_data(ttl=900, show_spinner=False)
def obtener_partidos_nhl(fecha_str):
    # Intento 1: NHL API oficial
    try:
        data = http_get_json(f"https://api-web.nhle.com/v1/score/{fecha_str}")
        salida = []
        for g in data.get("games", []):
            ht = norm_nhl_team((g.get("homeTeam") or {}).get("abbrev"))
            at = norm_nhl_team((g.get("awayTeam") or {}).get("abbrev"))
            if not ht or not at:
                continue
            st_g = str(g.get("gameState", "FUT")).upper()
            per_type = str((g.get("gameOutcome") or {}).get("lastPeriodType", "REG")).upper()
            salida.append({
                "home": ht, "away": at, "state": st_g,
                "terminado": st_g in ("FINAL", "OFF"),
                "en_vivo": st_g in ("LIVE", "CRIT"),
                "home_score": (g.get("homeTeam") or {}).get("score"),
                "away_score": (g.get("awayTeam") or {}).get("score"),
                "went_ot": per_type in ("OT", "SO"),
                "hora": iso_a_hora_cst(g.get("startTimeUTC", "")),
            })
        if salida:
            return salida, "NHL API (Oficial)"
    except Exception:
        pass

    # Intento 2: Respaldo ESPN
    try:
        data = http_get_json(
            "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/scoreboard",
            params={"dates": fecha_str.replace("-", "")},
        )
        salida = []
        for ev in data.get("events", []):
            comp = (ev.get("competitions") or [{}])[0]
            if not isinstance(comp, dict):
                continue
            ht, at, hs, as_ = "", "", None, None
            for c in comp.get("competitors") or []:
                ab = norm_nhl_team((c.get("team") or {}).get("abbreviation", ""))
                sc_raw = c.get("score")
                sc_val = int(sc_raw) if (sc_raw is not None and str(sc_raw).isdigit()) else None
                if c.get("homeAway") == "home":
                    ht, hs = ab, sc_val
                elif c.get("homeAway") == "away":
                    at, as_ = ab, sc_val
            if not ht or not at:
                continue
            st_obj = ev.get("status") or {}
            st_type = st_obj.get("type") or {}
            st_state = str(st_type.get("state", "pre")).lower()
            sdet = str(st_type.get("shortDetail", "")).upper()
            per = int(st_obj.get("period", 0) or 0)
            term = (st_state == "post")
            salida.append({
                "home": ht, "away": at,
                "state": "FINAL" if term else ("LIVE" if st_state == "in" else "FUT"),
                "terminado": term, "en_vivo": (st_state == "in"),
                "home_score": hs, "away_score": as_,
                "went_ot": term and (per > 3 or "OT" in sdet or "SO" in sdet),
                "hora": iso_a_hora_cst(ev.get("date", "")),
            })
        return salida, "ESPN NHL"
    except Exception:
        return [], "Sin datos"


@st.cache_data(ttl=1200, show_spinner=False)
def obtener_momios_espn_nhl(fecha_str):
    momios = {}
    try:
        data = http_get_json(
            "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/scoreboard",
            params={"dates": fecha_str.replace("-", "")},
        )
        for ev in data.get("events", []):
            comp = (ev.get("competitions") or [{}])[0]
            if not isinstance(comp, dict):
                continue
            ht, at = "", ""
            for c in comp.get("competitors") or []:
                ab = norm_nhl_team((c.get("team") or {}).get("abbreviation", ""))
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
            prov = od.get("provider") if isinstance(od.get("provider"), dict) else {}
            momios[(at, ht)] = {
                "home_ml": americano_a_dec(h_od.get("moneyLine")),
                "away_ml": americano_a_dec(a_od.get("moneyLine")),
                "over_under": float(od["overUnder"]) if od.get("overUnder") is not None else None,
                "over_odds": americano_a_dec(od.get("overOdds")),
                "under_odds": americano_a_dec(od.get("underOdds")),
                "fuente": prov.get("name", "ESPN"),
            }
    except Exception:
        pass
    return momios


def _extraer_entries_espn(nodo, salida):
    if isinstance(nodo, dict):
        if "standings" in nodo and isinstance(nodo["standings"], dict):
            salida.extend(nodo["standings"].get("entries", []))
        for ch in nodo.get("children", []):
            _extraer_entries_espn(ch, salida)


@st.cache_data(ttl=3600, show_spinner=False)
def obtener_standings_nhl(fecha_ayer_str, es_hoy_o_fut):
    url = "https://api-web.nhle.com/v1/standings/now" if es_hoy_o_fut else f"https://api-web.nhle.com/v1/standings/{fecha_ayer_str}"
    try:
        data = http_get_json(url).get("standings", [])
        eqs = {}
        for row in data:
            ab = norm_nhl_team(row.get("teamAbbrev"))
            if not ab:
                continue
            gp = max(1, int(row.get("gamesPlayed", 1) or 1))
            eqs[ab] = {
                "gf_pg": float(row.get("goalFor", 0) or 0) / gp,
                "ga_pg": float(row.get("goalAgainst", 0) or 0) / gp,
            }
        if eqs:
            return eqs
    except Exception:
        pass

    try:
        data = http_get_json("https://site.api.espn.com/apis/v2/sports/hockey/nhl/standings")
        entries, eqs = [], {}
        _extraer_entries_espn(data, entries)
        for ent in entries:
            ab = norm_nhl_team((ent.get("team") or {}).get("abbreviation", ""))
            if not ab:
                continue
            smap = {s.get("name"): s.get("value") for s in ent.get("stats", []) if isinstance(s, dict) and s.get("name")}
            gp = max(1.0, float(smap.get("gamesPlayed") or 1.0))
            gf = float(smap.get("pointsFor") or smap.get("goalsFor") or (3.0 * gp))
            ga = float(smap.get("pointsAgainst") or smap.get("goalsAgainst") or (3.0 * gp))
            eqs[ab] = {"gf_pg": gf / gp, "ga_pg": ga / gp}
        return eqs
    except Exception:
        return {}


@st.cache_data(ttl=1800, show_spinner=False)
def obtener_lesionados_nhl():
    por_eq, por_nom = {}, {}
    try:
        data = http_get_json("https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/injuries", timeout=15)
        for tblk in data.get("injuries", []):
            t_ab = norm_nhl_team(TEAM_NAME_TO_NHL.get(tblk.get("displayName", ""), ""))
            for item in tblk.get("injuries", []):
                ath = item.get("athlete") if isinstance(item.get("athlete"), dict) else {}
                nom = ath.get("displayName") or ath.get("fullName") or ""
                if not nom:
                    continue
                eq = norm_nhl_team((ath.get("team") or {}).get("abbreviation", "")) or t_ab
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


def _fetch_l10_equipo(team_abbr, fecha_limite):
    try:
        data = http_get_json(f"https://api-web.nhle.com/v1/club-schedule-season/{team_abbr}/now", timeout=10)
        juegos = []
        for g in data.get("games", []):
            if int(g.get("gameType", 2) or 2) != 2:
                continue
            if str(g.get("gameState", "")).upper() not in ("FINAL", "OFF"):
                continue
            gdate = str(g.get("gameDate", ""))[:10]
            if not gdate or gdate >= fecha_limite:
                continue
            ht = norm_nhl_team((g.get("homeTeam") or {}).get("abbrev"))
            at = norm_nhl_team((g.get("awayTeam") or {}).get("abbrev"))
            hs = (g.get("homeTeam") or {}).get("score")
            as_ = (g.get("awayTeam") or {}).get("score")
            if hs is None or as_ is None:
                continue
            es_home = (ht == team_abbr)
            gf = int(hs) if es_home else int(as_)
            ga = int(as_) if es_home else int(hs)
            rival = at if es_home else ht
            per_t = str((g.get("gameOutcome") or {}).get("lastPeriodType", "REG")).upper()
            juegos.append({
                "date": gdate, "es_home": es_home,
                "rival_txt": f"vs {short_lbl(rival)}" if es_home else f"@ {short_lbl(rival)}",
                "gf": gf, "ga": ga, "dif": gf - ga, "tot": gf + ga,
                "gano": gf > ga, "went_ot": per_t in ("OT", "SO"),
            })
        juegos.sort(key=lambda x: x["date"], reverse=True)
        if juegos:
            return team_abbr, juegos[:10]
    except Exception:
        pass

    try:
        espn_ab = NHL_TO_ESPN.get(team_abbr, team_abbr.lower())
        data = http_get_json(f"https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/teams/{espn_ab}/schedule", timeout=10)
        juegos = []
        for ev in data.get("events", []):
            comp = (ev.get("competitions") or [{}])[0]
            st_type = (comp.get("status") or {}).get("type") or {}
            if not st_type.get("completed"):
                continue
            gdate = str(ev.get("date", ""))[:10]
            if not gdate or gdate >= fecha_limite:
                continue
            ht, at, hs, as_ = "", "", None, None
            for c in comp.get("competitors") or []:
                ab = norm_nhl_team((c.get("team") or {}).get("abbreviation", ""))
                sc = c.get("score")
                sc_v = sc.get("value") if isinstance(sc, dict) else sc
                if sc_v is None:
                    continue
                if c.get("homeAway") == "home":
                    ht, hs = ab, int(float(sc_v))
                elif c.get("homeAway") == "away":
                    at, as_ = ab, int(float(sc_v))
            if hs is None or as_ is None:
                continue
            es_home = (ht == team_abbr)
            gf = hs if es_home else as_
            ga = as_ if es_home else hs
            rival = at if es_home else ht
            sdet = str(st_type.get("shortDetail", "")).upper()
            juegos.append({
                "date": gdate, "es_home": es_home,
                "rival_txt": f"vs {short_lbl(rival)}" if es_home else f"@ {short_lbl(rival)}",
                "gf": gf, "ga": ga, "dif": gf - ga, "tot": gf + ga,
                "gano": gf > ga, "went_ot": ("OT" in sdet or "SO" in sdet),
            })
        juegos.sort(key=lambda x: x["date"], reverse=True)
        return team_abbr, juegos[:10]
    except Exception:
        return team_abbr, []


@st.cache_data(ttl=1800, show_spinner="Descargando los últimos 10 partidos reales de cada equipo...")
def cargar_l10_equipos(equipos_tuple, fecha_str):
    res = {}
    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(_fetch_l10_equipo, eq, fecha_str) for eq in equipos_tuple]
        for f in as_completed(futs):
            eq, logs = f.result()
            res[eq] = logs
    return res


# --- 2. PROPS DE JUGADORES NHL (SOG, PUNTOS, ASISTENCIAS, GOLES CON LIGHTGBM) ---
def _fetch_club_skaters(team_abbr, max_jug):
    try:
        data = http_get_json(f"https://api-web.nhle.com/v1/club-stats/{team_abbr}/now", timeout=9)
        skaters = data.get("skaters", [])
        validos = [s for s in skaters if int(s.get("gamesPlayed", 0) or 0) >= 4]
        top_shots = sorted(validos, key=lambda x: float(x.get("shots", 0) or 0) / max(1, int(x.get("gamesPlayed", 1))), reverse=True)[:4]
        top_pts = sorted(validos, key=lambda x: float(x.get("points", 0) or 0) / max(1, int(x.get("gamesPlayed", 1))), reverse=True)[:4]
        unicos = {}
        for p in top_shots + top_pts:
            pid = p.get("playerId")
            if pid and pid not in unicos:
                nom = f"{get_str(p.get('firstName'))} {get_str(p.get('lastName'))}".strip()
                unicos[pid] = {
                    "player_id": int(pid), "nombre": nom,
                    "team": team_abbr, "pos": get_str(p.get("positionCode")),
                }
            if len(unicos) >= max_jug:
                break
        return team_abbr, list(unicos.values())
    except Exception:
        return team_abbr, []


def _fetch_player_gamelog(meta):
    try:
        data = http_get_json(f"https://api-web.nhle.com/v1/player/{meta['player_id']}/game-log/now", timeout=9)
        return meta, data.get("gameLog", [])
    except Exception:
        return meta, []


@st.cache_data(ttl=3600, show_spinner="Entrenando IA NHL para Props de Jugadores (SOG / Puntos / Asist / Goles)...")
def generar_props_nhl_dia(equipos_tuple, fecha_str, es_alta_prob, ctx_por_equipo, standings_ga, liga_gf):
    max_jug = 5 if len(equipos_tuple) >= 16 else 6
    jug_meta = []
    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(_fetch_club_skaters, eq, max_jug) for eq in equipos_tuple]
        for f in as_completed(futs):
            _, lst = f.result()
            jug_meta.extend(lst)

    if not jug_meta:
        return {}

    logs_jug = []
    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(_fetch_player_gamelog, m) for m in jug_meta]
        for f in as_completed(futs):
            meta, gl = f.result()
            if gl:
                logs_jug.append((meta, gl))

    filas_train, filas_pred = [], []
    reales_fecha = {}

    for meta, gl in logs_jug:
        pid, eq = meta["player_id"], meta["team"]
        if eq not in ctx_por_equipo:
            continue

        for gi in gl:
            if str(gi.get("gameDate", ""))[:10] == fecha_str:
                reales_fecha[pid] = {
                    "shots": int(gi.get("shots", 0) or 0),
                    "points": int(gi.get("points", 0) or 0),
                    "assists": int(gi.get("assists", 0) or 0),
                    "goals": int(gi.get("goals", 0) or 0),
                }
                break

        prev = [gi for gi in gl if str(gi.get("gameDate", ""))[:10] < fecha_str]
        prev.sort(key=lambda x: str(x.get("gameDate", "")))
        if len(prev) < 5:
            continue

        es_def = 1 if meta["pos"] == "D" else 0
        hrows = []
        for gi in prev:
            opp_g = norm_nhl_team(gi.get("opponentAbbrev"))
            hrows.append({
                "shots": float(gi.get("shots", 0) or 0),
                "points": float(gi.get("points", 0) or 0),
                "assists": float(gi.get("assists", 0) or 0),
                "goals": float(gi.get("goals", 0) or 0),
                "pp_pts": float(gi.get("powerPlayPoints", 0) or 0),
                "toi": parse_toi_min(gi.get("toi")),
                "is_home": 1 if str(gi.get("homeRoadFlag", "")).upper() == "H" else 0,
                "opp_ga": standings_ga.get(opp_g, liga_gf),
            })
        hdf = pd.DataFrame(hrows)

        for k in range(5, len(hdf)):
            w5 = hdf.iloc[k - 5:k]
            w10 = hdf.iloc[max(0, k - 10):k]
            cur = hdf.iloc[k]
            filas_train.append({
                "sog_L5": w5["shots"].mean(), "sog_L10": w10["shots"].mean(), "sog_std": float(w10["shots"].std() or 1.0),
                "pts_L5": w5["points"].mean(), "pts_L10": w10["points"].mean(),
                "ast_L5": w5["assists"].mean(), "ast_L10": w10["assists"].mean(),
                "gol_L5": w5["goals"].mean(), "gol_L10": w10["goals"].mean(),
                "pp_L10": w10["pp_pts"].mean(), "toi_L5": w5["toi"].mean(),
                "is_home": cur["is_home"], "opp_ga": cur["opp_ga"], "es_def": es_def,
                "y_shots": cur["shots"], "y_points": cur["points"],
                "y_assists": cur["assists"], "y_goals": cur["goals"],
            })

        w5, w10 = hdf.tail(5), hdf.tail(10)
        if w5["toi"].mean() < 13.0:
            continue
        ctx = ctx_por_equipo[eq]
        filas_pred.append({
            "pid": pid, "Jugador": meta["nombre"], "Equipo": eq, "Pos": meta["pos"],
            "sog_L5": w5["shots"].mean(), "sog_L10": w10["shots"].mean(), "sog_std": float(w10["shots"].std() or 1.0),
            "pts_L5": w5["points"].mean(), "pts_L10": w10["points"].mean(),
            "ast_L5": w5["assists"].mean(), "ast_L10": w10["assists"].mean(),
            "gol_L5": w5["goals"].mean(), "gol_L10": w10["goals"].mean(),
            "pp_L10": w10["pp_pts"].mean(), "toi_L5": w5["toi"].mean(),
            "is_home": ctx["is_home"], "opp_ga": ctx["opp_ga"], "es_def": es_def,
            "sog_vals": w10["shots"].tolist(), "pts_vals": w10["points"].tolist(),
            "ast_vals": w10["assists"].tolist(), "gol_vals": w10["goals"].tolist(),
            "ctx": ctx,
        })

    if not filas_pred:
        return {}

    pred_df = pd.DataFrame(filas_pred)
    train_df = pd.DataFrame(filas_train)
    feats = [
        "sog_L5", "sog_L10", "sog_std", "pts_L5", "pts_L10",
        "ast_L5", "ast_L10", "gol_L5", "gol_L10",
        "pp_L10", "toi_L5", "is_home", "opp_ga", "es_def",
    ]
    usa_lgb = len(train_df) >= 70
    params_p = dict(objective="poisson", n_estimators=120, learning_rate=0.04, max_depth=3, min_child_samples=18, random_state=42, verbose=-1)
    modelos = {}
    if usa_lgb:
        for ycol in ["y_shots", "y_points", "y_assists", "y_goals"]:
            modelos[ycol] = lgb.LGBMRegressor(**params_p).fit(train_df[feats], np.maximum(train_df[ycol], 0))

    props_por_eq = {}
    for idx_p, r in pred_df.iterrows():
        ctx = r["ctx"]
        adj_b2b = 0.95 if ctx["b2b"] == 1 else 1.0
        adj_opp = float(np.clip(ctx["opp_ga"] / max(2.2, liga_gf), 0.88, 1.14))

        if usa_lgb:
            X_r = pred_df.loc[[idx_p], feats]
            mu_sog = float(0.65 * modelos["y_shots"].predict(X_r)[0] + 0.35 * r["sog_L10"]) * adj_b2b
            mu_pts = float(0.60 * modelos["y_points"].predict(X_r)[0] + 0.40 * r["pts_L10"]) * adj_b2b
            mu_ast = float(0.60 * modelos["y_assists"].predict(X_r)[0] + 0.40 * r["ast_L10"]) * adj_b2b
            mu_gol = float(0.60 * modelos["y_goals"].predict(X_r)[0] + 0.40 * r["gol_L10"]) * adj_b2b
        else:
            mu_sog = (0.55 * r["sog_L5"] + 0.45 * r["sog_L10"]) * adj_opp * adj_b2b
            mu_pts = (0.55 * r["pts_L5"] + 0.45 * r["pts_L10"]) * adj_opp * adj_b2b
            mu_ast = (0.55 * r["ast_L5"] + 0.45 * r["ast_L10"]) * adj_opp * adj_b2b
            mu_gol = (0.55 * r["gol_L5"] + 0.45 * r["gol_L10"]) * adj_opp * adj_b2b

        def eval_jug(stat_key, umbral):
            if not ctx["terminado"]:
                return None, ""
            st_r = reales_fecha.get(int(r["pid"]))
            if st_r is None:
                return "⚪ DNP", ""
            v = int(st_r.get(stat_key, 0))
            return ("✅ GANADA" if v > umbral else "❌ PERDIDA"), f" ({v})"

        eq_sh = short_lbl(r["Equipo"])

        # 1) TIROS A PUERTA (SOG)
        var_sog = max(mu_sog * 1.12, 0.5 * (r["sog_std"] ** 2) + 0.5 * mu_sog)
        if es_alta_prob:
            lin_sog = 2.5 if mu_sog >= 3.85 else 1.5
        else:
            lin_sog = 3.5 if mu_sog >= 3.65 else (2.5 if mu_sog >= 2.55 else 1.5)
        p_sog = round(float(np.clip(prob_nbinom_over(mu_sog, var_sog, lin_sog) * 100.0, 5.0, 91.0)), 1)
        h_sog = sum(v > lin_sog for v in r["sog_vals"])
        t_sog = len(r["sog_vals"])
        hr_sog = h_sog / max(1, t_sog)
        if p_sog >= (64.0 if es_alta_prob else 56.0) and hr_sog >= (0.60 if es_alta_prob else 0.50):
            er, vr = eval_jug("shots", lin_sog)
            props_por_eq.setdefault(r["Equipo"], []).append({
                "mercado": "Tiros a Puerta (SOG)", "grupo": "SOG",
                "jugador": r["Jugador"], "equipo": r["Equipo"],
                "label": f"{r['Jugador']} ({eq_sh}) · Over {lin_sog} SOG",
                "sub": f"Proy IA: {mu_sog:.2f} SOG · Hit L{t_sog}: {h_sog}/{t_sog} · TOI: {r['toi_L5']:.1f}m",
                "prob": p_sog, "cuota_est": momio_realista_casa(p_sog, "alt" if es_alta_prob else "prop"),
                "score": round(p_sog + hr_sog * 14.0 + (2.0 if r["toi_L5"] >= 18 else 0.0) - (3.0 if ctx["b2b"] else 0.0), 1),
                "apto_parlay": True, "est_real": er, "val_real_txt": vr, "es_equipo": False,
            })

        # 2) PUNTOS (1+ o 2+)
        lin_pts = 1.5 if ((not es_alta_prob) and mu_pts >= 1.55) else 0.5
        p_pts = round(float(np.clip((1.0 - poisson.cdf(int(np.floor(lin_pts)), mu=max(0.1, mu_pts))) * 100.0, 5.0, 88.0)), 1)
        h_pts = sum(v > lin_pts for v in r["pts_vals"])
        t_pts = len(r["pts_vals"])
        hr_pts = h_pts / max(1, t_pts)
        if p_pts >= (60.0 if es_alta_prob else 55.0) and hr_pts >= 0.50:
            er, vr = eval_jug("points", lin_pts)
            props_por_eq.setdefault(r["Equipo"], []).append({
                "mercado": "Puntos (1+)", "grupo": "PTS",
                "jugador": r["Jugador"], "equipo": r["Equipo"],
                "label": f"{r['Jugador']} ({eq_sh}) · Over {lin_pts} Pts",
                "sub": f"Proy IA: {mu_pts:.2f} pts · Hit L{t_pts}: {h_pts}/{t_pts} · TOI: {r['toi_L5']:.1f}m",
                "prob": p_pts, "cuota_est": momio_realista_casa(p_pts, "prop"),
                "score": round(p_pts + hr_pts * 12.0 + (2.0 if r["pp_L10"] >= 0.35 else 0.0) - (3.0 if ctx["b2b"] else 0.0), 1),
                "apto_parlay": True, "est_real": er, "val_real_txt": vr, "es_equipo": False,
            })

        # 3) ASISTENCIAS (1+)
        p_ast = round(float(np.clip((1.0 - poisson.cdf(0, mu=max(0.08, mu_ast))) * 100.0, 5.0, 82.0)), 1)
        h_ast = sum(v >= 1 for v in r["ast_vals"])
        t_ast = len(r["ast_vals"])
        hr_ast = h_ast / max(1, t_ast)
        if p_ast >= (54.0 if es_alta_prob else 47.0) and hr_ast >= 0.45:
            er, vr = eval_jug("assists", 0.5)
            props_por_eq.setdefault(r["Equipo"], []).append({
                "mercado": "Asistencias (1+)", "grupo": "PTS",
                "jugador": r["Jugador"], "equipo": r["Equipo"],
                "label": f"{r['Jugador']} ({eq_sh}) · Over 0.5 Ast",
                "sub": f"Proy IA: {mu_ast:.2f} ast · Hit L{t_ast}: {h_ast}/{t_ast} · TOI: {r['toi_L5']:.1f}m",
                "prob": p_ast, "cuota_est": momio_realista_casa(p_ast, "prop"),
                "score": round(p_ast + hr_ast * 10.0 - (3.0 if ctx["b2b"] else 0.0), 1),
                "apto_parlay": True, "est_real": er, "val_real_txt": vr, "es_equipo": False,
            })

        # 4) GOLES (ANOTA) - Solo apto para parlay automático si es goleador élite encendido
        p_gol = round(float(np.clip((1.0 - poisson.cdf(0, mu=max(0.05, mu_gol))) * 100.0, 5.0, 72.0)), 1)
        h_gol = sum(v >= 1 for v in r["gol_vals"])
        t_gol = len(r["gol_vals"])
        hr_gol = h_gol / max(1, t_gol)
        if p_gol >= 36.0 and hr_gol >= 0.30:
            er, vr = eval_jug("goals", 0.5)
            gol_elite = (p_gol >= 48.0 and hr_gol >= 0.45 and r["sog_L5"] >= 3.0)
            props_por_eq.setdefault(r["Equipo"], []).append({
                "mercado": "Goles (Anota)", "grupo": "GOL",
                "jugador": r["Jugador"], "equipo": r["Equipo"],
                "label": f"{r['Jugador']} ({eq_sh}) · Anota Gol (0.5+)",
                "sub": f"Proy IA: {mu_gol:.2f} gol · Hit L{t_gol}: {h_gol}/{t_gol} · SOG L5: {r['sog_L5']:.1f}",
                "prob": p_gol, "cuota_est": momio_realista_casa(p_gol, "prop"),
                "score": round(p_gol + hr_gol * 10.0, 1),
                "apto_parlay": gol_elite, "est_real": er, "val_real_txt": vr, "es_equipo": False,
            })

    return props_por_eq


# --- 3. MATRIZ EXACTA NHL (60 MIN + OT/SO) Y LIBRETA L10 ---
def construir_matriz_nhl(lam_h_reg, lam_a_reg):
    max_g = 12
    g = np.arange(max_g + 1)
    mat_reg = np.outer(poisson.pmf(g, max(0.6, lam_h_reg)), poisson.pmf(g, max(0.6, lam_a_reg)))
    for k in range(max_g + 1):
        mat_reg[k, k] *= 1.46
    mat_reg /= mat_reg.sum()

    p_ot_h = float(np.clip(0.515 + 0.04 * (lam_h_reg - lam_a_reg), 0.44, 0.59))
    dist = []  # (hf, af, reg_h, reg_a, went_ot, p)
    for h in range(max_g + 1):
        for a in range(max_g + 1):
            p = float(mat_reg[h, a])
            if h != a:
                dist.append((h, a, h, a, False, p))
            else:
                dist.append((h + 1, a, h, a, True, p * p_ot_h))
                dist.append((h, a + 1, h, a, True, p * (1.0 - p_ot_h)))

    def p_evt(fn):
        return round(float(np.clip(sum(p for hf, af, rh, ra, ot, p in dist if fn(hf, af, rh, ra, ot)) * 100.0, 3.0, 95.0)), 1)

    exp_h = sum(hf * p for hf, af, rh, ra, ot, p in dist)
    exp_a = sum(af * p for hf, af, rh, ra, ot, p in dist)
    return {"dist": dist, "p_evt": p_evt, "exp_h": exp_h, "exp_a": exp_a, "exp_tot": exp_h + exp_a}


def analizar_libreta_nhl(logs, linea_tot):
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
    gf_sum = sum(x["gf"] for x in logs)
    ga_sum = sum(x["ga"] for x in logs)
    return {
        "n": n, "wins": wins, "losses": n - wins,
        "racha_tipo": "G" if prim else "P", "racha_len": racha,
        "home_w": sum(1 for x in hg if x["gano"]), "home_n": len(hg),
        "away_w": sum(1 for x in ag if x["gano"]), "away_n": len(ag),
        "over_cnt": sum(1 for x in logs if x["tot"] > linea_tot),
        "anoto_3m": sum(1 for x in logs if x["gf"] >= 3),
        "anoto_4m": sum(1 for x in logs if x["gf"] >= 4),
        "perm_2m": sum(1 for x in logs if x["ga"] <= 2),
        "gano_2m": sum(1 for x in logs if x["dif"] >= 2),
        "ot_cnt": sum(1 for x in logs if x["went_ot"]),
        "btts_cnt": sum(1 for x in logs if x["gf"] >= 1 and x["ga"] >= 1),
        "gf_sum": gf_sum, "ga_sum": ga_sum, "dif_sum": gf_sum - ga_sum, "tot_sum": gf_sum + ga_sum,
        "gf_avg": gf_sum / n, "ga_avg": ga_sum / n, "dif_avg": (gf_sum - ga_sum) / n,
        "tot_avg": (gf_sum + ga_sum) / n,
        "gf_l3": sum(x["gf"] for x in logs[:3]) / min(3, n),
    }


def render_libreta_nhl_html(ht, at, logs_eq, eq_sel, es_h_sel, linea_tot, patrones):
    st_eq = analizar_libreta_nhl(logs_eq, linea_tot)
    if not st_eq:
        return "<div class='libreta-card'>Sin historial reciente disponible.</div>"
    n = st_eq["n"]
    pat_html = "".join(f"<div style='margin:2px 0;'>{p}</div>" for p in patrones) if patrones else "<div style='color:#c7bfb3;'>Partido parejo sin tendencia extrema dominante.</div>"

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

    bullets.append(f"{st_eq['over_cnt']} de {n} pasaron de {linea_tot:.1f} goles (fue a Tiempo Extra en {st_eq['ot_cnt']}/{n}).")
    if st_eq["anoto_4m"] >= 5:
        bullets.append(f"<span class='hl-green'>Anotó 4 o más goles en {st_eq['anoto_4m']} de {n}</span>.")
    elif st_eq["anoto_3m"] >= 6:
        bullets.append(f"<span class='hl-green'>Anotó 3 o más goles en {st_eq['anoto_3m']} de {n}</span>.")
    if st_eq["perm_2m"] >= 5:
        bullets.append(f"<span class='hl-green'>Permitió 2 goles o menos en {st_eq['perm_2m']} de {n}</span>.")
    if st_eq["gano_2m"] >= 4:
        bullets.append(f"<span class='hl-green'>Ganó por 2 o más en {st_eq['gano_2m']} de {n}</span>.")

    dl3 = st_eq["gf_l3"] - st_eq["gf_avg"]
    if dl3 >= 0.5:
        bullets.append(f"Ofensiva <span class='hl-yellow'>en alza</span>: {st_eq['gf_l3']:.1f} goles en los últimos 3 contra {st_eq['gf_avg']:.1f} de promedio.")
    elif dl3 <= -0.5:
        bullets.append(f"Ofensiva <span class='hl-pink'>a la baja</span>: {st_eq['gf_l3']:.1f} goles en los últimos 3 contra {st_eq['gf_avg']:.1f} de promedio.")
    bullets.append(f"Promedio: anota <b>{st_eq['gf_avg']:.1f}</b> y permite <b>{st_eq['ga_avg']:.1f}</b>.")

    rows_html = []
    for i, g in enumerate(logs_eq):
        jl = "Último" if i == 0 else f"Hace {i + 1}"
        rb = "<span class='badge-g'>G</span>" if g["gano"] else "<span class='badge-p'>P</span>"
        dc = f"<span class='badge-y'>{g['dif']:+d}</span>" if abs(g["dif"]) == 1 else f"{g['dif']:+d}"
        tc = f"<span class='badge-y'>{g['tot']}</span>" if g["tot"] > linea_tot else f"{g['tot']}"
        ot_s = " <span style='font-size:10px;color:#fbbf24;'>TE</span>" if g["went_ot"] else ""
        rows_html.append(f"<tr><td>{jl}</td><td>{g['rival_txt']}</td><td>{rb}</td><td>{g['gf']}-{g['ga']}{ot_s}</td><td>{dc}</td><td>{tc}</td></tr>")

    rol_txt = "Local" if es_h_sel else "Visita"
    return (
        f"<div class='libreta-card'>"
        f"<div class='lib-title'>📒 Libreta · {short_lbl(ht)} vs {short_lbl(at)}</div>"
        f"<div class='lib-sub'>Últimos {n} partidos reales. Línea de total usada: {linea_tot:.1f} goles.</div>"
        f"<div class='lib-repeat'><div class='lib-repeat-hdr'>Lo que se repite en este partido</div>{pat_html}</div>"
        f"<div class='lib-team-hdr'><div class='lib-avatar'>{short_lbl(eq_sel)}</div>"
        f"<div><div class='lib-team-name'>{NHL_TEAMS_FULL.get(eq_sel, eq_sel)}</div>"
        f"<div class='lib-sub' style='margin:0;'>{rol_txt} · últimos {n} partidos</div></div></div>"
        + "".join(f"<div class='lib-bullet'>✎ {b}</div>" for b in bullets)
        + f"<div class='lib-legend'><span class='hl-yellow'>amarillo</span> = patrón / pasa la línea / partido cerrado (1 gol) &nbsp; "
        f"<span class='hl-green'>verde</span> = racha ganadora &nbsp; <span class='hl-pink'>rosa</span> = racha perdedora</div>"
        f"<table class='lib-table'><thead><tr><th>Juego</th><th>Rival</th><th>Res.</th><th>Marcador</th><th>Dif.</th><th>Total</th></tr></thead>"
        f"<tbody>{''.join(rows_html)}"
        f"<tr class='lib-foot-row'><td colspan='3'>SUMA {n} juegos</td><td>{st_eq['gf_sum']}-{st_eq['ga_sum']}</td><td>{st_eq['dif_sum']:+d}</td><td>{st_eq['tot_sum']}</td></tr>"
        f"<tr><td colspan='3' style='color:#c7bfb3;'>Promedio por juego</td><td>{st_eq['gf_avg']:.1f}-{st_eq['ga_avg']:.1f}</td><td>{st_eq['dif_avg']:+.1f}</td><td>{st_eq['tot_avg']:.1f}</td></tr>"
        f"</tbody></table><div class='lib-note'>Marcadores oficiales reales anteriores a la fecha seleccionada.</div></div>"
    )


# --- 4. ARMADORES INTELIGENTES NHL (COMBINADO + SGP SIN FORZAR ESPECIALES) ---
def armar_sgp_nhl(candidatos_juego, num_patas, mercados_permitidos):
    """
    Arma el Same-Game Parlay de UN partido concreto:
    - No repite el mismo jugador dos veces.
    - No mezcla ML, 1x2 y Spread juntos (máximo 1 del grupo RES).
    - No mezcla Over y Under del mismo Total de Goles.
    - Los mercados Especiales (Tiempo Extra / Ambos Anotan) y Goleador solo entran
      si pasaron el filtro élite (apto_parlay=True) y compiten por mérito real.
    """
    pool = [c for c in candidatos_juego if c["mercado"] in mercados_permitidos and c.get("apto_parlay", True)]
    if not pool:
        return []
    pool.sort(key=lambda x: x["score"], reverse=True)

    elegidas = []
    jugadores_usados = set()
    mercados_usados = set()
    grupos_usados = set()
    tiene_res = False
    tiene_tot = False
    equipos_gol_usados = set()

    for pasada in (1, 2, 3):
        for idx_p, c in enumerate(pool):
            if len(elegidas) >= num_patas:
                break
            if c in elegidas:
                continue
            jug_id = c.get("jugador", "")
            if jug_id and jug_id in jugadores_usados:
                continue
            if c["grupo"] == "RES" and tiene_res:
                continue
            if c["grupo"] == "TOT" and tiene_tot:
                continue
            if c["grupo"] == "EQG" and c.get("equipo_obj") in equipos_gol_usados:
                continue
            if c["mercado"] in ("¿Habrá Tiempo Extra?", "Ambos Anotan (Sin TE)") and c["mercado"] in mercados_usados:
                continue

            if pasada == 1:
                if c["grupo"] in ("ESP", "GOL"):
                    if idx_p >= num_patas or c["grupo"] in grupos_usados:
                        continue
                elif c["grupo"] in grupos_usados:
                    continue
            elif pasada == 2:
                if c["mercado"] in mercados_usados:
                    continue

            elegidas.append(c)
            if jug_id:
                jugadores_usados.add(jug_id)
            mercados_usados.add(c["mercado"])
            grupos_usados.add(c["grupo"])
            if c["grupo"] == "RES":
                tiene_res = True
            if c["grupo"] == "TOT":
                tiene_tot = True
            if c["grupo"] == "EQG":
                equipos_gol_usados.add(c.get("equipo_obj"))

    return elegidas


def armar_parlay_combinado_nhl(bolsa_global, num_patas, mercados_permitidos):
    """Arma el Parlay Combinado de puro NHL (1 pata por partido distinto)."""
    pool = [c for c in bolsa_global if c["mercado"] in mercados_permitidos and c.get("apto_parlay", True)]
    if not pool:
        return []
    pool.sort(key=lambda x: x["score"], reverse=True)

    elegidas = []
    juegos_usados = set()
    jugadores_usados = set()
    mercados_cnt = {}

    for pasada in (1, 2):
        for c in pool:
            if len(elegidas) >= num_patas:
                break
            if c["gkey"] in juegos_usados:
                continue
            jug_id = c.get("jugador", "")
            if jug_id and jug_id in jugadores_usados:
                continue
            if pasada == 1 and mercados_cnt.get(c["mercado"], 0) >= 1:
                continue

            elegidas.append(c)
            juegos_usados.add(c["gkey"])
            if jug_id:
                jugadores_usados.add(jug_id)
            mercados_cnt[c["mercado"]] = mercados_cnt.get(c["mercado"], 0) + 1

    return elegidas


def calcular_prob_sgp_nhl(sgp_legs, mat):
    """
    Calcula probabilidad conjunta exacta en la matriz OT/SO para todas las patas de equipo/goles
    y la combina con las patas de jugador (SOG / Puntos / Asistencias / Goles).
    """
    equipo_fns = [lg["fn_mat"] for lg in sgp_legs if lg.get("es_equipo") and lg.get("fn_mat") is not None]
    prob_eq = 1.0
    if equipo_fns:
        p_mat = sum(p for hf, af, rh, ra, ot, p in mat["dist"] if all(f(hf, af, rh, ra, ot) for f in equipo_fns))
        prob_eq = float(np.clip(p_mat, 0.03, 0.96))

    prob_jug = 1.0
    for lg in sgp_legs:
        if not lg.get("es_equipo"):
            prob_jug *= (lg["prob"] / 100.0)

    return round(float(np.clip(prob_eq * prob_jug * 100.0, 3.0, 92.0)), 1)


# ==========================================================
# INTERFAZ PRINCIPAL NHL
# ==========================================================
if "nhl_boleto" not in st.session_state:
    st.session_state["nhl_boleto"] = []

hoy_mx = (datetime.utcnow() - timedelta(hours=6)).date()

# Si hoy no hay juegos de NHL, busca automáticamente mañana o ayer
fecha_default = hoy_mx
aviso_salto = None
j_check, _ = obtener_partidos_nhl(hoy_mx.strftime("%Y-%m-%d"))
if not j_check:
    for d_off in (1, -1, 2):
        cand = hoy_mx + timedelta(days=d_off)
        jc, _ = obtener_partidos_nhl(cand.strftime("%Y-%m-%d"))
        if jc:
            fecha_default = cand
            aviso_salto = f"Hoy ({hoy_mx.strftime('%Y-%m-%d')}) no hay partidos NHL; se cargó la jornada más cercana ({cand.strftime('%Y-%m-%d')})."
            break

with st.sidebar:
    st.header("Configuración NHL")
    fecha_sel = st.date_input(
        "Jornada (Hoy, Mañana o Pasada)",
        value=fecha_default,
        min_value=hoy_mx - timedelta(days=45),
        max_value=hoy_mx + timedelta(days=3),
    )
    fecha_str = fecha_sel.strftime("%Y-%m-%d")
    es_pasada = (fecha_sel < hoy_mx)

    modo_pick = st.radio(
        "Rango de líneas",
        ["Alta Probabilidad (Altas alcanzables)", "Normal de Casa (Líneas estándar)"],
        index=0,
    )
    es_alta_prob = modo_pick.startswith("Alta Probabilidad")

    st.divider()
    st.header("Armado de Parlays")
    enfoque_parlay = st.radio(
        "Mercados para armar Parlays",
        [
            "Mixto Inteligente (Props SOG/Pts + Goles Draftea)",
            "Puros Props de Jugadores (SOG / Pts / Ast / Gol)",
            "Solo Mercados Draftea (ML / 1x2 / Spread / Goles / TE)",
        ],
        index=0,
        help="Tiempo Extra: NO, Ambos Anotan y Anota Gol solo entran automáticamente cuando cumplen filtros élite."
    )
    if enfoque_parlay.startswith("Mixto"):
        default_merc = MERCADOS_PROPS_NHL + MERCADOS_GOLES_DRAFTEA
    elif enfoque_parlay.startswith("Puros"):
        default_merc = MERCADOS_PROPS_NHL
    else:
        default_merc = MERCADOS_GOLES_DRAFTEA + MERCADOS_RES_DRAFTEA

    mercados_activos = st.multiselect("Personalizar mercados:", TODOS_MERCADOS_NHL, default=default_merc)

    patas_combinado = st.slider("Patas en Parlay Combinado NHL", 2, 6, 4)
    patas_sgp = st.slider("Patas en Parlay de un Mismo Partido (SGP)", 2, 5, 3)
    vetar_duda = st.checkbox("Excluir jugadores Day-to-Day (Duda)", value=True)
    bank_total = st.number_input("Tu Bankroll ($ MXN)", min_value=100, value=1000, step=100)

    if st.button("Actualizar NHL (ESPN + Lesiones + Logs)"):
        st.cache_data.clear()
        st.rerun()

    st.divider()
    st.subheader(f"🧾 Tu Boleto NHL ({len(st.session_state['nhl_boleto'])})")
    if st.session_state["nhl_boleto"]:
        pt, ct = 1.0, 1.0
        for bi, b in enumerate(st.session_state["nhl_boleto"]):
            pt *= (b["prob"] / 100.0)
            ct *= b["cuota"]
            st.caption(f"**{bi+1}. {b['partido']}**  \n{b['pick']} ({b['prob']:.1f}% @ `{b['cuota']:.2f}x`)")
        ev_b = ((pt * ct) - 1.0) * 100.0
        st_s = round(bank_total * (kelly_pct_bank(pt * 100, ct) / 100.0), 0)
        st.metric("Cuota Parlay", f"{ct:.2f}x", delta=f"Prob real: {pt*100:.1f}%")
        st.metric("Valor (+EV)", f"{ev_b:+.1f}%", delta=f"Sugerido: ${st_s:,.0f} MXN" if st_s > 0 else "Cuota justa/cara")
        if st.button("Limpiar boleto NHL"):
            st.session_state["nhl_boleto"] = []
            st.rerun()
    else:
        st.caption("Usa `＋`, `Pasar Parlay Combinado` o `Pasar SGP` para armar tu ticket.")

if aviso_salto and fecha_sel == fecha_default:
    st.info(aviso_salto)

juegos_dia, fuente_cal = obtener_partidos_nhl(fecha_str)
if not juegos_dia:
    st.warning(f"No hay partidos de NHL programados para el **{fecha_str}**. Cambia la fecha en la barra lateral.")
    st.stop()

if not mercados_activos:
    st.warning("Selecciona al menos un mercado en la barra lateral.")
    st.stop()

ayer_str = (fecha_sel - timedelta(days=1)).strftime("%Y-%m-%d")
juegos_ayer, _ = obtener_partidos_nhl(ayer_str)
b2b_set = {x["home"] for x in juegos_ayer} | {x["away"] for x in juegos_ayer}

standings = obtener_standings_nhl(ayer_str, not es_pasada)
espn_odds = obtener_momios_espn_nhl(fecha_str) if not es_pasada else {}
inj_por_eq, inj_por_nom = obtener_lesionados_nhl() if not es_pasada else ({}, {})

equipos_hoy = tuple(sorted({j["home"] for j in juegos_dia} | {j["away"] for j in juegos_dia}))
l10_map = cargar_l10_equipos(equipos_hoy, fecha_str)
liga_gf = float(np.mean([v["gf_pg"] for v in standings.values()])) if standings else 3.05

# Contexto por equipo para entrenar props solo si hay algún mercado de jugador activo
ctx_por_equipo = {}
for j in juegos_dia:
    ht, at = j["home"], j["away"]
    st_h = standings.get(ht, {"gf_pg": liga_gf, "ga_pg": liga_gf})
    st_a = standings.get(at, {"gf_pg": liga_gf, "ga_pg": liga_gf})
    ctx_por_equipo[ht] = {"is_home": 1, "b2b": int(ht in b2b_set), "opp_ga": st_a["ga_pg"], "terminado": j["terminado"]}
    ctx_por_equipo[at] = {"is_home": 0, "b2b": int(at in b2b_set), "opp_ga": st_h["ga_pg"], "terminado": j["terminado"]}

necesita_props = any(m in MERCADOS_PROPS_NHL for m in mercados_activos)
standings_ga = {k: v["ga_pg"] for k, v in standings.items()}
props_por_eq = (
    generar_props_nhl_dia(equipos_hoy, fecha_str, es_alta_prob, ctx_por_equipo, standings_ga, liga_gf)
    if necesita_props else {}
)

# --- PROCESAR CADA PARTIDO NHL ---
partidos_analizados = []
bolsa_combinado_nhl = []

for j in juegos_dia:
    ht, at = j["home"], j["away"]
    ht_s, at_s = short_lbl(ht), short_lbl(at)
    gkey = f"{at}_{ht}"
    partido_lbl = f"{at_s} @ {ht_s}"
    terminado = bool(j["terminado"])

    logs_h, logs_a = l10_map.get(ht, []), l10_map.get(at, [])
    lib_h_b = analizar_libreta_nhl(logs_h, 6.0)
    lib_a_b = analizar_libreta_nhl(logs_a, 6.0)
    st_h = standings.get(ht, {"gf_pg": liga_gf, "ga_pg": liga_gf})
    st_a = standings.get(at, {"gf_pg": liga_gf, "ga_pg": liga_gf})

    h_gf10 = lib_h_b["gf_avg"] if lib_h_b else st_h["gf_pg"]
    h_ga10 = lib_h_b["ga_avg"] if lib_h_b else st_h["ga_pg"]
    h_gf3 = lib_h_b["gf_l3"] if lib_h_b else h_gf10
    a_gf10 = lib_a_b["gf_avg"] if lib_a_b else st_a["gf_pg"]
    a_ga10 = lib_a_b["ga_avg"] if lib_a_b else st_a["ga_pg"]
    a_gf3 = lib_a_b["gf_l3"] if lib_a_b else a_gf10

    h_att = 0.45 * st_h["gf_pg"] + 0.40 * h_gf10 + 0.15 * h_gf3
    h_def = 0.50 * st_h["ga_pg"] + 0.50 * h_ga10
    a_att = 0.45 * st_a["gf_pg"] + 0.40 * a_gf10 + 0.15 * a_gf3
    a_def = 0.50 * st_a["ga_pg"] + 0.50 * a_ga10

    lam_h = (h_att * a_def) / max(2.2, liga_gf) * 1.045 * 0.962
    lam_a = (a_att * h_def) / max(2.2, liga_gf) * 0.965 * 0.962

    h_b2b, a_b2b = ht in b2b_set, at in b2b_set
    if h_b2b and not a_b2b:
        lam_h *= 0.95
        lam_a *= 1.05
    elif a_b2b and not h_b2b:
        lam_a *= 0.94
        lam_h *= 1.05

    inj_h, inj_a = inj_por_eq.get(ht, []), inj_por_eq.get(at, [])
    lam_h = max(1.3, lam_h - min(0.22, sum(1 for x in inj_h if x["es_fuera"]) * 0.04))
    lam_a = max(1.3, lam_a - min(0.22, sum(1 for x in inj_a if x["es_fuera"]) * 0.04))

    eo = espn_odds.get((at, ht), {})
    fuente_odds = f"En vivo ({eo['fuente']})" if eo else "Modelo IA NHL"
    if eo.get("over_under"):
        ou_reg = max(4.2, float(eo["over_under"]) - 0.22)
        tot_r = lam_h + lam_a
        if tot_r > 0:
            fac = (0.72 * tot_r + 0.28 * ou_reg) / tot_r
            lam_h *= fac
            lam_a *= fac

    lam_h = float(np.clip(lam_h, 1.35, 4.7))
    lam_a = float(np.clip(lam_a, 1.35, 4.7))
    mat = construir_matriz_nhl(lam_h, lam_a)
    pe = mat["p_evt"]

    linea_tot_ia = 7.5 if mat["exp_tot"] >= 7.1 else (6.5 if mat["exp_tot"] >= 6.05 else 5.5)

    def eval_eq(fn_mat):
        if not terminado or j["home_score"] is None or j["away_score"] is None:
            return None, ""
        hs, as_ = int(j["home_score"]), int(j["away_score"])
        ot = bool(j["went_ot"])
        rh = min(hs, as_) if ot else hs
        ra = min(hs, as_) if ot else as_
        ok = fn_mat(hs, as_, rh, ra, ot)
        marc = f" ({at_s} {as_}-{hs} {ht_s}{' TE' if ot else ''})"
        return ("✅ GANADA" if ok else "❌ PERDIDA"), marc

    def mk_eq_item(mercado, grupo, label, sub, fn_mat, tipo_m="main", cuota_live=None, bono=0.0, apto=True, razon="", eq_obj=""):
        pr_v = pe(fn_mat)
        er, vr = eval_eq(fn_mat)
        return {
            "mercado": mercado, "grupo": grupo, "jugador": "", "equipo_obj": eq_obj,
            "gkey": gkey, "partido": partido_lbl,
            "label": label, "sub": sub,
            "prob": pr_v, "cuota_est": clamp_cuota(cuota_live) if cuota_live else momio_realista_casa(pr_v, tipo_m),
            "score": round(pr_v + bono, 1),
            "apto_parlay": apto, "razon_esp": razon,
            "est_real": er, "val_real_txt": vr,
            "es_equipo": True, "fn_mat": fn_mat,
        }

    p_ml_h = pe(lambda hf, af, rh, ra, ot: hf > af)
    p_ml_a = round(100.0 - p_ml_h, 1)
    fav_h = (p_ml_h >= p_ml_a)
    fav_s, dog_s = (ht_s, at_s) if fav_h else (at_s, ht_s)

    # --- A. MERCADOS DE RESULTADO (ML / 1x2 / SPREAD) ---
    sp_fav_ln = +1.5 if es_alta_prob else -1.5
    sp_dog_ln = +2.5 if es_alta_prob else +1.5
    fn_sp_fav = (lambda hf, af, rh, ra, ot, fh=fav_h, ln=sp_fav_ln: ((hf - af) if fh else (af - hf)) + ln > 0)
    fn_sp_dog = (lambda hf, af, rh, ra, ot, fh=fav_h, ln=sp_dog_ln: ((af - hf) if fh else (hf - af)) + ln > 0)

    mercados_res = [
        mk_eq_item("Money Line", "RES", f"{ht_s} gana (ML)", f"Proy: {ht_s} {mat['exp_h']:.1f} - {mat['exp_a']:.1f} {at_s}",
                   lambda hf, af, rh, ra, ot: hf > af, "main", eo.get("home_ml"), bono=1.5),
        mk_eq_item("Money Line", "RES", f"{at_s} gana (ML)", f"Proy: {ht_s} {mat['exp_h']:.1f} - {mat['exp_a']:.1f} {at_s}",
                   lambda hf, af, rh, ra, ot: af > hf, "main", eo.get("away_ml"), bono=1.5),
        mk_eq_item("Spread", "RES", f"{fav_s} {fmt_signed(sp_fav_ln)}" + (" (Alt)" if es_alta_prob else ""),
                   f"Proy margen {fav_s}: {abs(mat['exp_h'] - mat['exp_a']):+.2f}",
                   fn_sp_fav, "alt" if es_alta_prob else "main", bono=2.0),
        mk_eq_item("Spread", "RES", f"{dog_s} {fmt_signed(sp_dog_ln)}" + (" (Alt)" if es_alta_prob else ""),
                   f"Cubre incluso cayendo por {'2' if sp_dog_ln == 2.5 else '1'} gol",
                   fn_sp_dog, "alt" if es_alta_prob else "main", bono=1.0),
        mk_eq_item("1x2 (Sin TE)", "RES", f"{fav_s} gana en 60 min (1x2)", f"Solo tiempo reglamentario (sin TE/SO)",
                   lambda hf, af, rh, ra, ot, fh=fav_h: (rh > ra) if fh else (ra > rh), "main", bono=0.5),
    ]

    # --- B. MERCADOS DE GOLES (TOTALES Y POR EQUIPO - DRAFTEA) ---
    mercados_goles = []
    if es_alta_prob:
        fn_ov = lambda hf, af, rh, ra, ot: (hf + af) > 4.5
        fn_un = lambda hf, af, rh, ra, ot: (hf + af) < 7.5
        p_o45, p_u75 = pe(fn_ov), pe(fn_un)
        if p_o45 >= p_u75:
            mercados_goles.append(mk_eq_item("Goles Totales", "TOT", "Over 4.5 goles (Alt)", f"Total proyectado: {mat['exp_tot']:.2f} goles", fn_ov, "alt", bono=2.5))
            mercados_goles.append(mk_eq_item("Goles Totales", "TOT", "Under 7.5 goles (Alt)", f"Total proyectado: {mat['exp_tot']:.2f} goles", fn_un, "alt", bono=0.5))
        else:
            mercados_goles.append(mk_eq_item("Goles Totales", "TOT", "Under 7.5 goles (Alt)", f"Total proyectado: {mat['exp_tot']:.2f} goles", fn_un, "alt", bono=2.5))
            mercados_goles.append(mk_eq_item("Goles Totales", "TOT", "Over 4.5 goles (Alt)", f"Total proyectado: {mat['exp_tot']:.2f} goles", fn_ov, "alt", bono=0.5))
    else:
        fn_ov = lambda hf, af, rh, ra, ot, lt=linea_tot_ia: (hf + af) > lt
        fn_un = lambda hf, af, rh, ra, ot, lt=linea_tot_ia: (hf + af) < lt
        mercados_goles.append(mk_eq_item("Goles Totales", "TOT", f"Over {linea_tot_ia:.1f} goles", f"Total proyectado: {mat['exp_tot']:.2f} goles", fn_ov, "main", eo.get("over_odds"), bono=2.0))
        mercados_goles.append(mk_eq_item("Goles Totales", "TOT", f"Under {linea_tot_ia:.1f} goles", f"Total proyectado: {mat['exp_tot']:.2f} goles", fn_un, "main", eo.get("under_odds"), bono=2.0))

    # Goles por equipo (Local y Visita)
    for eq_c, eq_s, exp_e, es_h_e in [(ht, ht_s, mat["exp_h"], True), (at, at_s, mat["exp_a"], False)]:
        if es_alta_prob:
            if exp_e >= 2.55:
                fn_e = (lambda hf, af, rh, ra, ot, eh=es_h_e: (hf if eh else af) > 1.5)
                lbl_e = f"{eq_s} ↑ 1.5 goles (Alt)"
            else:
                fn_e = (lambda hf, af, rh, ra, ot, eh=es_h_e: (hf if eh else af) < 3.5)
                lbl_e = f"{eq_s} ↓ 3.5 goles (Alt)"
            mercados_goles.append(mk_eq_item("Total Goles Equipo", "EQG", lbl_e, f"{eq_s} proyecta {exp_e:.2f} goles", fn_e, "alt", bono=2.5, eq_obj=eq_c))
        else:
            ln_e = 3.5 if exp_e >= 3.25 else 2.5
            fn_eo = (lambda hf, af, rh, ra, ot, eh=es_h_e, l=ln_e: (hf if eh else af) > l)
            fn_eu = (lambda hf, af, rh, ra, ot, eh=es_h_e, l=ln_e: (hf if eh else af) < l)
            if pe(fn_eo) >= pe(fn_eu):
                mercados_goles.append(mk_eq_item("Total Goles Equipo", "EQG", f"{eq_s} ↑ {ln_e:.1f} goles", f"{eq_s} proyecta {exp_e:.2f} goles", fn_eo, "main", bono=2.0, eq_obj=eq_c))
            else:
                mercados_goles.append(mk_eq_item("Total Goles Equipo", "EQG", f"{eq_s} ↓ {ln_e:.1f} goles", f"{eq_s} proyecta {exp_e:.2f} goles", fn_eu, "main", bono=2.0, eq_obj=eq_c))

    # --- C. ESPECIALES CON CANDADO ÉLITE (COMO GOLES DE CAMPO EN NFL: NO ENTRAN A HUEVO) ---
    ot_h = lib_h_b["ot_cnt"] if lib_h_b else 3
    ot_a = lib_a_b["ot_cnt"] if lib_a_b else 3
    fn_no_ot = lambda hf, af, rh, ra, ot: not ot
    p_no_ot = pe(fn_no_ot)
    te_apto = (p_no_ot >= 79.0) and (ot_h <= 2 and ot_a <= 2)
    te_razon = (
        f"Élite Sin TE: {p_no_ot:.1f}% y pocos empates L10 ({ht_s}: {ot_h}/10, {at_s}: {ot_a}/10)"
        if te_apto else f"No entra automático al parlay: {ht_s} fue a TE {ot_h}/10 y {at_s} {ot_a}/10 (prob {p_no_ot:.1f}%)"
    )
    item_no_ot = mk_eq_item(
        "¿Habrá Tiempo Extra?", "ESP", "Tiempo Extra: NO (60 min)",
        f"TE en L10: {ht_s} {ot_h}/10 · {at_s} {ot_a}/10",
        fn_no_ot, "alt", bono=-1.5, apto=te_apto, razon=te_razon
    )

    btts_h = lib_h_b["btts_cnt"] if lib_h_b else 7
    btts_a = lib_a_b["btts_cnt"] if lib_a_b else 7
    fn_btts = lambda hf, af, rh, ra, ot: (rh >= 1 and ra >= 1)
    p_btts = pe(fn_btts)
    btts_apto = (p_btts >= 86.0) and (btts_h >= 8 and btts_a >= 8) and es_alta_prob
    btts_razon = (
        f"Élite BTTS: ambos anotan en L10 ({btts_h}/10 y {btts_a}/10) con {p_btts:.1f}%"
        if btts_apto else f"No entra automático al parlay (momio muy bajo / L10 BTTS: {btts_h}/10 y {btts_a}/10)"
    )
    item_btts = mk_eq_item(
        "Ambos Anotan (Sin TE)", "ESP", "Ambos anotan: SÍ (60 min)",
        f"Ambos anotaron en L10: {ht_s} {btts_h}/10 · {at_s} {btts_a}/10",
        fn_btts, "alt", bono=-3.0, apto=btts_apto, razon=btts_razon
    )
    mercados_esp = [item_no_ot, item_btts]

    # --- D. PROPS DE JUGADORES FILTRADOS POR LESIONES EN VIVO ---
    props_juego, vetados_juego = [], []
    for pr in (props_por_eq.get(ht, []) + props_por_eq.get(at, [])):
        pr_c = dict(pr)
        pr_c["gkey"] = gkey
        pr_c["partido"] = partido_lbl
        if not es_pasada and not terminado:
            les = inj_por_nom.get(norm_name(pr_c["jugador"])) or inj_por_nom.get((pr_c["equipo"], clave_corta(pr_c["jugador"])))
            if les and les["es_fuera"]:
                vetados_juego.append(f"{pr_c['jugador']} ({les['estado']})")
                continue
            if les and vetar_duda:
                vetados_juego.append(f"{pr_c['jugador']} (duda)")
                continue
            if les:
                pr_c["sub"] += " · ⚠️ DUDA"
                pr_c["score"] -= 8.0
        props_juego.append(pr_c)
    props_juego.sort(key=lambda x: x["score"], reverse=True)

    # Bolsa completa de ESTE partido -> SGP automático
    candidatos_este_juego = props_juego + mercados_goles + mercados_res + mercados_esp
    sgp_este_juego = armar_sgp_nhl(candidatos_este_juego, patas_sgp, mercados_activos)

    # Patrones Libreta L10
    lh_f = analizar_libreta_nhl(logs_h, linea_tot_ia)
    la_f = analizar_libreta_nhl(logs_a, linea_tot_ia)
    patrones = []
    if lh_f and lh_f["home_n"] >= 3 and lh_f["home_w"] / lh_f["home_n"] >= 0.75:
        patrones.append(f"<span class='hl-green'>{ht_s} es fuerte en casa</span> ({lh_f['home_w']}/{lh_f['home_n']}).")
    if la_f and la_f["away_n"] >= 3 and la_f["away_w"] / la_f["away_n"] >= 0.75:
        patrones.append(f"<span class='hl-green'>{at_s} gana fuera</span> ({la_f['away_w']}/{la_f['away_n']}).")
    if lh_f and la_f and lh_f["over_cnt"] >= 6 and la_f["over_cnt"] >= 6:
        patrones.append(f"<span class='hl-yellow'>Ambos superan {linea_tot_ia:.1f} goles</span> ({lh_f['over_cnt']}/10 y {la_f['over_cnt']}/10).")
    if h_b2b and not a_b2b:
        patrones.append(f"<span class='hl-pink'>{ht_s} juega Back-to-Back</span> (jugó ayer).")
    elif a_b2b and not h_b2b:
        patrones.append(f"<span class='hl-pink'>{at_s} juega Back-to-Back</span> (jugó ayer).")

    marc_str = f"{ht_s} {int(j['home_score'])}-{int(j['away_score'])} {at_s}{' (TE)' if j['went_ot'] else ''} [Final]" if (terminado and j["home_score"] is not None) else ""
    titulo_tab = marc_str if marc_str else f"{j['hora']} · {at_s} @ {ht_s}"

    partidos_analizados.append({
        "titulo": titulo_tab, "juego": j, "ht": ht, "at": at, "ht_s": ht_s, "at_s": at_s,
        "gkey": gkey, "terminado": terminado, "marc_str": marc_str,
        "mat": mat, "linea_tot": linea_tot_ia, "fuente_odds": fuente_odds,
        "h_b2b": h_b2b, "a_b2b": a_b2b,
        "props": props_juego, "vetados": vetados_juego,
        "mercados_goles": mercados_goles, "mercados_res": mercados_res, "mercados_esp": mercados_esp,
        "sgp": sgp_este_juego,
        "inj_h": inj_h, "inj_a": inj_a,
        "logs_h": logs_h, "logs_a": logs_a, "patrones": patrones,
    })

    if es_pasada or (not terminado):
        bolsa_combinado_nhl.extend(candidatos_este_juego)

if not bolsa_combinado_nhl and partidos_analizados:
    for p_it in partidos_analizados:
        bolsa_combinado_nhl.extend(p_it["props"] + p_it["mercados_goles"] + p_it["mercados_res"] + p_it["mercados_esp"])

# --- ENCABEZADO ---
st.title(f"🏒 IA NHL · Jornada {fecha_str}")
st.caption(f"{len(partidos_analizados)} partidos ({fuente_cal}) · {modo_pick} · Enfoque: **{enfoque_parlay}**")

if necesita_props and not props_por_eq:
    st.info("Aviso: La API de game logs de jugadores de la NHL no devolvió datos en este momento; se activaron automáticamente los mercados de equipo/goles de Draftea.")

# ==========================================================
# SECCIÓN 1: PARLAY COMBINADO DE PURO NHL (PARTIDOS DISTINTOS)
# ==========================================================
merc_combo = mercados_activos if (not necesita_props or props_por_eq) else (MERCADOS_GOLES_DRAFTEA + MERCADOS_RES_DRAFTEA)
parlay_combo = armar_parlay_combinado_nhl(bolsa_combinado_nhl, patas_combinado, merc_combo)

if parlay_combo:
    grupos_combo_txt = resumen_grupos(parlay_combo)
    st.markdown(
        f"<div class='parlay-banner'>"
        f"<div class='parlay-tag'>{'AUDITORÍA · PARLAY COMBINADO NHL' if es_pasada else '1. PARLAY COMBINADO DE PURO NHL (PARTIDOS DISTINTOS)'}</div>"
        f"<div class='parlay-title'>Combinado IA de {len(parlay_combo)} Patas · {grupos_combo_txt}</div>"
        f"<div style='font-size:12px;color:#b8d4c2;'>1 jugada por partido distinto · Tiempo Extra: NO, Ambos Anotan y Goleador solo entran en spots élite.</div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    p_conj, c_conj, c_efec = 1.0, 1.0, 1.0
    g_ok, g_bad, g_void = 0, 0, 0
    cuotas_combo = []

    for i_c, leg in enumerate(parlay_combo):
        justa = cuota_justa(leg["prob"])
        c1, c2, c3 = st.columns([4.8, 1.15, 1.25])
        with c3:
            c_u = st.number_input(
                "cuota", min_value=1.01, max_value=25.0, value=clamp_cuota(leg["cuota_est"]),
                step=0.01, format="%.2f",
                key=f"nhl_combo_{fecha_str}_{es_alta_prob}_{enfoque_parlay}_{i_c}_{leg['gkey']}_{leg['mercado']}",
                label_visibility="collapsed"
            )
        cuotas_combo.append(c_u)
        ev_i = ((leg["prob"] / 100.0) * c_u - 1.0) * 100.0
        fc = "bar-fill-high" if leg["prob"] >= 74.0 else "bar-fill"

        br = ""
        if leg["est_real"] == "✅ GANADA":
            br = f" &nbsp; <b style='color:#4ade80;'>✅ GANADA{leg['val_real_txt']}</b>"
        elif leg["est_real"] == "❌ PERDIDA":
            br = f" &nbsp; <b style='color:#f87171;'>❌ PERDIDA{leg['val_real_txt']}</b>"
        elif leg["est_real"] == "⚪ DNP":
            br = " &nbsp; <b style='color:#cbd5e1;'>⚪ DNP</b>"

        with c1:
            st.markdown(
                f"<div class='bar-wrap'>"
                f"<div><span class='cat-pill'>{leg['mercado']}</span>"
                f"<span class='bar-title'>{i_c+1}. [{leg['partido']}] {leg['label']}</span>"
                f"<span class='bar-fair'>justa {justa:.2f}</span>{br}</div>"
                f"<div class='bar-sub'>{leg['sub']}</div>"
                f"<div class='bar-track'><div class='{fc}' style='width:{min(100, leg['prob']):.1f}%;'></div></div>"
                f"</div>",
                unsafe_allow_html=True,
            )
        with c2:
            eh = f"<div class='ev-pos'>+{ev_i:.1f}% EV</div>" if ev_i >= 0 else f"<div class='ev-neg'>{ev_i:.1f}%</div>"
            st.markdown(f"<div class='pct-txt'>{leg['prob']:.1f}%</div>{eh}", unsafe_allow_html=True)

        p_conj *= (leg["prob"] / 100.0)
        c_conj *= c_u
        if leg["est_real"] == "✅ GANADA":
            g_ok += 1
            c_efec *= c_u
        elif leg["est_real"] == "❌ PERDIDA":
            g_bad += 1
        elif leg["est_real"] == "⚪ DNP":
            g_void += 1
        else:
            c_efec *= c_u

    ev_tot = ((p_conj * c_conj) - 1.0) * 100.0
    k_c = kelly_pct_bank(p_conj * 100, c_conj)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Cuota Combinado Est.", f"{c_conj:.2f}x")
    m2.metric("Prob. Real Conjunta", f"{p_conj * 100:.1f}%")
    if g_bad > 0:
        m3.metric("Patas Acertadas", f"{g_ok}/{len(parlay_combo) - g_void}")
        m4.metric("Resultado", "❌ PERDIDO")
    elif g_ok > 0 and (g_ok + g_void) == len(parlay_combo):
        m3.metric("Cuota Cobrada", f"{c_efec:.2f}x")
        m4.metric("Resultado", "✅ GANADO")
    else:
        m3.metric("Valor (+EV)", f"{ev_tot:+.1f}%")
        m4.metric("Stake Sugerido", f"{k_c:.1f}% (${bank_total * k_c / 100:,.0f})" if k_c > 0 else "Ajustar cuotas")

    if st.button("＋ Pasar Parlay Combinado NHL a mi Boleto", type="primary"):
        st.session_state["nhl_boleto"] = [
            {"partido": l["partido"], "pick": l["label"], "prob": l["prob"], "cuota": cuotas_combo[idx]}
            for idx, l in enumerate(parlay_combo)
        ]
        st.toast("Parlay Combinado NHL cargado al boleto.")
        st.rerun()

st.divider()

# ==========================================================
# SECCIÓN 2: ESCOGER PARTIDO -> SGP DE ESE MISMO JUEGO + MERCADOS + LIBRETA L10
# ==========================================================
st.subheader("2. Escoge un partido para ver SU Parlay Armado (SGP) y Libreta L10")
titulos = [p["titulo"] for p in partidos_analizados]
sel_idx = st.selectbox("Partido seleccionado:", range(len(titulos)), format_func=lambda i: titulos[i], label_visibility="collapsed")
P = partidos_analizados[sel_idx]

vista = st.radio(
    "Vista del partido",
    ["🎯 Parlay del Partido (SGP) y Mercados", "📒 Libreta (Últimos 10 Partidos)"],
    horizontal=True,
    label_visibility="collapsed",
)

if vista.startswith("🎯"):
    ht, at, ht_s, at_s, j, mat = P["ht"], P["at"], P["ht_s"], P["at_s"], P["juego"], P["mat"]
    hdr_pill = (
        f"<div class='proj-pill'>Final: {P['marc_str'].replace(' [Final]', '')}</div>"
        if P["terminado"] and P["marc_str"]
        else f"<div class='proj-pill'>Proy {mat['exp_h']:.2f} - {mat['exp_a']:.2f} · Total {mat['exp_tot']:.2f}</div>"
    )
    st.markdown(
        f"<div class='match-card'><div class='match-header'>"
        f"<div><div class='team-code'>{ht_s}</div><div class='team-sub'>LOCAL · {j['hora']}</div></div>"
        f"<div style='color:#9aa0a6;font-weight:700;font-size:13px;'>VS</div>"
        f"<div style='text-align:right;'><div class='team-code'>{at_s}</div><div class='team-sub'>VISITA</div>{hdr_pill}</div>"
        f"</div></div>",
        unsafe_allow_html=True,
    )

    fatiga_txt = f"{at_s}: {'B2B (Cansado)' if P['a_b2b'] else 'OK'} · {ht_s}: {'B2B (Cansado)' if P['h_b2b'] else 'OK'}"
    chips = f"<span class='chip-blue'>Fatiga: {fatiga_txt}</span>"
    chips += f"<span class='chip-green'>Fuente: {P['fuente_odds']}</span>"
    for inj in P["inj_h"][:6]:
        chips += f"<span class='chip-inj'>{ht_s} · {inj['nombre']} ({inj['pos']}) {inj['estado']}</span>"
    for inj in P["inj_a"][:6]:
        chips += f"<span class='chip-inj'>{at_s} · {inj['nombre']} ({inj['pos']}) {inj['estado']}</span>"
    st.markdown(f"<div class='chips-row'>{chips}</div>", unsafe_allow_html=True)

    # --- BLOQUE ESTRELLA: PARLAY DE ESTE MISMO PARTIDO (SGP) ---
    sgp_legs = P["sgp"]
    if not sgp_legs and not props_por_eq:
        sgp_legs = armar_sgp_nhl(P["mercados_goles"] + P["mercados_res"] + P["mercados_esp"], patas_sgp, MERCADOS_GOLES_DRAFTEA + MERCADOS_RES_DRAFTEA)

    if sgp_legs:
        grupos_sgp_txt = resumen_grupos(sgp_legs)
        st.markdown(
            f"<div class='sgp-banner'>"
            f"<div class='sgp-tag'>PARLAY ARMADO DE ESTE MISMO PARTIDO · SAME-GAME PARLAY ({at_s} @ {ht_s})</div>"
            f"<div class='sgp-title'>SGP de {len(sgp_legs)} Patas · {grupos_sgp_txt}</div>"
            f"<div style='font-size:12px;color:#bae6fd;'>Probabilidad conjunta calculada con matriz OT/SO exacta sin contradicciones. Teclea abajo la cuota de Crea tu Apuesta.</div>"
            f"</div>",
            unsafe_allow_html=True,
        )

        sgp_ok, sgp_bad, sgp_void = 0, 0, 0
        for i_s, leg in enumerate(sgp_legs):
            justa_l = cuota_justa(leg["prob"])
            cs1, cs2, cs3 = st.columns([4.8, 1.15, 1.25])

            br = ""
            if leg["est_real"] == "✅ GANADA":
                br = f" &nbsp; <b style='color:#4ade80;'>✅ GANADA{leg['val_real_txt']}</b>"
            elif leg["est_real"] == "❌ PERDIDA":
                br = f" &nbsp; <b style='color:#f87171;'>❌ PERDIDA{leg['val_real_txt']}</b>"
            elif leg["est_real"] == "⚪ DNP":
                br = " &nbsp; <b style='color:#cbd5e1;'>⚪ DNP</b>"

            with cs3:
                c_l = st.number_input(
                    "cuota leg", min_value=1.01, max_value=25.0, value=clamp_cuota(leg["cuota_est"]),
                    step=0.01, format="%.2f",
                    key=f"nhl_sgp_leg_{fecha_str}_{es_alta_prob}_{enfoque_parlay}_{ht}_{at}_{i_s}_{leg['mercado']}",
                    label_visibility="collapsed"
                )
            ev_l = ((leg["prob"] / 100.0) * c_l - 1.0) * 100.0

            with cs1:
                st.markdown(
                    f"<div class='bar-wrap'>"
                    f"<div><span class='cat-pill'>{leg['mercado']}</span>"
                    f"<span class='bar-title'>{i_s+1}. {leg['label']}</span>"
                    f"<span class='bar-fair'>justa {justa_l:.2f}</span>{br}</div>"
                    f"<div class='bar-sub'>{leg['sub']}</div>"
                    f"<div class='bar-track'><div class='bar-fill-blue' style='width:{min(100, leg['prob']):.1f}%;'></div></div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
            with cs2:
                eh = f"<div class='ev-pos'>+{ev_l:.1f}% EV</div>" if ev_l >= 0 else f"<div class='ev-neg'>{ev_l:.1f}%</div>"
                st.markdown(f"<div class='pct-txt'>{leg['prob']:.1f}%</div>{eh}", unsafe_allow_html=True)

            if leg["est_real"] == "✅ GANADA":
                sgp_ok += 1
            elif leg["est_real"] == "❌ PERDIDA":
                sgp_bad += 1
            elif leg["est_real"] == "⚪ DNP":
                sgp_void += 1

        p_sgp_pct = calcular_prob_sgp_nhl(sgp_legs, mat)
        cuota_sgp_est = momio_realista_casa(p_sgp_pct, "sgp")

        sc1, sc2, sc3, sc4 = st.columns(4)
        with sc1:
            cuota_sgp_casa = st.number_input(
                "Cuota SGP Draftea/Caliente (x)",
                min_value=1.05, max_value=50.0, value=float(cuota_sgp_est),
                step=0.05, format="%.2f",
                key=f"nhl_sgp_tot_{fecha_str}_{es_alta_prob}_{enfoque_parlay}_{ht}_{at}_{len(sgp_legs)}"
            )
        ev_sgp = ((p_sgp_pct / 100.0) * cuota_sgp_casa - 1.0) * 100.0
        k_sgp = kelly_pct_bank(p_sgp_pct, cuota_sgp_casa)

        sc2.metric("Prob. Real SGP", f"{p_sgp_pct:.1f}%", delta=f"Justa: {cuota_justa(p_sgp_pct):.2f}x", delta_color="off")
        if sgp_bad > 0:
            sc3.metric("Patas SGP", f"{sgp_ok}/{len(sgp_legs) - sgp_void}")
            sc4.metric("Resultado SGP", "❌ PERDIDO")
        elif sgp_ok > 0 and (sgp_ok + sgp_void) == len(sgp_legs):
            sc3.metric("Patas SGP", f"{sgp_ok}/{len(sgp_legs) - sgp_void}")
            sc4.metric("Resultado SGP", "✅ SGP GANADO")
        else:
            sc3.metric("Valor SGP (+EV)", f"{ev_sgp:+.1f}%")
            sc4.metric("Stake Sugerido", f"{k_sgp:.1f}% (${bank_total * k_sgp / 100:,.0f})" if k_sgp > 0 else "Revisar cuota")

        if st.button(f"＋ Pasar SGP ({at_s} @ {ht_s}) a mi Boleto", type="primary", key=f"nhl_btn_sgp_{ht}_{at}"):
            resumen = " + ".join(l["label"] for l in sgp_legs)
            st.session_state["nhl_boleto"].append({
                "partido": f"SGP {at_s} @ {ht_s}", "pick": resumen, "prob": p_sgp_pct, "cuota": cuota_sgp_casa
            })
            st.toast(f"SGP de {at_s} @ {ht_s} agregado al boleto.")
            st.rerun()
    else:
        st.warning("No quedaron suficientes picks con los mercados seleccionados para armar el SGP de este partido.")

    # --- EXPLORADOR COMPLETO DE TODOS LOS MERCADOS DEL PARTIDO ---
    st.divider()

    def render_barra_nhl(item, idx_k):
        justa = cuota_justa(item["prob"])
        c_add, c_bar, c_pct, c_inp = st.columns([0.65, 4.4, 1.15, 1.25])
        with c_inp:
            c_u = st.number_input(
                "cuota", min_value=1.01, max_value=25.0, value=clamp_cuota(item["cuota_est"]),
                step=0.01, format="%.2f", key=f"nhl_ex_{fecha_str}_{ht}_{at}_{idx_k}", label_visibility="collapsed"
            )
        ev_p = ((item["prob"] / 100.0) * c_u - 1.0) * 100.0
        fc = "bar-fill-high" if item["prob"] >= 72.0 else "bar-fill"
        br = ""
        if item["est_real"] == "✅ GANADA":
            br = f" &nbsp; <b style='color:#4ade80;'>✅ GANADA{item['val_real_txt']}</b>"
        elif item["est_real"] == "❌ PERDIDA":
            br = f" &nbsp; <b style='color:#f87171;'>❌ PERDIDA{item['val_real_txt']}</b>"
        elif item["est_real"] == "⚪ DNP":
            br = " &nbsp; <b style='color:#cbd5e1;'>⚪ DNP</b>"

        with c_add:
            if st.button("＋", key=f"nhl_ex_add_{fecha_str}_{ht}_{at}_{idx_k}", help="Agregar al boleto"):
                st.session_state["nhl_boleto"].append({"partido": f"{at_s} @ {ht_s}", "pick": item["label"], "prob": item["prob"], "cuota": c_u})
                st.toast(f"Agregado: {item['label']}")
                st.rerun()
        with c_bar:
            st.markdown(
                f"<div class='bar-wrap'><div><span class='cat-pill'>{item['mercado']}</span>"
                f"<span class='bar-title'>{item['label']}</span><span class='bar-fair'>justa {justa:.2f}</span>{br}</div>"
                f"<div class='bar-sub'>{item['sub']}</div>"
                f"<div class='bar-track'><div class='{fc}' style='width:{min(100, item['prob']):.1f}%;'></div></div></div>",
                unsafe_allow_html=True,
            )
        with c_pct:
            eh = f"<div class='ev-pos'>+{ev_p:.1f}% EV</div>" if ev_p >= 0.3 else f"<div class='ev-neg'>{ev_p:.1f}%</div>"
            st.markdown(f"<div class='pct-txt'>{item['prob']:.1f}%</div>{eh}", unsafe_allow_html=True)

    tot_exp = len(P["props"]) + len(P["mercados_goles"]) + len(P["mercados_esp"])
    with st.expander(f"▶ TODOS LOS PROPS DE JUGADORES Y GOLES DRAFTEA DE ESTE PARTIDO ({tot_exp})", expanded=True):
        tab_sog, tab_pts, tab_gol, tab_esp = st.tabs([
            "Tiros a Puerta (SOG)",
            "Puntos / Asist / Goles",
            "Goles Totales y Por Equipo",
            "Especiales (TE / Ambos Anotan)",
        ])
        with tab_sog:
            sogs = [x for x in P["props"] if x["grupo"] == "SOG"]
            if not sogs:
                st.caption("Sin props de SOG activos (activa Props de Jugadores en la barra lateral si lo desmarcaste).")
            for i_q, it in enumerate(sogs[:12]):
                render_barra_nhl(it, f"sog_{i_q}_{it['jugador']}")
        with tab_pts:
            pts_l = [x for x in P["props"] if x["grupo"] in ("PTS", "GOL")]
            if not pts_l:
                st.caption("Sin props de puntos/asistencias/goles activos.")
            for i_r, it in enumerate(pts_l[:14]):
                render_barra_nhl(it, f"pts_{i_r}_{it['jugador']}_{it['mercado']}")
        with tab_gol:
            for i_g, it in enumerate(P["mercados_goles"]):
                render_barra_nhl(it, f"gol_{i_g}_{it['label']}")
        with tab_esp:
            for i_e, it in enumerate(P["mercados_esp"]):
                if it["apto_parlay"]:
                    st.success(f"Apto para Parlay IA · {it['razon_esp']}")
                else:
                    st.info(f"Solo consulta · {it['razon_esp']}")
                render_barra_nhl(it, f"esp_{i_e}_{it['mercado']}")

        if P["vetados"]:
            st.caption("Descartados automáticamente por lesión: " + ", ".join(sorted(set(P["vetados"]))))

    with st.expander("▶ MERCADOS DE RESULTADO (MONEY LINE · 1x2 SIN TE · SPREAD)"):
        for i_m, it in enumerate(P["mercados_res"]):
            render_barra_nhl(it, f"res_{i_m}_{it['label']}")

else:
    ht, at, ht_s, at_s = P["ht"], P["at"], P["ht_s"], P["at_s"]
    ek = f"nhl_lib_{fecha_str}_{ht}_{at}"
    if ek not in st.session_state:
        st.session_state[ek] = ht
    c1, c2 = st.columns(2)
    with c1:
        if st.button(f"{ht_s} (Local)", use_container_width=True, type="primary" if st.session_state[ek] == ht else "secondary"):
            st.session_state[ek] = ht
            st.rerun()
    with c2:
        if st.button(f"{at_s} (Visita)", use_container_width=True, type="primary" if st.session_state[ek] == at else "secondary"):
            st.session_state[ek] = at
            st.rerun()
    eq_a = st.session_state[ek]
    st.markdown(
        render_libreta_nhl_html(ht, at, P["logs_h"] if eq_a == ht else P["logs_a"], eq_a, eq_a == ht, P["linea_tot"], P["patrones"]),
        unsafe_allow_html=True,
    )
