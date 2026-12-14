import warnings
warnings.filterwarnings("ignore")

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
import requests
import streamlit as st
import pandas as pd
import numpy as np
from scipy.stats import poisson

st.set_page_config(page_title="IA NHL · Tarjeta y Libreta L10", layout="wide")

# --- ESTILOS PERSONALIZADOS (TARJETA DARK + LIBRETA RAYADA) ---
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Caveat:wght@600;700&family=Inter:wght@400;600;700&display=swap');

.stApp { background-color: #121417; color: #e8eaed; font-family: 'Inter', sans-serif; }

/* Tarjeta principal del partido */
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
    margin-bottom: 14px;
}
.team-code { font-size: 26px; font-weight: 800; color: #ffffff; letter-spacing: 0.5px; line-height: 1.1; }
.team-sub { font-size: 11px; color: #9aa0a6; text-transform: uppercase; letter-spacing: 1px; }
.proj-pill { font-size: 13px; color: #9ee6b8; font-weight: 600; }

/* Filas con barra de probabilidad */
.bar-wrap { padding: 4px 0 6px 0; }
.bar-title { font-size: 14px; font-weight: 600; color: #f1f3f4; }
.bar-fair { font-size: 11px; color: #9aa0a6; margin-left: 6px; }
.bar-track {
    width: 100%;
    height: 9px;
    background: #272c33;
    border-radius: 999px;
    overflow: hidden;
    margin-top: 5px;
}
.bar-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #1b6b3a 0%, #34d399 100%);
}
.bar-fill-high {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #15803d 0%, #4ade80 100%);
}
.pct-txt { font-size: 15px; font-weight: 700; color: #ffffff; text-align: right; padding-top: 8px; }
.ev-pos { font-size: 11px; font-weight: 700; color: #4ade80; text-align: right; }
.ev-neg { font-size: 11px; font-weight: 600; color: #f87171; text-align: right; }

/* Caja verde de apuesta sugerida */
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

/* Chips de señales y lesionados */
.chips-row { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 12px; }
.chip-green {
    background: rgba(34, 197, 94, 0.14);
    border: 1px solid #22c55e;
    color: #86efac;
    font-size: 11px;
    font-weight: 600;
    padding: 3px 10px;
    border-radius: 999px;
}
.chip-inj {
    background: rgba(234, 179, 8, 0.10);
    border: 1px solid #b48a1e;
    color: #fde047;
    font-size: 11px;
    padding: 3px 10px;
    border-radius: 999px;
}

/* LIBRETA RAYADA (ESTILO CUADERNO OSCURO) */
.libreta-card {
    background-color: #211e1a;
    background-image: repeating-linear-gradient(
        to bottom,
        transparent,
        transparent 29px,
        rgba(255, 255, 255, 0.055) 30px
    );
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
.lib-title {
    font-family: 'Caveat', cursive;
    font-size: 32px;
    font-weight: 700;
    color: #7ee2a8;
    line-height: 1.1;
    margin-bottom: 2px;
}
.lib-sub { font-size: 12px; color: #c7bfb3; margin-bottom: 12px; }
.lib-repeat {
    border: 1.5px dashed #b48a1e;
    background: rgba(234, 179, 8, 0.07);
    border-radius: 10px;
    padding: 10px 14px;
    margin-bottom: 14px;
}
.lib-repeat-hdr {
    font-family: 'Caveat', cursive;
    font-size: 20px;
    color: #fbbf24;
    font-weight: 700;
    margin-bottom: 4px;
}
.lib-team-hdr { display: flex; align-items: center; gap: 12px; margin: 10px 0 12px 0; }
.lib-avatar {
    background: #c4b5fd;
    color: #1e1b2e;
    font-weight: 800;
    font-size: 16px;
    width: 44px;
    height: 44px;
    border-radius: 10px;
    display: flex;
    align-items: center;
    justify-content: center;
}
.lib-team-name { font-family: 'Caveat', cursive; font-size: 28px; font-weight: 700; color: #ffffff; line-height: 1.05; }
.lib-bullet { font-size: 13.5px; margin: 5px 0; color: #ece6dc; line-height: 1.45; }

/* Resaltadores estilo plumón */
.hl-green { background: rgba(34, 197, 94, 0.28); color: #bbf7d0; padding: 1px 6px; border-radius: 4px; font-weight: 600; }
.hl-yellow { background: rgba(234, 179, 8, 0.28); color: #fef08a; padding: 1px 6px; border-radius: 4px; font-weight: 600; }
.hl-pink { background: rgba(244, 114, 182, 0.28); color: #fbcfe8; padding: 1px 6px; border-radius: 4px; font-weight: 600; }

/* Tabla rayada L10 */
.lib-legend { font-size: 11px; color: #c7bfb3; margin: 12px 0 8px 0; }
.lib-table { width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 6px; }
.lib-table th {
    font-family: 'Caveat', cursive;
    font-size: 18px;
    color: #7ee2a8;
    text-align: left;
    border-bottom: 1.5px solid #4a4239;
    padding: 5px 6px;
}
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

ESTATUS_FUERA = {"out", "injured reserve", "ir", "ltir", "long-term", "suspended", "inactive"}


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


def http_get_json(url, params=None, timeout=12):
    r = requests.get(url, params=params, headers=BROWSER_HEADERS, timeout=timeout)
    r.raise_for_status()
    return r.json()


def americano_a_dec(us):
    if us is None or pd.isna(us) or us == 0:
        return None
    try:
        us = float(us)
        return (100.0 / abs(us)) + 1.0 if us < 0 else (us / 100.0) + 1.0
    except Exception:
        return None


def cuota_justa(prob_pct):
    return round(100.0 / max(2.0, float(prob_pct)), 2)


def kelly_pct_bank(prob_pct, cuota_dec):
    """Calcula Quarter-Kelly (25%) acotado entre 1% y 5% del bank."""
    p = float(prob_pct) / 100.0
    b = float(cuota_dec) - 1.0
    if b <= 0.02:
        return 0.0
    f = (p * b - (1.0 - p)) / b
    if f <= 0:
        return 0.0
    return round(float(np.clip(f * 0.25 * 100.0, 1.0, 5.0)), 1)


def iso_a_hora_cst(iso_str):
    if not iso_str:
        return "-"
    try:
        dt = datetime.fromisoformat(str(iso_str).replace("Z", "+00:00"))
        dt_mx = dt.replace(tzinfo=None) - timedelta(hours=6)
        return dt_mx.strftime("%I:%M %p")
    except Exception:
        return "-"


# --- 1. CARGA DE PARTIDOS, STANDINGS, LESIONADOS Y ÚLTIMOS 10 REALES ---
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
            ht, at = "", ""
            for c in comp.get("competitors") or []:
                ab = norm_nhl_team((c.get("team") or {}).get("abbreviation", ""))
                if c.get("homeAway") == "home": ht = ab
                elif c.get("homeAway") == "away": at = ab
            odds_list = [x for x in (comp.get("odds") or []) if isinstance(x, dict)]
            if not ht or not at or not odds_list:
                continue
            od = odds_list[0]
            h_od = od.get("homeTeamOdds") if isinstance(od.get("homeTeamOdds"), dict) else {}
            a_od = od.get("awayTeamOdds") if isinstance(od.get("awayTeamOdds"), dict) else {}
            momios[(at, ht)] = {
                "home_ml": h_od.get("moneyLine"),
                "away_ml": a_od.get("moneyLine"),
                "over_under": float(od["overUnder"]) if od.get("overUnder") is not None else None,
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
            smap = {s.get("name"): s.get("value") for s in ent.get("stats", []) if s.get("name")}
            gp = max(1.0, float(smap.get("gamesPlayed") or 1.0))
            gf = float(smap.get("pointsFor") or smap.get("goalsFor") or (3.0 * gp))
            ga = float(smap.get("pointsAgainst") or smap.get("goalsAgainst") or (3.0 * gp))
            eqs[ab] = {"gf_pg": gf / gp, "ga_pg": ga / gp}
        return eqs
    except Exception:
        return {}


@st.cache_data(ttl=1800, show_spinner=False)
def obtener_lesionados_por_equipo():
    """Devuelve dict: team_abbr -> lista de {'nombre', 'pos', 'estado', 'es_fuera'}"""
    por_equipo = {}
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
                por_equipo.setdefault(eq, []).append({
                    "nombre": nom,
                    "pos": pos or "JUG",
                    "estado": "fuera" if es_fuera else "dudoso",
                    "es_fuera": es_fuera,
                })
    except Exception:
        pass
    return por_equipo


def _fetch_l10_equipo(team_abbr, fecha_limite):
    """Trae los últimos 10 partidos reales jugados ANTES de fecha_limite."""
    # Intento 1: NHL API oficial club-schedule-season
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
                "date": gdate,
                "es_home": es_home,
                "rival_txt": f"vs {short_lbl(rival)}" if es_home else f"@ {short_lbl(rival)}",
                "gf": gf, "ga": ga,
                "dif": gf - ga, "tot": gf + ga,
                "gano": gf > ga,
                "went_ot": per_t in ("OT", "SO"),
            })
        juegos.sort(key=lambda x: x["date"], reverse=True)
        if juegos:
            return team_abbr, juegos[:10]
    except Exception:
        pass

    # Intento 2: Respaldo ESPN team schedule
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
                if isinstance(sc, dict):
                    sc_v = sc.get("value")
                else:
                    sc_v = sc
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


# --- 2. MOTOR PROBABILÍSTICO CALIBRADO (TEMPORADA + L10 + L3 + LESIONES + B2B) ---
def construir_matriz_nhl(lam_h_reg, lam_a_reg):
    max_g = 12
    g = np.arange(max_g + 1)
    mat_reg = np.outer(poisson.pmf(g, max(0.6, lam_h_reg)), poisson.pmf(g, max(0.6, lam_a_reg)))
    for k in range(max_g + 1):
        mat_reg[k, k] *= 1.46
    mat_reg = mat_reg / mat_reg.sum()

    p_reg_h = float(np.sum(np.tril(mat_reg, k=-1)))
    p_reg_a = float(np.sum(np.triu(mat_reg, k=1)))
    p_reg_t = float(np.trace(mat_reg))
    p_btts = float(np.sum(mat_reg[1:, 1:]))

    p_ot_h = float(np.clip(0.515 + 0.04 * (lam_h_reg - lam_a_reg), 0.44, 0.59))
    p_ml_h = p_reg_h + p_reg_t * p_ot_h

    dist_diff_h, dist_tot, dist_h, dist_a = {}, {}, {}, {}
    p_h_win_over55, p_a_win_over55 = 0.0, 0.0
    for h in range(max_g + 1):
        for a in range(max_g + 1):
            p = float(mat_reg[h, a])
            if h != a:
                dist_diff_h[h - a] = dist_diff_h.get(h - a, 0.0) + p
                dist_tot[h + a] = dist_tot.get(h + a, 0.0) + p
                dist_h[h] = dist_h.get(h, 0.0) + p
                dist_a[a] = dist_a.get(a, 0.0) + p
                if h > a and (h + a) > 5.5:
                    p_h_win_over55 += p
                if a > h and (h + a) > 5.5:
                    p_a_win_over55 += p
            else:
                ph_ot, pa_ot = p * p_ot_h, p * (1.0 - p_ot_h)
                dist_diff_h[1] = dist_diff_h.get(1, 0.0) + ph_ot
                dist_diff_h[-1] = dist_diff_h.get(-1, 0.0) + pa_ot
                tot_ot = h + a + 1
                dist_tot[tot_ot] = dist_tot.get(tot_ot, 0.0) + p
                dist_h[h + 1] = dist_h.get(h + 1, 0.0) + ph_ot
                dist_h[h] = dist_h.get(h, 0.0) + pa_ot
                dist_a[a] = dist_a.get(a, 0.0) + ph_ot
                dist_a[a + 1] = dist_a.get(a + 1, 0.0) + pa_ot
                if tot_ot > 5.5:
                    p_h_win_over55 += ph_ot
                    p_a_win_over55 += pa_ot

    return {
        "p_ml_h": p_ml_h, "p_ml_a": 1.0 - p_ml_h,
        "p_reg_h": p_reg_h, "p_reg_t": p_reg_t, "p_reg_a": p_reg_a,
        "p_btts": p_btts, "p_ot_no": 1.0 - p_reg_t,
        "p_h_win_o55": p_h_win_over55, "p_a_win_o55": p_a_win_over55,
        "dist_diff_h": dist_diff_h, "dist_tot": dist_tot,
        "dist_h": dist_h, "dist_a": dist_a,
        "exp_h": sum(k * v for k, v in dist_h.items()),
        "exp_a": sum(k * v for k, v in dist_a.items()),
        "exp_tot": sum(k * v for k, v in dist_tot.items()),
    }


def prob_sp(mat, es_home, linea):
    return float(np.clip(sum(p for d, p in mat["dist_diff_h"].items() if ((d if es_home else -d) + linea) > 0), 0.02, 0.96))


def prob_ou(d, dir_, linea):
    return float(np.clip(sum(p for g, p in d.items() if (g > linea if dir_ == "Over" else g < linea)), 0.02, 0.96))


def analizar_libreta_equipo(logs, linea_tot):
    """Genera estadísticas y viñetas narrativas exactas estilo Libreta."""
    if not logs:
        return None
    n = len(logs)
    wins = sum(1 for x in logs if x["gano"])
    losses = n - wins

    # Racha actual desde el juego más reciente
    primero = logs[0]["gano"]
    racha = 0
    for x in logs:
        if x["gano"] == primero:
            racha += 1
        else:
            break

    home_g = [x for x in logs if x["es_home"]]
    away_g = [x for x in logs if not x["es_home"]]
    home_w = sum(1 for x in home_g if x["gano"])
    away_w = sum(1 for x in away_g if x["gano"])

    over_cnt = sum(1 for x in logs if x["tot"] > linea_tot)
    anoto_3m = sum(1 for x in logs if x["gf"] >= 3)
    anoto_4m = sum(1 for x in logs if x["gf"] >= 4)
    perm_2m = sum(1 for x in logs if x["ga"] <= 2)
    gano_2m = sum(1 for x in logs if x["dif"] >= 2)
    cerrados = sum(1 for x in logs if abs(x["dif"]) == 1)

    gf_sum = sum(x["gf"] for x in logs)
    ga_sum = sum(x["ga"] for x in logs)
    tot_sum = sum(x["tot"] for x in logs)
    gf_avg = gf_sum / n
    ga_avg = ga_sum / n
    tot_avg = tot_sum / n
    gf_l3 = sum(x["gf"] for x in logs[:3]) / min(3, n)

    return {
        "n": n, "wins": wins, "losses": losses,
        "racha_tipo": "G" if primero else "P", "racha_len": racha,
        "home_w": home_w, "home_n": len(home_g),
        "away_w": away_w, "away_n": len(away_g),
        "over_cnt": over_cnt, "anoto_3m": anoto_3m, "anoto_4m": anoto_4m,
        "perm_2m": perm_2m, "gano_2m": gano_2m, "cerrados": cerrados,
        "gf_sum": gf_sum, "ga_sum": ga_sum, "dif_sum": gf_sum - ga_sum, "tot_sum": tot_sum,
        "gf_avg": gf_avg, "ga_avg": ga_avg, "dif_avg": (gf_sum - ga_sum) / n, "tot_avg": tot_avg,
        "gf_l3": gf_l3,
    }


def render_libreta_html(ht, at, logs_eq, eq_sel, es_home_sel, linea_tot, patrones_partido):
    st_eq = analizar_libreta_equipo(logs_eq, linea_tot)
    if not st_eq:
        return "<div class='libreta-card'>Sin historial reciente disponible para este equipo.</div>"

    nom_full = NHL_TEAMS_FULL.get(eq_sel, eq_sel)
    rol_txt = "Local · últimos 10 partidos" if es_home_sel else "Visita · últimos 10 partidos"
    n = st_eq["n"]

    patrones_html = "".join(f"<div style='margin:2px 0;'>{p}</div>" for p in patrones_partido) if patrones_partido else "<div style='color:#c7bfb3;'>Partido parejo sin tendencia extrema dominante.</div>"

    bullets = []
    if st_eq["racha_len"] >= 2:
        if st_eq["racha_tipo"] == "G":
            bullets.append(f"Viene de <span class='hl-green'>{st_eq['racha_len']} victorias seguidas</span>.")
        else:
            bullets.append(f"Viene de <span class='hl-pink'>{st_eq['racha_len']} derrotas seguidas</span>.")

    rec_cls = "hl-green" if st_eq["wins"] >= 7 else ("hl-pink" if st_eq["wins"] <= 3 else "")
    rec_span = f"<span class='{rec_cls}'>{st_eq['wins']}-{st_eq['losses']}</span>" if rec_cls else f"<b>{st_eq['wins']}-{st_eq['losses']}</b>"
    bullets.append(f"Récord en los últimos {n}: {rec_span}.")

    if st_eq["home_n"] > 0:
        h_hl = f"<span class='hl-yellow'>{st_eq['home_w']} de {st_eq['home_n']} ganados</span>" if st_eq["home_w"] / st_eq["home_n"] >= 0.7 else f"{st_eq['home_w']} de {st_eq['home_n']} ganados"
        bullets.append(f"En casa: {h_hl}.")
    if st_eq["away_n"] > 0:
        a_hl = f"<span class='hl-yellow'>{st_eq['away_w']} de {st_eq['away_n']} ganados</span>" if st_eq["away_w"] / st_eq["away_n"] >= 0.7 else f"{st_eq['away_w']} de {st_eq['away_n']} ganados"
        bullets.append(f"De visita: {a_hl}.")

    tend_tot = "tendencia alta" if st_eq["over_cnt"] >= 7 else ("tendencia baja" if st_eq["over_cnt"] <= 3 else "equilibrado")
    bullets.append(f"{st_eq['over_cnt']} de {n} pasaron de {linea_tot:.1f} goles (la línea de este partido: {tend_tot}).")

    if st_eq["anoto_4m"] >= 5:
        bullets.append(f"<span class='hl-green'>Anotó 4 o más goles en {st_eq['anoto_4m']} de {n}</span>.")
    elif st_eq["anoto_3m"] >= 6:
        bullets.append(f"<span class='hl-green'>Anotó 3 o más goles en {st_eq['anoto_3m']} de {n}</span>.")

    if st_eq["perm_2m"] >= 5:
        bullets.append(f"<span class='hl-green'>Permitió 2 goles o menos en {st_eq['perm_2m']} de {n}</span>.")

    if st_eq["gano_2m"] >= 4:
        bullets.append(f"<span class='hl-green'>Ganó por 2 o más en {st_eq['gano_2m']} de {n}</span>.")

    diff_l3 = st_eq["gf_l3"] - st_eq["gf_avg"]
    if diff_l3 >= 0.5:
        bullets.append(f"Ofensiva <span class='hl-yellow'>en alza</span>: {st_eq['gf_l3']:.1f} goles en los últimos 3 contra {st_eq['gf_avg']:.1f} de promedio.")
    elif diff_l3 <= -0.5:
        bullets.append(f"Ofensiva <span class='hl-pink'>a la baja</span>: {st_eq['gf_l3']:.1f} goles en los últimos 3 contra {st_eq['gf_avg']:.1f} de promedio.")

    bullets.append(f"Promedio: anota <b>{st_eq['gf_avg']:.1f}</b> y permite <b>{st_eq['ga_avg']:.1f}</b>.")
    bullets_html = "".join(f"<div class='lib-bullet'>✎ {b}</div>" for b in bullets)

    rows_html = []
    for i, g in enumerate(logs_eq):
        j_lbl = "Último" if i == 0 else f"Hace {i + 1}"
        res_b = "<span class='badge-g'>G</span>" if g["gano"] else "<span class='badge-p'>P</span>"
        dif_str = f"{g['dif']:+d}"
        dif_cell = f"<span class='badge-y'>{dif_str}</span>" if abs(g["dif"]) == 1 else dif_str
        tot_cell = f"<span class='badge-y'>{g['tot']}</span>" if g["tot"] > linea_tot else f"{g['tot']}"
        rows_html.append(
            f"<tr><td>{j_lbl}</td><td>{g['rival_txt']}</td><td>{res_b}</td>"
            f"<td>{g['gf']}-{g['ga']}</td><td>{dif_cell}</td><td>{tot_cell}</td></tr>"
        )

    tabla_html = "".join(rows_html)
    return (
        f"<div class='libreta-card'>"
        f"<div class='lib-title'>📒 Libreta · {short_lbl(ht)} vs {short_lbl(at)}</div>"
        f"<div class='lib-sub'>Últimos {n} partidos reales de cada equipo. Línea de total usada: {linea_tot:.1f} goles (la de la IA).</div>"
        f"<div class='lib-repeat'><div class='lib-repeat-hdr'>Lo que se repite en este partido</div>{patrones_html}</div>"
        f"<div class='lib-team-hdr'>"
        f"<div class='lib-avatar'>{short_lbl(eq_sel)}</div>"
        f"<div><div class='lib-team-name'>{nom_full}</div><div class='lib-sub' style='margin:0;'>{rol_txt}</div></div>"
        f"</div>"
        f"{bullets_html}"
        f"<div class='lib-legend'><span class='hl-yellow'>amarillo</span> = patrón / pasa la línea / partido cerrado (1 gol) &nbsp; "
        f"<span class='hl-green'>verde</span> = racha ganadora &nbsp; <span class='hl-pink'>rosa</span> = racha perdedora</div>"
        f"<table class='lib-table'>"
        f"<thead><tr><th>Juego</th><th>Rival</th><th>Res.</th><th>Marcador</th><th>Dif.</th><th>Total</th></tr></thead>"
        f"<tbody>{tabla_html}"
        f"<tr class='lib-foot-row'><td colspan='3'>SUMA {n} juegos</td><td>{st_eq['gf_sum']}-{st_eq['ga_sum']}</td><td>{st_eq['dif_sum']:+d}</td><td>{st_eq['tot_sum']}</td></tr>"
        f"<tr><td colspan='3' style='color:#c7bfb3;'>Promedio por juego</td><td>{st_eq['gf_avg']:.1f}-{st_eq['ga_avg']:.1f}</td><td>{st_eq['dif_avg']:+.1f}</td><td>{st_eq['tot_avg']:.1f}</td></tr>"
        f"</tbody></table>"
        f"<div class='lib-note'>Salen de los marcadores reales de la temporada que usa el modelo. Son tendencias, no garantías: úsalas junto con el pick, las lesiones y la cuota justa.</div>"
        f"</div>"
    )


def evaluar_resultado_pick(pick_info, juego):
    if not juego["terminado"] or juego["home_score"] is None or juego["away_score"] is None:
        return None, None
    hs, as_ = int(juego["home_score"]), int(juego["away_score"])
    went_ot = bool(juego["went_ot"])
    reg_h = min(hs, as_) if went_ot else hs
    reg_a = min(hs, as_) if went_ot else as_
    marc = f"{short_lbl(juego['home'])} {hs}-{as_} {short_lbl(juego['away'])}" + (" (TE)" if went_ot else "")

    k = pick_info["eval_key"]
    v = pick_info["eval_val"]
    if k == "ml_h": ok = hs > as_
    elif k == "ml_a": ok = as_ > hs
    elif k == "sp_h": ok = (hs - as_ + v) > 0
    elif k == "sp_a": ok = (as_ - hs + v) > 0
    elif k == "over_tot": ok = (hs + as_) > v
    elif k == "under_tot": ok = (hs + as_) < v
    elif k == "h_o55": ok = (hs > as_) and ((hs + as_) > 5.5)
    elif k == "a_o55": ok = (as_ > hs) and ((hs + as_) > 5.5)
    elif k == "reg_h": ok = reg_h > reg_a
    elif k == "reg_a": ok = reg_a > reg_h
    elif k == "btts": ok = (reg_h >= 1 and reg_a >= 1)
    elif k == "ot_no": ok = (not went_ot)
    elif k == "h_over": ok = hs > v
    elif k == "a_over": ok = as_ > v
    else: return None, None
    return ("✅ GANADA" if ok else "❌ PERDIDA"), marc


# --- ESTADO DEL BOLETO COMBINADO ---
if "nhl_boleto" not in st.session_state:
    st.session_state["nhl_boleto"] = []

# --- BARRA LATERAL ---
hoy_mx = (datetime.utcnow() - timedelta(hours=6)).date()

with st.sidebar:
    st.header("Configuración NHL")
    fecha_sel = st.date_input(
        "Jornada (Hoy, Mañana o Pasada)",
        value=hoy_mx,
        min_value=hoy_mx - timedelta(days=45),
        max_value=hoy_mx + timedelta(days=3),
    )
    fecha_str = fecha_sel.strftime("%Y-%m-%d")
    es_pasada = (fecha_sel < hoy_mx)

    modo_pick = st.radio(
        "Estrategia del Pick Sugerido",
        ["Alta Probabilidad (75%–82% real)", "Valor Equilibrado (55%–70%)"],
        index=0,
        help="Alta Probabilidad exige confluencia entre el modelo IA y la Libreta L10 en mercados seguros."
    )
    bank_total = st.number_input("Tu Bankroll ($ MXN)", min_value=100, value=1000, step=100)

    if st.button("Actualizar datos y lesiones"):
        st.cache_data.clear()
        st.rerun()

    # BOLETO ACTIVO EN BARRA LATERAL
    st.divider()
    st.subheader(f"🧾 Tu Boleto ({len(st.session_state['nhl_boleto'])})")
    if st.session_state["nhl_boleto"]:
        p_tot, c_tot = 1.0, 1.0
        for bi, b in enumerate(st.session_state["nhl_boleto"]):
            p_tot *= (b["prob"] / 100.0)
            c_tot *= b["cuota"]
            st.caption(f"**{bi+1}. {b['partido']}** · {b['pick']} ({b['prob']:.1f}% @ `{b['cuota']:.2f}x`)")
        ev_b = ((p_tot * c_tot) - 1.0) * 100.0
        stake_sug = round(bank_total * (kelly_pct_bank(p_tot * 100, c_tot) / 100.0), 0)
        st.metric("Cuota Parlay", f"{c_tot:.2f}x", delta=f"Prob real: {p_tot*100:.1f}%")
        st.metric("Valor (+EV)", f"{ev_b:+.1f}%", delta=f"Sugerido: ${stake_sug:,.0f} MXN" if stake_sug > 0 else "Cuota justa/cara")
        if st.button("Limpiar boleto"):
            st.session_state["nhl_boleto"] = []
            st.rerun()
    else:
        st.caption("Pícale a `+ Boleto` en cualquier partido para ir armando tu parlay combinado.")

# --- CARGA DE DATOS DEL DÍA ---
juegos_dia, fuente_cal = obtener_partidos_nhl(fecha_str)
if not juegos_dia:
    st.warning(f"No hay partidos de NHL programados para el **{fecha_str}**. Cambia la fecha en la barra lateral.")
    st.stop()

ayer_str = (fecha_sel - timedelta(days=1)).strftime("%Y-%m-%d")
juegos_ayer, _ = obtener_partidos_nhl(ayer_str)
b2b_set = {x["home"] for x in juegos_ayer} | {x["away"] for x in juegos_ayer}

standings = obtener_standings_nhl(ayer_str, not es_pasada)
espn_odds = obtener_momios_espn_nhl(fecha_str) if not es_pasada else {}
lesionados_map = obtener_lesionados_por_equipo() if not es_pasada else {}

equipos_hoy = tuple(sorted({j["home"] for j in juegos_dia} | {j["away"] for j in juegos_dia}))
l10_map = cargar_l10_equipos(equipos_hoy, fecha_str)
liga_gf = float(np.mean([v["gf_pg"] for v in standings.values()])) if standings else 3.05

# --- PROCESAR CADA PARTIDO ---
partidos_analizados = []
for j in juegos_dia:
    ht, at = j["home"], j["away"]
    logs_h = l10_map.get(ht, [])
    logs_a = l10_map.get(at, [])
    lib_h = analizar_libreta_equipo(logs_h, 6.0)
    lib_a = analizar_libreta_equipo(logs_a, 6.0)

    st_h = standings.get(ht, {"gf_pg": liga_gf, "ga_pg": liga_gf})
    st_a = standings.get(at, {"gf_pg": liga_gf, "ga_pg": liga_gf})

    # Mezcla calibrada: 45% temporada + 40% L10 real + 15% L3 reciente
    h_gf_l10 = lib_h["gf_avg"] if lib_h else st_h["gf_pg"]
    h_ga_l10 = lib_h["ga_avg"] if lib_h else st_h["ga_pg"]
    h_gf_l3  = lib_h["gf_l3"] if lib_h else h_gf_l10

    a_gf_l10 = lib_a["gf_avg"] if lib_a else st_a["gf_pg"]
    a_ga_l10 = lib_a["ga_avg"] if lib_a else st_a["ga_pg"]
    a_gf_l3  = lib_a["gf_l3"] if lib_a else a_gf_l10

    h_att = 0.45 * st_h["gf_pg"] + 0.40 * h_gf_l10 + 0.15 * h_gf_l3
    h_def = 0.50 * st_h["ga_pg"] + 0.50 * h_ga_l10
    a_att = 0.45 * st_a["gf_pg"] + 0.40 * a_gf_l10 + 0.15 * a_gf_l3
    a_def = 0.50 * st_a["ga_pg"] + 0.50 * a_ga_l10

    lam_h = (h_att * a_def) / max(2.2, liga_gf) * 1.045 * 0.962
    lam_a = (a_att * h_def) / max(2.2, liga_gf) * 0.965 * 0.962

    # Ajuste B2B
    h_b2b, a_b2b = ht in b2b_set, at in b2b_set
    if h_b2b and not a_b2b:
        lam_h *= 0.95; lam_a *= 1.05
    elif a_b2b and not h_b2b:
        lam_a *= 0.94; lam_h *= 1.05

    # Ajuste suave por bajas confirmadas (lesionados fuera)
    inj_h = lesionados_map.get(ht, [])
    inj_a = lesionados_map.get(at, [])
    out_h = sum(1 for x in inj_h if x["es_fuera"])
    out_a = sum(1 for x in inj_a if x["es_fuera"])
    lam_h = max(1.3, lam_h - min(0.22, out_h * 0.04))
    lam_a = max(1.3, lam_a - min(0.22, out_a * 0.04))

    # Ancla suave con Over/Under en vivo de ESPN si existe
    eo = espn_odds.get((at, ht))
    if eo and eo.get("over_under"):
        ou_reg = max(4.2, float(eo["over_under"]) - 0.22)
        tot_r = lam_h + lam_a
        if tot_r > 0:
            fac = (0.72 * tot_r + 0.28 * ou_reg) / tot_r
            lam_h *= fac; lam_a *= fac

    lam_h = float(np.clip(lam_h, 1.35, 4.7))
    lam_a = float(np.clip(lam_a, 1.35, 4.7))
    mat = construir_matriz_nhl(lam_h, lam_a)

    # Línea de total dinámica de la IA (5.5, 6.5 o 7.5)
    linea_tot_ia = 6.5 if mat["exp_tot"] >= 6.05 else 5.5
    if mat["exp_tot"] >= 7.1:
        linea_tot_ia = 7.5

    # Detectar favorito y mercados principales (orden exacto de la captura)
    fav_es_h = mat["p_ml_h"] >= mat["p_ml_a"]
    fav_code = short_lbl(ht if fav_es_h else at)
    dog_code = short_lbl(at if fav_es_h else ht)

    mercados_main = [
        {"label": f"{short_lbl(ht)} gana (ML)", "prob": round(mat["p_ml_h"]*100, 1),
         "cuota_def": americano_a_dec(eo.get("home_ml") if eo else None), "eval_key": "ml_h", "eval_val": 0},
        {"label": f"{short_lbl(at)} gana (ML)", "prob": round(mat["p_ml_a"]*100, 1),
         "cuota_def": americano_a_dec(eo.get("away_ml") if eo else None), "eval_key": "ml_a", "eval_val": 0},
        {"label": f"{fav_code} -1.5", "prob": round(prob_sp(mat, fav_es_h, -1.5)*100, 1),
         "cuota_def": None, "eval_key": "sp_h" if fav_es_h else "sp_a", "eval_val": -1.5},
        {"label": f"{dog_code} +1.5", "prob": round(prob_sp(mat, not fav_es_h, +1.5)*100, 1),
         "cuota_def": None, "eval_key": "sp_a" if fav_es_h else "sp_h", "eval_val": +1.5},
        {"label": f"Over {linea_tot_ia:.1f}", "prob": round(prob_ou(mat["dist_tot"], "Over", linea_tot_ia)*100, 1),
         "cuota_def": None, "eval_key": "over_tot", "eval_val": linea_tot_ia},
        {"label": f"Under {linea_tot_ia:.1f}", "prob": round(prob_ou(mat["dist_tot"], "Under", linea_tot_ia)*100, 1),
         "cuota_def": None, "eval_key": "under_tot", "eval_val": linea_tot_ia},
        {"label": f"{fav_code} gana + Over 5.5", "prob": round((mat["p_h_win_o55"] if fav_es_h else mat["p_a_win_o55"])*100, 1),
         "cuota_def": None, "eval_key": "h_o55" if fav_es_h else "a_o55", "eval_val": 5.5},
    ]

    # Más mercados (60 min, totales por equipo, ambos anotan, tiempo extra, alternativas seguras)
    mercados_extra = [
        {"label": f"{fav_code} +1.5 (Colchón favorito)", "prob": round(prob_sp(mat, fav_es_h, +1.5)*100, 1),
         "eval_key": "sp_h" if fav_es_h else "sp_a", "eval_val": +1.5, "tag": "ALTA PROB · PUCK LINE +1.5"},
        {"label": f"Over 4.5 goles (Alt)", "prob": round(prob_ou(mat["dist_tot"], "Over", 4.5)*100, 1),
         "eval_key": "over_tot", "eval_val": 4.5, "tag": "ALTA PROB · TOTAL ALT"},
        {"label": f"{short_lbl(ht)} ↑ 1.5 goles", "prob": round(prob_ou(mat["dist_h"], "Over", 1.5)*100, 1),
         "eval_key": "h_over", "eval_val": 1.5, "tag": "ALTA PROB · GOLES EQUIPO"},
        {"label": f"{short_lbl(at)} ↑ 1.5 goles", "prob": round(prob_ou(mat["dist_a"], "Over", 1.5)*100, 1),
         "eval_key": "a_over", "eval_val": 1.5, "tag": "ALTA PROB · GOLES EQUIPO"},
        {"label": f"Tiempo Extra: NO (60 min)", "prob": round(mat["p_ot_no"]*100, 1),
         "eval_key": "ot_no", "eval_val": 0, "tag": "ALTA PROB · SIN TIEMPO EXTRA"},
        {"label": f"Ambos anotan: SÍ (60 min)", "prob": round(mat["p_btts"]*100, 1),
         "eval_key": "btts", "eval_val": 0, "tag": "ALTA PROB · AMBOS ANOTAN"},
        {"label": f"{short_lbl(ht)} gana en 60 min (1x2)", "prob": round(mat["p_reg_h"]*100, 1),
         "eval_key": "reg_h", "eval_val": 0, "tag": "60 MINUTOS"},
        {"label": f"{short_lbl(at)} gana en 60 min (1x2)", "prob": round(mat["p_reg_a"]*100, 1),
         "eval_key": "reg_a", "eval_val": 0, "tag": "60 MINUTOS"},
        {"label": f"{short_lbl(ht)} ↑ 2.5 goles", "prob": round(prob_ou(mat["dist_h"], "Over", 2.5)*100, 1),
         "eval_key": "h_over", "eval_val": 2.5, "tag": "TOTAL EQUIPO"},
        {"label": f"{short_lbl(at)} ↑ 2.5 goles", "prob": round(prob_ou(mat["dist_a"], "Over", 2.5)*100, 1),
         "eval_key": "a_over", "eval_val": 2.5, "tag": "TOTAL EQUIPO"},
    ]

    # Detectar patrones que se repiten (Libreta)
    patrones = []
    lib_h_fin = analizar_libreta_equipo(logs_h, linea_tot_ia)
    lib_a_fin = analizar_libreta_equipo(logs_a, linea_tot_ia)
    if lib_h_fin and lib_h_fin["home_n"] >= 3 and lib_h_fin["home_w"] / lib_h_fin["home_n"] >= 0.75:
        patrones.append(f"<span class='hl-green'>{short_lbl(ht)} es fuerte en casa</span> ({lib_h_fin['home_w']}/{lib_h_fin['home_n']}).")
    if lib_a_fin and lib_a_fin["away_n"] >= 3 and lib_a_fin["away_w"] / lib_a_fin["away_n"] >= 0.75:
        patrones.append(f"<span class='hl-green'>{short_lbl(at)} gana fuera</span> ({lib_a_fin['away_w']}/{lib_a_fin['away_n']}).")
    if lib_h_fin and lib_a_fin and (lib_h_fin["over_cnt"] >= 6 and lib_a_fin["over_cnt"] >= 6):
        patrones.append(f"<span class='hl-yellow'>Ambos superan {linea_tot_ia:.1f} goles</span> ({lib_h_fin['over_cnt']}/10 y {lib_a_fin['over_cnt']}/10).")
    if h_b2b and not a_b2b:
        patrones.append(f"<span class='hl-pink'>{short_lbl(ht)} juega Back-to-Back</span> (jugó ayer).")
    elif a_b2b and not h_b2b:
        patrones.append(f"<span class='hl-pink'>{short_lbl(at)} juega Back-to-Back</span> (jugó ayer).")

    # Elegir Apuesta Sugerida según modo
    if modo_pick.startswith("Alta Probabilidad"):
        # Buscar jugada en rango real 74%–85% respaldada por L10 (sin bajar a cuotas inútiles de 1.05x)
        cands_seg = [m for m in mercados_extra[:5] if 74.0 <= m["prob"] <= 85.0]
        if not cands_seg:
            cands_seg = [m for m in mercados_extra[:6] if m["prob"] >= 72.0]
        pick_sug = max(cands_seg, key=lambda x: x["prob"] - (12.0 if x["prob"] > 86.0 else 0.0)) if cands_seg else mercados_main[0]
        cuota_min = round(cuota_justa(pick_sug["prob"]) * 1.03, 2)
        tag_sug = pick_sug.get("tag", "ALTA PROBABILIDAD · CONFLUENCIA IA + L10")
        desc_sug = (
            f"La IA proyecta {pick_sug['prob']:.1f}% de cumplimiento real en este escenario "
            f"(marcador esperado {short_lbl(ht)} {mat['exp_h']:.2f} - {mat['exp_a']:.2f} {short_lbl(at)}). "
            f"Úsala derecha o combínala máximo con 1 pick más; juégala solo si tu casa paga {cuota_min:.2f} o más."
        )
    else:
        p_fav_ml = max(mat["p_ml_h"], mat["p_ml_a"]) * 100.0
        if p_fav_ml >= 63.0:
            pick_sug = mercados_main[2]  # Fav -1.5
            tag_sug = "MUY FAVORITO · PUCK LINE -1.5"
            cuota_min = round(cuota_justa(pick_sug["prob"]) * 1.03, 2)
            desc_sug = (
                f"{fav_code} gana {p_fav_ml:.1f}%, pero su ML paga poco. "
                f"Ganar por 2 o más tiene {pick_sug['prob']:.1f}% y paga mucho mejor. "
                f"Escribe la cuota de Draftea arriba para validar si tiene valor real."
            )
        else:
            pick_sug = mercados_main[0] if fav_es_h else mercados_main[1]
            tag_sug = "PICK PRINCIPAL · MONEY LINE"
            cuota_min = round(cuota_justa(pick_sug["prob"]) * 1.03, 2)
            desc_sug = (
                f"Partido competitivo donde {fav_code} tiene ventaja estructural ({pick_sug['prob']:.1f}%). "
                f"Evita arriesgar el -1.5 y busca valor solo si tu casa paga {cuota_min:.2f} o más."
            )

    # Señal verde de dominio
    senales_verdes = []
    if h_att > a_att + 0.35 and h_def < a_def - 0.25:
        senales_verdes.append(f"{short_lbl(ht)} domina ataque + defensa")
    elif a_att > h_att + 0.35 and a_def < h_def - 0.25:
        senales_verdes.append(f"{short_lbl(at)} domina ataque + defensa")
    elif fav_es_h:
        senales_verdes.append(f"{short_lbl(ht)} favorito en casa ({mat['p_ml_h']*100:.0f}%)")
    else:
        senales_verdes.append(f"{short_lbl(at)} favorito de visita ({mat['p_ml_a']*100:.0f}%)")

    if j["terminado"] and j["home_score"] is not None:
        titulo_tab = f"{short_lbl(ht)} {j['home_score']}-{j['away_score']} {short_lbl(at)}"
    else:
        titulo_tab = f"{short_lbl(ht)} vs {short_lbl(at)} ({j['hora']})"

    partidos_analizados.append({
        "titulo": titulo_tab, "juego": j, "ht": ht, "at": at,
        "mat": mat, "linea_tot": linea_tot_ia,
        "mercados_main": mercados_main, "mercados_extra": mercados_extra,
        "pick_sug": pick_sug, "tag_sug": tag_sug, "desc_sug": desc_sug, "cuota_min": cuota_min,
        "senales_verdes": senales_verdes, "inj_h": inj_h, "inj_a": inj_a,
        "logs_h": logs_h, "logs_a": logs_a, "patrones": patrones,
    })

# --- ENCABEZADO Y SELECTOR DE PARTIDO ---
st.title("🏒 IA NHL · Tarjeta de Valor y Libreta L10")
st.caption(f"Jornada **{fecha_str}** · {len(partidos_analizados)} partidos ({fuente_cal}) · Modo: **{modo_pick}**")

# Resumen rápido de auditoría si es fecha pasada
if any(p["juego"]["terminado"] for p in partidos_analizados):
    gan_d, per_d = 0, 0
    for p in partidos_analizados:
        est, _ = evaluar_resultado_pick(p["pick_sug"], p["juego"])
        if est == "✅ GANADA": gan_d += 1
        elif est == "❌ PERDIDA": per_d += 1
    if (gan_d + per_d) > 0:
        st.success(f"Auditoría de picks sugeridos ({fecha_str}): **{gan_d} de {gan_d + per_d} ganados ({gan_d/(gan_d+per_d)*100:.1f}%)**")

# Selector visual de partido de la cartelera
titulos = [p["titulo"] for p in partidos_analizados]
sel_idx = st.selectbox("Elige el partido a analizar:", range(len(titulos)), format_func=lambda i: titulos[i])
P = partidos_analizados[sel_idx]

vista_sel = st.radio("Vista", ["📊 Tarjeta de Partido y Valor", "📒 Libreta (Últimos 10 Partidos)"], horizontal=True, label_visibility="collapsed")

# ==========================================================
# VISTA 1: TARJETA DEL PARTIDO (ESTILO CAPTURA 2)
# ==========================================================
if vista_sel.startswith("📊"):
    ht, at, mat = P["ht"], P["at"], P["mat"]
    j = P["juego"]
    est_sug, marc_real = evaluar_resultado_pick(P["pick_sug"], j)

    # Encabezado de la tarjeta
    marc_hdr = f"<div class='proj-pill'>Final: {marc_real}</div>" if marc_real else f"<div class='proj-pill'>Proy {mat['exp_h']:.2f} - {mat['exp_a']:.2f} · Total {mat['exp_tot']:.2f}</div>"
    st.markdown(
        f"<div class='match-card'>"
        f"<div class='match-header'>"
        f"<div><div class='team-code'>{short_lbl(ht)}</div><div class='team-sub'>LOCAL · {j['hora']}</div></div>"
        f"<div style='color:#9aa0a6;font-weight:700;font-size:13px;'>VS</div>"
        f"<div style='text-align:right;'><div class='team-code'>{short_lbl(at)}</div><div class='team-sub'>VISITA</div>{marc_hdr}</div>"
        f"</div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    def render_fila_mercado(m, idx_key, es_extra=False):
        justa = cuota_justa(m["prob"])
        c_add, c_bar, c_pct, c_inp = st.columns([0.65, 4.4, 1.1, 1.25])

        key_cuota = f"cuota_{fecha_str}_{ht}_{at}_{idx_key}"
        default_c = float(m["cuota_def"]) if m.get("cuota_def") else justa

        with c_inp:
            cuota_usr = st.number_input(
                "cuota", min_value=1.01, max_value=25.0, value=round(default_c, 2),
                step=0.01, format="%.2f", key=key_cuota, label_visibility="collapsed"
            )

        ev_pct = ((m["prob"] / 100.0) * cuota_usr - 1.0) * 100.0
        fill_cls = "bar-fill-high" if m["prob"] >= 75.0 else "bar-fill"
        est_r, _ = evaluar_resultado_pick(m, j)
        badge_r = f" &nbsp; <b style='color:#4ade80;'>{est_r}</b>" if est_r == "✅ GANADA" else (f" &nbsp; <b style='color:#f87171;'>{est_r}</b>" if est_r == "❌ PERDIDA" else "")

        with c_add:
            if st.button("＋", key=f"add_{fecha_str}_{ht}_{at}_{idx_key}", help="Agregar al boleto"):
                st.session_state["nhl_boleto"].append({
                    "partido": f"{short_lbl(ht)} vs {short_lbl(at)}",
                    "pick": m["label"], "prob": m["prob"], "cuota": cuota_usr
                })
                st.toast(f"Agregado al boleto: {m['label']}")
                st.rerun()

        with c_bar:
            st.markdown(
                f"<div class='bar-wrap'>"
                f"<div><span class='bar-title'>{m['label']}</span><span class='bar-fair'>justa {justa:.2f}</span>{badge_r}</div>"
                f"<div class='bar-track'><div class='{fill_cls}' style='width:{min(100, m['prob']):.1f}%;'></div></div>"
                f"</div>",
                unsafe_allow_html=True,
            )

        with c_pct:
            ev_html = f"<div class='ev-pos'>+{ev_pct:.1f}% EV</div>" if ev_pct >= 0.5 else (f"<div class='ev-neg'>{ev_pct:.1f}%</div>" if cuota_usr != round(justa, 2) else "")
            st.markdown(f"<div class='pct-txt'>{m['prob']:.1f}%</div>{ev_html}", unsafe_allow_html=True)

    # Mercados principales
    for i_m, m in enumerate(P["mercados_main"]):
        render_fila_mercado(m, f"main_{i_m}")

    # Desplegable: Más mercados (60 min, totales por equipo, ambos anotan, tiempo extra)
    with st.expander("▶ MÁS MERCADOS (60 MIN · TOTALES POR EQUIPO · AMBOS ANOTAN · ALTA PROBABILIDAD)"):
        for i_e, me in enumerate(P["mercados_extra"]):
            render_fila_mercado(me, f"ext_{i_e}", es_extra=True)

    # Caja verde de Apuesta Sugerida + % del Bank + Botón + BOLETO
    ps = P["pick_sug"]
    k_sug = kelly_pct_bank(ps["prob"], P["cuota_min"]) or 2.5
    est_badge = f" · {est_sug}" if est_sug else ""
    st.markdown(
        f"<div class='suggest-box'>"
        f"<div class='suggest-top'>"
        f"<div><div class='suggest-tag'>{P['tag_sug']}{est_badge}</div><div class='suggest-pick'>{ps['label']}</div></div>"
        f"<div class='suggest-pct'>{ps['prob']:.1f}%</div>"
        f"</div>"
        f"<div class='suggest-desc'>{P['desc_sug']}</div>"
        f"<div class='suggest-foot'>"
        f"<div><div style='font-size:11px;font-weight:700;color:#86efac;letter-spacing:0.8px;'>APUESTA SUGERIDA · SOLO CON VALOR</div>"
        f"<div style='font-size:12px;color:#c8dfd0;'>Modelo {ps['prob']:.1f}% · juégala solo si tu casa paga <b>{P['cuota_min']:.2f}</b> o más</div></div>"
        f"<div class='bank-badge'>{k_sug:.1f}% del bank (${bank_total * k_sug / 100:,.0f})</div>"
        f"</div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    col_sp, col_btn = st.columns([4.5, 1.3])
    with col_btn:
        if st.button("＋ BOLETO (Sugerida)", type="primary", use_container_width=True):
            st.session_state["nhl_boleto"].append({
                "partido": f"{short_lbl(ht)} vs {short_lbl(at)}",
                "pick": ps["label"], "prob": ps["prob"], "cuota": P["cuota_min"]
            })
            st.toast(f"Sugerida agregada: {ps['label']}")
            st.rerun()

    # Chips de dominio y lesionados (igual a la parte inferior de la captura)
    chips_html = "".join(f"<span class='chip-green'>{s}</span>" for s in P["senales_verdes"])
    for inj in P["inj_h"][:7]:
        chips_html += f"<span class='chip-inj'>{short_lbl(ht)} · {inj['nombre']} ({inj['pos']}) {inj['estado']}</span>"
    for inj in P["inj_a"][:7]:
        chips_html += f"<span class='chip-inj'>{short_lbl(at)} · {inj['nombre']} ({inj['pos']}) {inj['estado']}</span>"
    if not P["inj_h"] and not P["inj_a"] and not es_pasada:
        chips_html += "<span class='chip-green'>Sin lesionados reportados en ESPN</span>"

    st.markdown(f"<div class='chips-row'>{chips_html}</div>", unsafe_allow_html=True)

# ==========================================================
# VISTA 2: LIBRETA · ÚLTIMOS 10 PARTIDOS (ESTILO CAPTURAS 1, 3 Y 4)
# ==========================================================
else:
    ht, at = P["ht"], P["at"]
    c_t1, c_t2 = st.columns(2)
    eq_key = f"lib_eq_{fecha_str}_{ht}_{at}"
    if eq_key not in st.session_state:
        st.session_state[eq_key] = ht

    with c_t1:
        if st.button(f"{short_lbl(ht)} (Local)", use_container_width=True,
                     type="primary" if st.session_state[eq_key] == ht else "secondary"):
            st.session_state[eq_key] = ht
            st.rerun()
    with c_t2:
        if st.button(f"{short_lbl(at)} (Visita)", use_container_width=True,
                     type="primary" if st.session_state[eq_key] == at else "secondary"):
            st.session_state[eq_key] = at
            st.rerun()

    eq_activo = st.session_state[eq_key]
    es_h_act = (eq_activo == ht)
    logs_act = P["logs_h"] if es_h_act else P["logs_a"]

    html_lib = render_libreta_html(
        ht, at, logs_act, eq_activo, es_h_act, P["linea_tot"], P["patrones"]
    )
    st.markdown(html_lib, unsafe_allow_html=True)
