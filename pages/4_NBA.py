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
from scipy.stats import norm, poisson

st.set_page_config(page_title="IA NBA · Parlay Combinado, SGP Props y Libreta L10", layout="wide")

# --- ESTILOS DARK + BARRAS VERDES + SGP AZUL + LIBRETA RAYADA (IDÉNTICO A NFL Y NHL) ---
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
}

NBA_TEAMS_FULL = {
    "ATL": "Atlanta Hawks", "BOS": "Boston Celtics", "BKN": "Brooklyn Nets",
    "CHA": "Charlotte Hornets", "CHI": "Chicago Bulls", "CLE": "Cleveland Cavaliers",
    "DAL": "Dallas Mavericks", "DEN": "Denver Nuggets", "DET": "Detroit Pistons",
    "GSW": "Golden State Warriors", "HOU": "Houston Rockets", "IND": "Indiana Pacers",
    "LAC": "Los Angeles Clippers", "LAL": "Los Angeles Lakers", "MEM": "Memphis Grizzlies",
    "MIA": "Miami Heat", "MIL": "Milwaukee Bucks", "MIN": "Minnesota Timberwolves",
    "NOP": "New Orleans Pelicans", "NYK": "New York Knicks", "OKC": "Oklahoma City Thunder",
    "ORL": "Orlando Magic", "PHI": "Philadelphia 76ers", "PHX": "Phoenix Suns",
    "POR": "Portland Trail Blazers", "SAC": "Sacramento Kings", "SAS": "San Antonio Spurs",
    "TOR": "Toronto Raptors", "UTA": "Utah Jazz", "WAS": "Washington Wizards",
}
TEAM_NAME_TO_NBA = {v: k for k, v in NBA_TEAMS_FULL.items()}
TEAM_NAME_TO_NBA["LA Clippers"] = "LAC"

ESTATUS_FUERA = {"out", "doubtful", "injured", "ir", "suspended", "inactive", "g league", "rest"}

MERCADOS_PROPS_NBA = [
    "Puntos (Jugador)",
    "Tiros de Campo (FGM)",
    "Rebotes (Jugador)",
    "Asistencias (Jugador)",
    "Triples (3PM)",
    "PRA (Pts+Reb+Ast)",
    "Reb + Ast (RA)",
    "Pts + Reb (PR)",
    "Pts + Ast (PA)",
]
MERCADOS_TOTALES_NBA = [
    "Puntos por Equipo",
    "Puntos Totales",
]
MERCADOS_RES_NBA = [
    "Money Line",
    "Spread",
]
TODOS_MERCADOS_NBA = MERCADOS_PROPS_NBA + MERCADOS_TOTALES_NBA + MERCADOS_RES_NBA

GRUPO_LABEL = {
    "PTS": "Puntos/FGM",
    "REB": "Rebotes",
    "AST": "Asistencias",
    "3PM": "Triples 3PM",
    "COMB": "Combinados (PRA/PR/PA/RA)",
    "EQG": "Puntos Equipo",
    "TOT": "Total Puntos",
    "RES": "ML/Spread",
}


def norm_nba_team(abbr):
    a = str(abbr or "").upper().strip()
    mapa = {
        "GS": "GSW", "NO": "NOP", "NY": "NYK", "SA": "SAS",
        "UTAH": "UTA", "WSH": "WAS", "PHO": "PHX", "BRK": "BKN",
        "CHO": "CHA", "NOR": "NOP",
    }
    return mapa.get(a, a)


def norm_name(nombre):
    s = unicodedata.normalize("NFKD", str(nombre or "")).encode("ascii", "ignore").decode("ascii")
    s = s.lower().replace(".", "").replace("'", "").replace("-", " ")
    s = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", s)
    return " ".join(s.split())


def clave_corta(nombre):
    partes = norm_name(nombre).split()
    return f"{partes[0][0]}_{partes[-1]}" if len(partes) >= 2 else norm_name(nombre)


def parse_float(val):
    try:
        if val is None:
            return 0.0
        s = str(val).strip()
        if not s or s in ("--", "-", "DNP"):
            return 0.0
        return float(s)
    except Exception:
        return 0.0


def parse_made(val):
    s = str(val or "").strip()
    if "-" in s:
        return parse_float(s.split("-")[0])
    return parse_float(s)


def iso_a_fecha_mx(iso_str):
    if not iso_str:
        return ""
    try:
        dt = datetime.fromisoformat(str(iso_str).replace("Z", "+00:00"))
        return (dt.replace(tzinfo=None) - timedelta(hours=6)).strftime("%Y-%m-%d")
    except Exception:
        return str(iso_str)[:10]


def iso_a_hora_cst(iso_str):
    if not iso_str:
        return "-"
    try:
        dt = datetime.fromisoformat(str(iso_str).replace("Z", "+00:00"))
        return (dt.replace(tzinfo=None) - timedelta(hours=6)).strftime("%I:%M %p")
    except Exception:
        return "-"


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
    """Curva Power-Vig calibrada a márgenes reales de Draftea / Caliente / FanDuel."""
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
    return "PK" if val == 0 else f"{val:+.1f}"


def http_get_json(url, params=None, timeout=10):
    r = requests.get(url, params=params, headers=BROWSER_HEADERS, timeout=timeout)
    r.raise_for_status()
    return r.json()


def resumen_grupos(legs):
    orden = ["PTS", "COMB", "REB", "AST", "3PM", "EQG", "TOT", "RES"]
    presentes = [GRUPO_LABEL[g] for g in orden if any(l.get("grupo") == g for l in legs)]
    return " + ".join(presentes) if presentes else "Props NBA"


# --- 1. APIS ESPN NBA (BLINDADAS CONTRA NULOS) ---
@st.cache_data(ttl=900, show_spinner=False)
def obtener_scoreboard_nba(fecha_str):
    try:
        data = http_get_json(
            "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard",
            params={"dates": fecha_str.replace("-", "")},
        )
    except Exception:
        return []

    juegos = []
    for ev in data.get("events", []):
        comp = (ev.get("competitions") or [{}])[0]
        if not isinstance(comp, dict):
            continue
        ht, at, h_id, a_id, hs, as_ = "", "", "", "", None, None
        for c in comp.get("competitors") or []:
            t_obj = c.get("team") if isinstance(c.get("team"), dict) else {}
            ab = norm_nba_team(t_obj.get("abbreviation", ""))
            tid = str(t_obj.get("id", ""))
            sc_raw = c.get("score")
            sc_val = int(sc_raw) if (sc_raw is not None and str(sc_raw).isdigit()) else None
            if c.get("homeAway") == "home":
                ht, h_id, hs = ab, tid, sc_val
            elif c.get("homeAway") == "away":
                at, a_id, as_ = ab, tid, sc_val
        if not ht or not at:
            continue

        st_type = ((ev.get("status") or {}).get("type") or {})
        st_state = str(st_type.get("state", "pre")).lower()
        terminado = (st_state == "post")
        en_vivo = (st_state == "in")

        odds_list = [x for x in (comp.get("odds") or []) if isinstance(x, dict)]
        od = odds_list[0] if odds_list else {}
        h_od = od.get("homeTeamOdds") if isinstance(od.get("homeTeamOdds"), dict) else {}
        a_od = od.get("awayTeamOdds") if isinstance(od.get("awayTeamOdds"), dict) else {}
        prov = od.get("provider") if isinstance(od.get("provider"), dict) else {}

        spread_home_fav = None
        if od.get("spread") is not None:
            try:
                sp_f = float(od["spread"])
                if h_od.get("favorite") is True:
                    spread_home_fav = abs(sp_f)
                elif a_od.get("favorite") is True:
                    spread_home_fav = -abs(sp_f)
                else:
                    spread_home_fav = -sp_f
            except Exception:
                spread_home_fav = None

        over_under = None
        if od.get("overUnder") is not None:
            try:
                over_under = float(od["overUnder"])
            except Exception:
                over_under = None

        juegos.append({
            "event_id": str(ev.get("id", "")),
            "home": ht, "away": at,
            "home_id": h_id, "away_id": a_id,
            "home_score": hs, "away_score": as_,
            "terminado": terminado, "en_vivo": en_vivo,
            "hora": iso_a_hora_cst(ev.get("date", "")),
            "spread_home_fav": spread_home_fav,
            "over_under": over_under,
            "home_ml": americano_a_dec(h_od.get("moneyLine")),
            "away_ml": americano_a_dec(a_od.get("moneyLine")),
            "home_sp_odds": americano_a_dec(h_od.get("spreadOdds")),
            "away_sp_odds": americano_a_dec(a_od.get("spreadOdds")),
            "over_odds": americano_a_dec(od.get("overOdds")),
            "under_odds": americano_a_dec(od.get("underOdds")),
            "fuente_odds": f"En vivo ({prov.get('name', 'ESPN')})" if od else "Modelo IA NBA",
        })
    return juegos


def _extraer_entries_espn(nodo, salida):
    if isinstance(nodo, dict):
        if "standings" in nodo and isinstance(nodo["standings"], dict):
            salida.extend(nodo["standings"].get("entries", []))
        for ch in nodo.get("children", []):
            _extraer_entries_espn(ch, salida)


@st.cache_data(ttl=3600, show_spinner=False)
def obtener_standings_nba():
    try:
        data = http_get_json("https://site.api.espn.com/apis/v2/sports/basketball/nba/standings")
    except Exception:
        return {}
    entries, eqs = [], {}
    _extraer_entries_espn(data, entries)
    for ent in entries:
        ab = norm_nba_team((ent.get("team") or {}).get("abbreviation", ""))
        if not ab:
            continue
        smap = {s.get("name"): s.get("value") for s in ent.get("stats", []) if isinstance(s, dict) and s.get("name")}
        w = int(float(smap.get("wins") or 0))
        l_ = int(float(smap.get("losses") or 0))
        gp = max(1.0, float(smap.get("gamesPlayed") or (w + l_) or 1.0))

        ppg = float(smap.get("avgPointsFor") or 0.0)
        oppg = float(smap.get("avgPointsAgainst") or 0.0)
        if ppg <= 50.0:
            pf_t = float(smap.get("pointsFor") or 0.0)
            ppg = (pf_t / gp) if pf_t > 100 else 113.5
        if oppg <= 50.0:
            pa_t = float(smap.get("pointsAgainst") or 0.0)
            oppg = (pa_t / gp) if pa_t > 100 else 113.5

        eqs[ab] = {"ppg": ppg, "oppg": oppg, "record": f"{w}-{l_}"}
    return eqs


@st.cache_data(ttl=1800, show_spinner=False)
def obtener_lesionados_nba():
    por_eq, por_nom = {}, {}
    try:
        data = http_get_json("https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries", timeout=15)
        for tblk in data.get("injuries", []):
            t_ab = norm_nba_team(TEAM_NAME_TO_NBA.get(tblk.get("displayName", ""), ""))
            for item in tblk.get("injuries", []):
                ath = item.get("athlete") if isinstance(item.get("athlete"), dict) else {}
                nom = ath.get("displayName") or ath.get("fullName") or ""
                if not nom:
                    continue
                eq = norm_nba_team((ath.get("team") or {}).get("abbreviation", "")) or t_ab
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


def _fetch_l10_nba_equipo(team_id, team_abbr, fecha_limite):
    if not team_id:
        return team_abbr, []
    try:
        data = http_get_json(
            f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/teams/{team_id}/schedule",
            timeout=9,
        )
        juegos = []
        for ev in data.get("events", []):
            comp = (ev.get("competitions") or [{}])[0]
            if not isinstance(comp, dict):
                continue
            st_type = (comp.get("status") or {}).get("type") or {}
            if not st_type.get("completed"):
                continue
            gdate = iso_a_fecha_mx(ev.get("date", ""))
            if not gdate or gdate >= fecha_limite:
                continue

            ht, at, hs, as_ = "", "", None, None
            for c in comp.get("competitors") or []:
                ab = norm_nba_team((c.get("team") or {}).get("abbreviation", ""))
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
            pf = hs if es_home else as_
            pa = as_ if es_home else hs
            rival = at if es_home else ht
            juegos.append({
                "event_id": str(ev.get("id", "")),
                "date": gdate,
                "es_home": es_home,
                "rival_txt": f"vs {rival}" if es_home else f"@ {rival}",
                "pf": pf, "pa": pa, "dif": pf - pa, "tot": pf + pa,
                "gano": pf > pa,
            })
        juegos.sort(key=lambda x: x["date"], reverse=True)
        return team_abbr, juegos[:10]
    except Exception:
        return team_abbr, []


@st.cache_data(ttl=1800, show_spinner="Descargando los últimos 10 partidos reales de cada equipo NBA...")
def cargar_l10_nba(equipos_ids_tuple, fecha_str):
    res = {}
    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(_fetch_l10_nba_equipo, tid, eq, fecha_str) for eq, tid in equipos_ids_tuple]
        for f in as_completed(futs):
            eq, logs = f.result()
            res[eq] = logs
    return res


# --- 2. MOTOR DE PROPS DE JUGADORES NBA (9 MERCADOS CON LIGHTGBM) ---
def _fetch_boxscore_rotacion(event_id, equipos_obj, max_jug):
    salida = {}
    if not event_id:
        return salida
    try:
        data = http_get_json(
            "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary",
            params={"event": event_id},
            timeout=9,
        )
        for tblk in (data.get("boxscore") or {}).get("players", []):
            t_ab = norm_nba_team((tblk.get("team") or {}).get("abbreviation", ""))
            if t_ab not in equipos_obj:
                continue
            stats_list = tblk.get("statistics") or []
            if not stats_list:
                continue
            labels = [str(x).upper() for x in (stats_list[0].get("labels") or [])]
            min_idx = labels.index("MIN") if "MIN" in labels else 0
            cands = []
            for arow in stats_list[0].get("athletes") or []:
                if arow.get("didNotPlay"):
                    continue
                ath = arow.get("athlete") if isinstance(arow.get("athlete"), dict) else {}
                aid = str(ath.get("id", "")).strip()
                nom = ath.get("displayName") or ath.get("shortName") or ""
                st_arr = arow.get("stats") or []
                mins = parse_float(st_arr[min_idx]) if min_idx < len(st_arr) else 0.0
                if aid and nom and mins >= 16.0:
                    cands.append((mins, aid, nom, t_ab))
            cands.sort(key=lambda x: x[0], reverse=True)
            if cands:
                salida[t_ab] = [{"athlete_id": aid, "nombre": nom, "team": eq} for _, aid, nom, eq in cands[:max_jug]]
    except Exception:
        pass
    return salida


def _fetch_roster_fallback(team_id, team_abbr, max_jug):
    if not team_id:
        return []
    try:
        data = http_get_json(f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/teams/{team_id}/roster", timeout=8)
        out = []
        for ath in (data.get("athletes") or [])[:max_jug]:
            aid = str(ath.get("id", "")).strip()
            nom = ath.get("displayName") or ath.get("fullName") or ""
            if aid and nom:
                out.append({"athlete_id": aid, "nombre": nom, "team": team_abbr})
        return out
    except Exception:
        return []


def _fetch_nba_player_gamelog(meta):
    aid = meta["athlete_id"]
    try:
        data = http_get_json(
            f"https://site.web.api.espn.com/apis/common/v3/sports/basketball/nba/athletes/{aid}/gamelog",
            timeout=9,
        )
    except Exception:
        return meta, []

    names = [str(x).lower() for x in (data.get("names") or [])]
    labels = [str(x).upper() for x in (data.get("labels") or [])]
    events_map = data.get("events") or {}

    def idx_col(cn_list, cl_list):
        for cn in cn_list:
            if cn in names:
                return names.index(cn)
        for cl in cl_list:
            if cl in labels:
                return labels.index(cl)
        return -1

    i_min = idx_col(["minutes"], ["MIN"])
    i_fg = idx_col(["fieldgoalsmade-fieldgoalsattempted", "fg"], ["FG"])
    i_3p = idx_col(["threepointfieldgoalsmade-threepointfieldgoalsattempted", "3pt"], ["3PT"])
    i_reb = idx_col(["totalrebounds", "rebounds"], ["REB"])
    i_ast = idx_col(["assists"], ["AST"])
    i_pts = idx_col(["points"], ["PTS"])
    if i_pts < 0 or i_reb < 0 or i_ast < 0:
        return meta, []

    vistos, filas = set(), []
    for st_blk in data.get("seasonTypes") or []:
        if "preseason" in str(st_blk.get("displayName", "")).lower():
            continue
        for cat in st_blk.get("categories") or []:
            for ev in cat.get("events") or []:
                ev_id = str(ev.get("eventId", ""))
                if not ev_id or ev_id in vistos:
                    continue
                vistos.add(ev_id)
                st_arr = ev.get("stats") or []
                if len(st_arr) <= max(i_pts, i_reb, i_ast):
                    continue
                ev_meta = events_map.get(ev_id) or {}
                gdate = iso_a_fecha_mx(ev_meta.get("gameDate", ""))
                if not gdate:
                    continue

                mins = parse_float(st_arr[i_min]) if 0 <= i_min < len(st_arr) else 25.0
                fgm = parse_made(st_arr[i_fg]) if 0 <= i_fg < len(st_arr) else 0.0
                tpm = parse_made(st_arr[i_3p]) if 0 <= i_3p < len(st_arr) else 0.0
                reb = parse_float(st_arr[i_reb])
                ast = parse_float(st_arr[i_ast])
                pts = parse_float(st_arr[i_pts])
                opp_ab = norm_nba_team((ev_meta.get("opponent") or {}).get("abbreviation", ""))
                is_home = 0 if str(ev_meta.get("atVs", "")).strip() == "@" else 1

                filas.append({
                    "game_date": gdate, "min": mins, "pts": pts, "fgm": fgm, "tpm": tpm,
                    "reb": reb, "ast": ast,
                    "pra": pts + reb + ast, "ra": reb + ast, "pr": pts + reb, "pa": pts + ast,
                    "opp": opp_ab, "is_home": is_home,
                })
    filas.sort(key=lambda x: x["game_date"])
    return meta, filas


@st.cache_data(ttl=3600, show_spinner="Entrenando IA NBA para los 9 mercados de Jugadores (LightGBM)...")
def generar_props_nba_dia(equipos_meta_tuple, fecha_str, es_alta_prob, ctx_por_eq, opp_pa_map, liga_ppg):
    """
    equipos_meta_tuple: tupla de (team_abbr, team_id, last_event_id)
    """
    n_eq = len(equipos_meta_tuple)
    max_jug = 4 if n_eq >= 18 else (5 if n_eq >= 10 else 6)

    ev_to_eqs = {}
    id_por_eq = {}
    for eq, tid, last_ev in equipos_meta_tuple:
        id_por_eq[eq] = tid
        if last_ev:
            ev_to_eqs.setdefault(last_ev, set()).add(eq)

    rot_por_eq = {}
    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(_fetch_boxscore_rotacion, ev_id, eqs, max_jug) for ev_id, eqs in ev_to_eqs.items()]
        for f in as_completed(futs):
            for eq, lst in f.result().items():
                rot_por_eq[eq] = lst

    faltantes = [eq for eq, _, _ in equipos_meta_tuple if eq not in rot_por_eq]
    if faltantes:
        with ThreadPoolExecutor(max_workers=6) as ex:
            futs = {ex.submit(_fetch_roster_fallback, id_por_eq.get(eq, ""), eq, max_jug): eq for eq in faltantes}
            for f in as_completed(futs):
                rot_por_eq[futs[f]] = f.result()

    jug_meta = []
    for eq in sorted(rot_por_eq.keys()):
        jug_meta.extend(rot_por_eq[eq])

    if not jug_meta:
        return {}

    logs_jug = []
    with ThreadPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(_fetch_nba_player_gamelog, m) for m in jug_meta]
        for f in as_completed(futs):
            meta, gl = f.result()
            if gl:
                logs_jug.append((meta, gl))

    stat_cols = ["pts", "fgm", "reb", "ast", "tpm", "pra", "ra", "pr", "pa"]
    filas_train, filas_pred = [], []
    reales_fecha = {}
    equipos_con_box = set()

    for meta, gl in logs_jug:
        aid, eq = meta["athlete_id"], meta["team"]
        if eq not in ctx_por_eq:
            continue

        for gi in gl:
            if gi["game_date"] == fecha_str:
                reales_fecha[aid] = gi
                equipos_con_box.add(eq)
                break

        prev = [gi for gi in gl if gi["game_date"] < fecha_str and gi["min"] >= 10.0]
        if len(prev) < 5:
            continue
        hdf = pd.DataFrame(prev)
        hdf["opp_pa"] = hdf["opp"].map(lambda x: opp_pa_map.get(x, liga_ppg))

        for k in range(5, len(hdf)):
            w5 = hdf.iloc[k - 5:k]
            w10 = hdf.iloc[max(0, k - 10):k]
            cur = hdf.iloc[k]
            rt = {
                "min_L5": w5["min"].mean(), "min_L10": w10["min"].mean(),
                "is_home": cur["is_home"], "opp_pa": cur["opp_pa"],
            }
            for sc in stat_cols:
                rt[f"{sc}_L5"] = w5[sc].mean()
                rt[f"{sc}_L10"] = w10[sc].mean()
                rt[f"{sc}_std"] = float(w10[sc].std() or 1.0)
                rt[f"y_{sc}"] = cur[sc]
            filas_train.append(rt)

        w5, w10 = hdf.tail(5), hdf.tail(10)
        if w5["min"].mean() < 20.0:
            continue
        ctx = ctx_por_eq[eq]
        rp = {
            "aid": aid, "Jugador": meta["nombre"], "Equipo": eq,
            "min_L5": w5["min"].mean(), "min_L10": w10["min"].mean(),
            "min_floor": float(w10["min"].quantile(0.20)),
            "is_home": ctx["is_home"], "opp_pa": ctx["opp_pa"],
            "ctx": ctx,
        }
        for sc in stat_cols:
            rp[f"{sc}_L5"] = w5[sc].mean()
            rp[f"{sc}_L10"] = w10[sc].mean()
            rp[f"{sc}_p28"] = float(w10[sc].quantile(0.28))
            rp[f"{sc}_p38"] = float(w10[sc].quantile(0.38))
            rp[f"{sc}_std"] = float(w10[sc].std() or 1.0)
            rp[f"{sc}_vals"] = w10[sc].tolist()
        filas_pred.append(rp)

    if not filas_pred:
        return {}

    configs = [
        dict(nombre="Puntos (Jugador)", grupo="PTS", col="pts", min_n=11.5, min_r=9.5, paso_n=1, paso_r=2, min_sig=4.2, min_avg=10.5, dist="normal"),
        dict(nombre="Tiros de Campo (FGM)", grupo="PTS", col="fgm", min_n=4.5, min_r=3.5, paso_n=1, paso_r=1, min_sig=1.9, min_avg=4.5, dist="mix"),
        dict(nombre="Rebotes (Jugador)", grupo="REB", col="reb", min_n=4.5, min_r=3.5, paso_n=1, paso_r=1, min_sig=1.8, min_avg=4.2, dist="mix"),
        dict(nombre="Asistencias (Jugador)", grupo="AST", col="ast", min_n=3.5, min_r=2.5, paso_n=1, paso_r=1, min_sig=1.6, min_avg=3.5, dist="mix"),
        dict(nombre="Triples (3PM)", grupo="3PM", col="tpm", min_n=1.5, min_r=0.5, paso_n=1, paso_r=1, min_sig=1.0, min_avg=1.5, dist="poisson"),
        dict(nombre="PRA (Pts+Reb+Ast)", grupo="COMB", col="pra", min_n=18.5, min_r=15.5, paso_n=1, paso_r=2, min_sig=5.5, min_avg=18.0, dist="normal"),
        dict(nombre="Reb + Ast (RA)", grupo="COMB", col="ra", min_n=7.5, min_r=5.5, paso_n=1, paso_r=1, min_sig=2.5, min_avg=7.5, dist="normal"),
        dict(nombre="Pts + Reb (PR)", grupo="COMB", col="pr", min_n=15.5, min_r=12.5, paso_n=1, paso_r=2, min_sig=4.9, min_avg=15.0, dist="normal"),
        dict(nombre="Pts + Ast (PA)", grupo="COMB", col="pa", min_n=15.5, min_r=12.5, paso_n=1, paso_r=2, min_sig=4.9, min_avg=15.0, dist="normal"),
    ]

    pred_df = pd.DataFrame(filas_pred)
    train_df = pd.DataFrame(filas_train)
    usa_lgb = len(train_df) >= 70
    alpha_obj = 0.28 if es_alta_prob else 0.40
    z_alpha = abs(norm.ppf(alpha_obj))
    params_lgb = dict(n_estimators=100, learning_rate=0.04, max_depth=3, min_child_samples=18, random_state=42, verbose=-1)

    props_por_eq = {}
    for cfg in configs:
        sc = cfg["col"]
        feats = ["min_L5", "min_L10", "is_home", "opp_pa", f"{sc}_L5", f"{sc}_L10", f"{sc}_std"]
        m_low, m_med = None, None
        if usa_lgb:
            if cfg["dist"] == "poisson":
                m_med = lgb.LGBMRegressor(objective="poisson", **params_lgb).fit(train_df[feats], np.maximum(train_df[f"y_{sc}"], 0))
                m_low = m_med
            else:
                m_low = lgb.LGBMRegressor(objective="quantile", alpha=alpha_obj, **params_lgb).fit(train_df[feats], train_df[f"y_{sc}"])
                m_med = lgb.LGBMRegressor(objective="quantile", alpha=0.50, **params_lgb).fit(train_df[feats], train_df[f"y_{sc}"])

        for idx_p, r in pred_df.iterrows():
            if r[f"{sc}_L10"] < cfg["min_avg"]:
                continue
            ctx = r["ctx"]
            adj_b2b = 0.96 if ctx["b2b"] == 1 else 1.0
            adj_pace = float(np.clip(ctx["opp_pa"] / max(100.0, liga_ppg), 0.94, 1.06))

            if usa_lgb:
                X_r = pred_df.loc[[idx_p], feats]
                pred_med = float(0.60 * m_med.predict(X_r)[0] + 0.40 * r[f"{sc}_L10"]) * adj_b2b
                p_ref = r[f"{sc}_p28"] if es_alta_prob else r[f"{sc}_p38"]
                pred_low = float(0.60 * m_low.predict(X_r)[0] + 0.40 * p_ref) * adj_b2b
            else:
                pred_med = (0.55 * r[f"{sc}_L5"] + 0.45 * r[f"{sc}_L10"]) * adj_pace * adj_b2b
                pred_low = (r[f"{sc}_p28"] if es_alta_prob else r[f"{sc}_p38"]) * adj_b2b

            pred_med = max(0.3, pred_med)
            pred_low = max(0.2, min(pred_low, pred_med))

            min_c = cfg["min_r"] if es_alta_prob else cfg["min_n"]
            paso = cfg["paso_r"] if es_alta_prob else cfg["paso_n"]

            if cfg["dist"] == "poisson":
                if es_alta_prob:
                    linea = 2.5 if pred_med >= 3.5 else (1.5 if pred_med >= 2.35 else 0.5)
                else:
                    linea = 2.5 if pred_med >= 2.8 else (1.5 if pred_med >= 1.75 else 0.5)
                linea = max(min_c, linea)
                prob = float(1.0 - poisson.cdf(int(np.floor(linea)), mu=pred_med))
            else:
                linea = round(max(min_c, np.floor(pred_low / paso) * paso + 0.5), 1)
                sig_q = (pred_med - pred_low) / max(z_alpha, 0.25)
                sigma = max(sig_q, float(r[f"{sc}_std"]) * 0.78, cfg["min_sig"])
                if cfg["dist"] == "mix":
                    pn = float(1.0 - norm.cdf(linea, loc=pred_med, scale=sigma))
                    pp = float(1.0 - poisson.cdf(int(np.floor(linea)), mu=max(0.5, pred_med)))
                    prob = 0.65 * pn + 0.35 * pp
                else:
                    prob = float(1.0 - norm.cdf(linea, loc=pred_med, scale=sigma))

            p_pct = round(float(np.clip(prob * 100.0, 5.0, 90.0)), 1)
            vals_h = r[f"{sc}_vals"]
            hits = sum(v > linea for v in vals_h)
            tot_g = len(vals_h)
            hr = hits / max(1, tot_g)

            if p_pct < 55.0 or hr < 0.45:
                continue

            # Candado anti-relleno para Triples (3PM): solo entra automático si es tirador élite y consistente
            apto_p = True
            razon_3p = ""
            if cfg["grupo"] == "3PM":
                min_p_3 = 72.0 if es_alta_prob else 62.0
                mot = []
                if p_pct < min_p_3:
                    mot.append(f"prob. {p_pct:.1f}% < {min_p_3:.0f}%")
                if hr < 0.70:
                    mot.append(f"hit L{tot_g} bajo ({hits}/{tot_g})")
                if r["tpm_L10"] < 2.0:
                    mot.append(f"prom. {r['tpm_L10']:.1f} 3PM/j")
                apto_p = (len(mot) == 0)
                razon_3p = (
                    f"Tirador Élite: {r['tpm_L10']:.1f} 3PM/j · Hit {hits}/{tot_g}"
                    if apto_p else ("No entra automático al parlay: " + ", ".join(mot))
                )

            # Evaluación real si ya se jugó la fecha
            est_r, vr_txt = None, ""
            if ctx["terminado"] and r["Equipo"] in equipos_con_box:
                st_r = reales_fecha.get(r["aid"])
                if st_r is None:
                    est_r = "⚪ DNP"
                else:
                    val_r = float(st_r.get(sc, 0.0))
                    est_r = "✅ GANADA" if val_r > linea else "❌ PERDIDA"
                    vr_txt = f" ({val_r:.0f})"

            cv = float(r[f"{sc}_std"]) / max(1.0, float(r[f"{sc}_L10"]))
            pen_blow = 5.0 if ctx["abs_spread"] >= 12.5 else 0.0
            pen_b2b = 2.5 if ctx["b2b"] == 1 else 0.0
            bono_min = 2.0 if r["min_floor"] >= 28.0 else 0.0
            score = p_pct + (hr * 14.0) - (min(cv, 0.6) * 12.0) + bono_min - pen_blow - pen_b2b

            alerta_txt = " · ⚠️ Paliza" if ctx["abs_spread"] >= 12.5 else (" · ⚠️ B2B" if ctx["b2b"] == 1 else "")
            props_por_eq.setdefault(r["Equipo"], []).append({
                "mercado": cfg["nombre"],
                "grupo": cfg["grupo"],
                "jugador": r["Jugador"],
                "equipo": r["Equipo"],
                "label": f"{r['Jugador']} ({r['Equipo']}) · {cfg['nombre']} Over {linea:.1f}",
                "sub": f"Proy IA: {pred_med:.1f} · Hit L{tot_g}: {hits}/{tot_g} · Min: {r['min_L5']:.0f}m{alerta_txt}",
                "prob": p_pct,
                "cuota_est": momio_realista_casa(p_pct, "alt" if es_alta_prob else "prop"),
                "score": round(score, 1),
                "apto_parlay": apto_p,
                "razon_3p": razon_3p,
                "est_real": est_r,
                "val_real_txt": vr_txt,
                "es_equipo": False,
            })

    return props_por_eq


# --- 3. ARMADORES INTELIGENTES NBA (COMBINADO + SGP SIN REPETIR JUGADOR NI CONTRADICCIONES) ---
def armar_sgp_nba(candidatos_juego, num_patas, mercados_permitidos):
    """
    Arma el Same-Game Parlay de UN partido concreto:
    - Nunca repite el mismo jugador dos veces (ni entre Puntos y PRA).
    - Diversifica grupos (PTS/FGM + REB + AST + COMB); 3PM solo entra si pasó el filtro élite
      y compite en el Top del juego por mérito real.
    - Nunca mezcla ML y Spread del mismo partido ni Over y Under del mismo Total.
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
    eq_pts_usados = set()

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
            if c["grupo"] == "EQG" and c.get("equipo_obj") in eq_pts_usados:
                continue

            if pasada == 1:
                if c["grupo"] == "3PM":
                    if idx_p >= num_patas or "3PM" in grupos_usados:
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
                eq_pts_usados.add(c.get("equipo_obj"))

    return elegidas


def armar_parlay_combinado_nba(bolsa_global, num_patas, mercados_permitidos):
    """Arma el Parlay Combinado de puro NBA (1 pata por partido distinto)."""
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


# --- 4. LIBRETA L10 NBA ---
def analizar_libreta_nba(logs, linea_tot):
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
        "anoto_115": sum(1 for x in logs if x["pf"] >= 115),
        "anoto_120": sum(1 for x in logs if x["pf"] >= 120),
        "perm_108": sum(1 for x in logs if x["pa"] <= 108),
        "gano_10": sum(1 for x in logs if x["dif"] >= 10),
        "pf_sum": pf_sum, "pa_sum": pa_sum, "dif_sum": pf_sum - pa_sum, "tot_sum": pf_sum + pa_sum,
        "pf_avg": pf_sum / n, "pa_avg": pa_sum / n, "dif_avg": (pf_sum - pa_sum) / n,
        "tot_avg": (pf_sum + pa_sum) / n,
        "pf_l3": sum(x["pf"] for x in logs[:3]) / min(3, n),
    }


def render_libreta_nba_html(ht, at, logs_eq, eq_sel, es_h_sel, linea_tot, patrones):
    st_eq = analizar_libreta_nba(logs_eq, linea_tot)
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

    bullets.append(f"{st_eq['over_cnt']} de {n} pasaron de {linea_tot:.1f} puntos.")
    if st_eq["anoto_120"] >= 5:
        bullets.append(f"<span class='hl-green'>Anotó 120 o más puntos en {st_eq['anoto_120']} de {n}</span>.")
    elif st_eq["anoto_115"] >= 6:
        bullets.append(f"<span class='hl-green'>Anotó 115 o más puntos en {st_eq['anoto_115']} de {n}</span>.")
    if st_eq["perm_108"] >= 5:
        bullets.append(f"<span class='hl-green'>Permitió 108 puntos o menos en {st_eq['perm_108']} de {n}</span>.")
    if st_eq["gano_10"] >= 4:
        bullets.append(f"<span class='hl-green'>Ganó por 10 o más puntos en {st_eq['gano_10']} de {n}</span>.")

    dl3 = st_eq["pf_l3"] - st_eq["pf_avg"]
    if dl3 >= 4.5:
        bullets.append(f"Ofensiva <span class='hl-yellow'>en alza</span>: {st_eq['pf_l3']:.1f} pts en los últimos 3 contra {st_eq['pf_avg']:.1f} de promedio.")
    elif dl3 <= -4.5:
        bullets.append(f"Ofensiva <span class='hl-pink'>a la baja</span>: {st_eq['pf_l3']:.1f} pts en los últimos 3 contra {st_eq['pf_avg']:.1f} de promedio.")
    bullets.append(f"Promedio: anota <b>{st_eq['pf_avg']:.1f}</b> y permite <b>{st_eq['pa_avg']:.1f}</b>.")

    rows_html = []
    for i, g in enumerate(logs_eq):
        jl = "Último" if i == 0 else f"Hace {i + 1}"
        rb = "<span class='badge-g'>G</span>" if g["gano"] else "<span class='badge-p'>P</span>"
        dc = f"<span class='badge-y'>{g['dif']:+d}</span>" if abs(g["dif"]) <= 5 else f"{g['dif']:+d}"
        tc = f"<span class='badge-y'>{g['tot']}</span>" if g["tot"] > linea_tot else f"{g['tot']}"
        rows_html.append(f"<tr><td>{jl}</td><td>{g['rival_txt']}</td><td>{rb}</td><td>{g['pf']}-{g['pa']}</td><td>{dc}</td><td>{tc}</td></tr>")

    rol_txt = "Local" if es_h_sel else "Visita"
    return (
        f"<div class='libreta-card'>"
        f"<div class='lib-title'>📒 Libreta · {ht} vs {at}</div>"
        f"<div class='lib-sub'>Últimos {n} partidos reales. Línea de total usada: {linea_tot:.1f} puntos.</div>"
        f"<div class='lib-repeat'><div class='lib-repeat-hdr'>Lo que se repite en este partido</div>{pat_html}</div>"
        f"<div class='lib-team-hdr'><div class='lib-avatar'>{eq_sel}</div>"
        f"<div><div class='lib-team-name'>{NBA_TEAMS_FULL.get(eq_sel, eq_sel)}</div>"
        f"<div class='lib-sub' style='margin:0;'>{rol_txt} · últimos {n} partidos</div></div></div>"
        + "".join(f"<div class='lib-bullet'>✎ {b}</div>" for b in bullets)
        + f"<div class='lib-legend'><span class='hl-yellow'>amarillo</span> = patrón / pasa la línea / juego cerrado (≤5 pts) &nbsp; "
        f"<span class='hl-green'>verde</span> = racha ganadora &nbsp; <span class='hl-pink'>rosa</span> = racha perdedora</div>"
        f"<table class='lib-table'><thead><tr><th>Juego</th><th>Rival</th><th>Res.</th><th>Marcador</th><th>Dif.</th><th>Total</th></tr></thead>"
        f"<tbody>{''.join(rows_html)}"
        f"<tr class='lib-foot-row'><td colspan='3'>SUMA {n} juegos</td><td>{st_eq['pf_sum']}-{st_eq['pa_sum']}</td><td>{st_eq['dif_sum']:+d}</td><td>{st_eq['tot_sum']}</td></tr>"
        f"<tr><td colspan='3' style='color:#c7bfb3;'>Promedio por juego</td><td>{st_eq['pf_avg']:.1f}-{st_eq['pa_avg']:.1f}</td><td>{st_eq['dif_avg']:+.1f}</td><td>{st_eq['tot_avg']:.1f}</td></tr>"
        f"</tbody></table><div class='lib-note'>Marcadores reales de ESPN anteriores a la fecha seleccionada.</div></div>"
    )


def evaluar_pick_equipo_nba(m, juego):
    if not juego["terminado"] or juego["home_score"] is None or juego["away_score"] is None:
        return None, ""
    hs, as_ = int(juego["home_score"]), int(juego["away_score"])
    marc = f" ({juego['away']} {as_}-{hs} {juego['home']})"
    k, v = m.get("eval_key", ""), float(m.get("eval_val", 0.0))

    if k == "ml_h":
        return ("✅ GANADA" if hs > as_ else "❌ PERDIDA"), marc
    if k == "ml_a":
        return ("✅ GANADA" if as_ > hs else "❌ PERDIDA"), marc
    if k == "sp_h":
        mc = (hs - as_) + v
        return ("⚪ PUSH" if mc == 0 else ("✅ GANADA" if mc > 0 else "❌ PERDIDA")), marc
    if k == "sp_a":
        mc = (as_ - hs) + v
        return ("⚪ PUSH" if mc == 0 else ("✅ GANADA" if mc > 0 else "❌ PERDIDA")), marc
    if k == "over_tot":
        t = hs + as_
        return ("⚪ PUSH" if t == v else ("✅ GANADA" if t > v else "❌ PERDIDA")), f" ({t} pts)"
    if k == "under_tot":
        t = hs + as_
        return ("⚪ PUSH" if t == v else ("✅ GANADA" if t < v else "❌ PERDIDA")), f" ({t} pts)"
    if k == "h_over":
        return ("⚪ PUSH" if hs == v else ("✅ GANADA" if hs > v else "❌ PERDIDA")), f" ({hs} pts)"
    if k == "h_under":
        return ("⚪ PUSH" if hs == v else ("✅ GANADA" if hs < v else "❌ PERDIDA")), f" ({hs} pts)"
    if k == "a_over":
        return ("⚪ PUSH" if as_ == v else ("✅ GANADA" if as_ > v else "❌ PERDIDA")), f" ({as_} pts)"
    if k == "a_under":
        return ("⚪ PUSH" if as_ == v else ("✅ GANADA" if as_ < v else "❌ PERDIDA")), f" ({as_} pts)"
    return None, ""


# ==========================================================
# INTERFAZ PRINCIPAL NBA
# ==========================================================
if "nba_boleto" not in st.session_state:
    st.session_state["nba_boleto"] = []

hoy_mx = (datetime.utcnow() - timedelta(hours=6)).date()

fecha_default = hoy_mx
aviso_salto = None
if not obtener_scoreboard_nba(hoy_mx.strftime("%Y-%m-%d")):
    for d_off in (1, 2, -1, 3):
        cand = hoy_mx + timedelta(days=d_off)
        if obtener_scoreboard_nba(cand.strftime("%Y-%m-%d")):
            fecha_default = cand
            aviso_salto = f"Hoy ({hoy_mx.strftime('%Y-%m-%d')}) no hay partidos de NBA; se cargó automáticamente la jornada más cercana ({cand.strftime('%Y-%m-%d')})."
            break

with st.sidebar:
    st.header("Configuración NBA")
    fecha_sel = st.date_input(
        "Jornada (Hoy, Mañana o Pasada)",
        value=fecha_default,
        min_value=hoy_mx - timedelta(days=30),
        max_value=hoy_mx + timedelta(days=5),
    )
    fecha_str = fecha_sel.strftime("%Y-%m-%d")
    es_pasada = (fecha_sel < hoy_mx)

    modo_pick = st.radio(
        "Rango de líneas",
        ["Alta Probabilidad (Altas alcanzables)", "Normal de Casa (Líneas estándar .5)"],
        index=0,
    )
    es_alta_prob = modo_pick.startswith("Alta Probabilidad")

    st.divider()
    st.header("Armado de Parlays")
    enfoque_parlay = st.radio(
        "Mercados para armar Parlays",
        [
            "Puros Props + 3PM Élite (Sin ML/Spread)",
            "Mixto (Props + Puntos Equipo / Totales)",
            "Completo (Props + ML / Spread / Totales)",
        ],
        index=0,
        help="Triples (3PM) solo entra automáticamente en los parlays cuando el tirador cumple números élite y alta consistencia."
    )
    if enfoque_parlay.startswith("Puros"):
        default_merc = MERCADOS_PROPS_NBA
    elif enfoque_parlay.startswith("Mixto"):
        default_merc = MERCADOS_PROPS_NBA + MERCADOS_TOTALES_NBA
    else:
        default_merc = TODOS_MERCADOS_NBA

    mercados_activos = st.multiselect("Personalizar mercados (13):", TODOS_MERCADOS_NBA, default=default_merc)

    patas_combinado = st.slider("Patas en Parlay Combinado NBA", 2, 6, 4)
    patas_sgp = st.slider("Patas en Parlay de un Mismo Partido (SGP)", 2, 6, 4)
    vetar_duda = st.checkbox("Excluir jugadores Questionable / GTD", value=True)
    bank_total = st.number_input("Tu Bankroll ($ MXN)", min_value=100, value=1000, step=100)

    if st.button("Actualizar NBA (ESPN + Lesiones + Logs)"):
        st.cache_data.clear()
        st.rerun()

    st.divider()
    st.subheader(f"🧾 Tu Boleto NBA ({len(st.session_state['nba_boleto'])})")
    if st.session_state["nba_boleto"]:
        pt, ct = 1.0, 1.0
        for bi, b in enumerate(st.session_state["nba_boleto"]):
            pt *= (b["prob"] / 100.0)
            ct *= b["cuota"]
            st.caption(f"**{bi+1}. {b['partido']}**  \n{b['pick']} ({b['prob']:.1f}% @ `{b['cuota']:.2f}x`)")
        ev_b = ((pt * ct) - 1.0) * 100.0
        st_s = round(bank_total * (kelly_pct_bank(pt * 100, ct) / 100.0), 0)
        st.metric("Cuota Parlay", f"{ct:.2f}x", delta=f"Prob real: {pt*100:.1f}%")
        st.metric("Valor (+EV)", f"{ev_b:+.1f}%", delta=f"Sugerido: ${st_s:,.0f} MXN" if st_s > 0 else "Cuota justa/cara")
        if st.button("Limpiar boleto NBA"):
            st.session_state["nba_boleto"] = []
            st.rerun()
    else:
        st.caption("Usa `＋`, `Pasar Parlay Combinado` o `Pasar SGP` para armar tu ticket.")

if aviso_salto and fecha_sel == fecha_default:
    st.info(aviso_salto)

juegos_dia = obtener_scoreboard_nba(fecha_str)
if not juegos_dia:
    st.warning(f"No hay partidos de NBA programados para el **{fecha_str}**. Cambia la fecha en la barra lateral.")
    st.stop()

if not mercados_activos:
    st.warning("Selecciona al menos un mercado en la barra lateral.")
    st.stop()

ayer_str = (fecha_sel - timedelta(days=1)).strftime("%Y-%m-%d")
juegos_ayer = obtener_scoreboard_nba(ayer_str)
b2b_set = {x["home"] for x in juegos_ayer} | {x["away"] for x in juegos_ayer}

standings = obtener_standings_nba()
liga_ppg = float(np.mean([v["ppg"] for v in standings.values()])) if standings else 113.5
inj_por_eq, inj_por_nom = obtener_lesionados_nba() if not es_pasada else ({}, {})

equipos_ids = {}
for j in juegos_dia:
    equipos_ids[j["home"]] = j["home_id"]
    equipos_ids[j["away"]] = j["away_id"]

l10_map = cargar_l10_nba(tuple(sorted(equipos_ids.items())), fecha_str)

# Contexto por equipo para el motor de Props
ctx_por_eq = {}
for j in juegos_dia:
    ht, at = j["home"], j["away"]
    st_h = standings.get(ht, {"ppg": liga_ppg, "oppg": liga_ppg})
    st_a = standings.get(at, {"ppg": liga_ppg, "oppg": liga_ppg})
    abs_sp_ctx = abs(float(j["spread_home_fav"])) if j["spread_home_fav"] is not None else abs((st_h["ppg"] - st_h["oppg"]) - (st_a["ppg"] - st_a["oppg"])) / 2.0
    ctx_por_eq[ht] = {"is_home": 1, "b2b": int(ht in b2b_set), "opp_pa": st_a["oppg"], "abs_spread": abs_sp_ctx, "terminado": j["terminado"]}
    ctx_por_eq[at] = {"is_home": 0, "b2b": int(at in b2b_set), "opp_pa": st_h["oppg"], "abs_spread": abs_sp_ctx, "terminado": j["terminado"]}

necesita_props = any(m in MERCADOS_PROPS_NBA for m in mercados_activos)
equipos_meta_tuple = tuple(
    (eq, tid, l10_map.get(eq, [{}])[0].get("event_id", "") if l10_map.get(eq) else "")
    for eq, tid in sorted(equipos_ids.items())
)
opp_pa_map = {k: v["oppg"] for k, v in standings.items()}
props_por_eq = (
    generar_props_nba_dia(equipos_meta_tuple, fecha_str, es_alta_prob, ctx_por_eq, opp_pa_map, liga_ppg)
    if necesita_props else {}
)

# --- PROCESAR CADA PARTIDO NBA ---
partidos_analizados = []
bolsa_combinado_nba = []
sigma_m, sigma_tot, sigma_eq = 11.8, 15.5, 10.6

for j in juegos_dia:
    ht, at = j["home"], j["away"]
    gkey = f"{at}_{ht}"
    partido_lbl = f"{at} @ {ht}"
    terminado = bool(j["terminado"])

    logs_h, logs_a = l10_map.get(ht, []), l10_map.get(at, [])
    lib_h_b = analizar_libreta_nba(logs_h, 225.5)
    lib_a_b = analizar_libreta_nba(logs_a, 225.5)
    st_h = standings.get(ht, {"ppg": liga_ppg, "oppg": liga_ppg, "record": "-"})
    st_a = standings.get(at, {"ppg": liga_ppg, "oppg": liga_ppg, "record": "-"})

    h_pf = 0.45 * st_h["ppg"] + 0.40 * (lib_h_b["pf_avg"] if lib_h_b else st_h["ppg"]) + 0.15 * (lib_h_b["pf_l3"] if lib_h_b else st_h["ppg"])
    h_pa = 0.50 * st_h["oppg"] + 0.50 * (lib_h_b["pa_avg"] if lib_h_b else st_h["oppg"])
    a_pf = 0.45 * st_a["ppg"] + 0.40 * (lib_a_b["pf_avg"] if lib_a_b else st_a["ppg"]) + 0.15 * (lib_a_b["pf_l3"] if lib_a_b else st_a["ppg"])
    a_pa = 0.50 * st_a["oppg"] + 0.50 * (lib_a_b["pa_avg"] if lib_a_b else st_a["oppg"])

    h_b2b, a_b2b = ht in b2b_set, at in b2b_set
    inj_h, inj_a = inj_por_eq.get(ht, []), inj_por_eq.get(at, [])
    out_h = sum(1 for x in inj_h if x["es_fuera"])
    out_a = sum(1 for x in inj_a if x["es_fuera"])

    proj_h = (h_pf + a_pa) / 2.0 + 1.2 - (1.8 if h_b2b else 0.0) + (0.7 if a_b2b else 0.0) - min(3.5, out_h * 0.7)
    proj_a = (a_pf + h_pa) / 2.0 - 1.2 - (1.8 if a_b2b else 0.0) + (0.7 if h_b2b else 0.0) - min(3.5, out_a * 0.7)

    margen_ia = proj_h - proj_a
    total_ia = proj_h + proj_a
    v_sp, v_tot = j["spread_home_fav"], j["over_under"]

    margen_fin = (0.60 * margen_ia + 0.40 * v_sp) if v_sp is not None else margen_ia
    total_fin = (0.60 * total_ia + 0.40 * v_tot) if v_tot is not None else total_ia
    sp_ref = round((v_sp if v_sp is not None else margen_ia) * 2.0) / 2.0
    tot_ref = round((v_tot if v_tot is not None else total_ia) * 2.0) / 2.0

    exp_h = (total_fin + margen_fin) / 2.0
    exp_a = (total_fin - margen_fin) / 2.0
    abs_sp = max(0.5, abs(sp_ref))

    p_ml_h = round(float(np.clip((1.0 - norm.cdf(0.0, loc=margen_fin, scale=sigma_m)) * 100.0, 5.0, 94.0)), 1)
    p_ml_a = round(100.0 - p_ml_h, 1)
    fav_h = (margen_fin >= 0)
    fav_c, dog_c = (ht, at) if fav_h else (at, ht)
    mu_fav = abs(margen_fin)

    # --- A. MERCADOS DE RESULTADO (ML / SPREAD) ---
    if es_alta_prob:
        sp_fav_ln = round((-abs_sp + 6.5) * 2.0) / 2.0
        sp_dog_ln = round((+abs_sp + 6.5) * 2.0) / 2.0
        p_sp_fav = round(float(np.clip((1.0 - norm.cdf(-sp_fav_ln, loc=mu_fav, scale=sigma_m)) * 100.0, 5.0, 92.0)), 1)
        p_sp_dog = round(float(np.clip((1.0 - norm.cdf(-sp_dog_ln, loc=-mu_fav, scale=sigma_m)) * 100.0, 5.0, 92.0)), 1)
        c_sp_fav = momio_realista_casa(p_sp_fav, "alt")
        c_sp_dog = momio_realista_casa(p_sp_dog, "alt")
        suf_alt = " (Alt)"
    else:
        sp_fav_ln, sp_dog_ln = -abs_sp, +abs_sp
        p_sp_fav = round(float(np.clip((1.0 - norm.cdf(abs_sp, loc=mu_fav, scale=sigma_m)) * 100.0, 5.0, 92.0)), 1)
        p_sp_dog = round(100.0 - p_sp_fav, 1)
        c_sp_fav = (j["home_sp_odds"] if fav_h else j["away_sp_odds"]) or 1.91
        c_sp_dog = (j["away_sp_odds"] if fav_h else j["home_sp_odds"]) or 1.91
        suf_alt = ""

    mercados_res = [
        {"mercado": "Money Line", "grupo": "RES", "jugador": "", "gkey": gkey, "partido": partido_lbl,
         "label": f"{ht} gana (ML)", "sub": f"Proy: {ht} {exp_h:.1f} - {exp_a:.1f} {at}",
         "prob": p_ml_h, "cuota_est": j["home_ml"] or momio_realista_casa(p_ml_h, "main"),
         "score": round(p_ml_h - 3.0, 1), "apto_parlay": True, "eval_key": "ml_h", "eval_val": 0.0, "es_equipo": True},
        {"mercado": "Money Line", "grupo": "RES", "jugador": "", "gkey": gkey, "partido": partido_lbl,
         "label": f"{at} gana (ML)", "sub": f"Proy: {ht} {exp_h:.1f} - {exp_a:.1f} {at}",
         "prob": p_ml_a, "cuota_est": j["away_ml"] or momio_realista_casa(p_ml_a, "main"),
         "score": round(p_ml_a - 3.0, 1), "apto_parlay": True, "eval_key": "ml_a", "eval_val": 0.0, "es_equipo": True},
        {"mercado": "Spread", "grupo": "RES", "jugador": "", "gkey": gkey, "partido": partido_lbl,
         "label": f"{fav_c} {fmt_signed(sp_fav_ln)}{suf_alt}", "sub": f"Margen IA: {fav_c} +{mu_fav:.1f} pts",
         "prob": p_sp_fav, "cuota_est": c_sp_fav, "score": round(p_sp_fav - 3.5, 1), "apto_parlay": True,
         "eval_key": "sp_h" if fav_h else "sp_a", "eval_val": sp_fav_ln, "es_equipo": True},
        {"mercado": "Spread", "grupo": "RES", "jugador": "", "gkey": gkey, "partido": partido_lbl,
         "label": f"{dog_c} {fmt_signed(sp_dog_ln)}{suf_alt}", "sub": f"Margen IA: {fav_c} +{mu_fav:.1f} pts",
         "prob": p_sp_dog, "cuota_est": c_sp_dog, "score": round(p_sp_dog - 4.0, 1), "apto_parlay": True,
         "eval_key": "sp_a" if fav_h else "sp_h", "eval_val": sp_dog_ln, "es_equipo": True},
    ]

    # --- B. MERCADOS DE TOTALES (PUNTOS TOTALES Y PUNTOS POR EQUIPO) ---
    mercados_tot = []
    if es_alta_prob:
        t_ov_ln = round((tot_ref - 10.5) * 2.0) / 2.0
        t_un_ln = round((tot_ref + 10.5) * 2.0) / 2.0
        p_tov = round(float(np.clip((1.0 - norm.cdf(t_ov_ln, loc=total_fin, scale=sigma_tot)) * 100.0, 5.0, 92.0)), 1)
        p_tun = round(float(np.clip(norm.cdf(t_un_ln, loc=total_fin, scale=sigma_tot) * 100.0, 5.0, 92.0)), 1)
        mercados_tot.append({
            "mercado": "Puntos Totales", "grupo": "TOT", "jugador": "", "gkey": gkey, "partido": partido_lbl,
            "label": f"Over {t_ov_ln:.1f} pts (Alt)", "sub": f"Total IA: {total_fin:.1f} pts (Ref: {tot_ref:.1f})",
            "prob": p_tov, "cuota_est": momio_realista_casa(p_tov, "alt"),
            "score": round(p_tov - 1.5, 1), "apto_parlay": True, "eval_key": "over_tot", "eval_val": t_ov_ln, "es_equipo": True
        })
        mercados_tot.append({
            "mercado": "Puntos Totales", "grupo": "TOT", "jugador": "", "gkey": gkey, "partido": partido_lbl,
            "label": f"Under {t_un_ln:.1f} pts (Alt)", "sub": f"Total IA: {total_fin:.1f} pts (Ref: {tot_ref:.1f})",
            "prob": p_tun, "cuota_est": momio_realista_casa(p_tun, "alt"),
            "score": round(p_tun - 1.5, 1), "apto_parlay": True, "eval_key": "under_tot", "eval_val": t_un_ln, "es_equipo": True
        })
    else:
        p_tov = round(float(np.clip((1.0 - norm.cdf(tot_ref, loc=total_fin, scale=sigma_tot)) * 100.0, 5.0, 92.0)), 1)
        p_tun = round(100.0 - p_tov, 1)
        mercados_tot.append({
            "mercado": "Puntos Totales", "grupo": "TOT", "jugador": "", "gkey": gkey, "partido": partido_lbl,
            "label": f"Over {tot_ref:.1f} pts", "sub": f"Total IA: {total_fin:.1f} pts",
            "prob": p_tov, "cuota_est": j["over_odds"] or 1.91,
            "score": round(p_tov - 2.0, 1), "apto_parlay": True, "eval_key": "over_tot", "eval_val": tot_ref, "es_equipo": True
        })
        mercados_tot.append({
            "mercado": "Puntos Totales", "grupo": "TOT", "jugador": "", "gkey": gkey, "partido": partido_lbl,
            "label": f"Under {tot_ref:.1f} pts", "sub": f"Total IA: {total_fin:.1f} pts",
            "prob": p_tun, "cuota_est": j["under_odds"] or 1.91,
            "score": round(p_tun - 2.0, 1), "apto_parlay": True, "eval_key": "under_tot", "eval_val": tot_ref, "es_equipo": True
        })

    for eq_t, es_ht, exp_t in [(ht, True, exp_h), (at, False, exp_a)]:
        ref_eq = (tot_ref + (sp_ref if es_ht else -sp_ref)) / 2.0
        if es_alta_prob:
            ln_eq = np.floor(ref_eq - 7.5) + 0.5
            p_eq = round(float(np.clip((1.0 - norm.cdf(ln_eq, loc=exp_t, scale=sigma_eq)) * 100.0, 5.0, 91.0)), 1)
            mercados_tot.append({
                "mercado": "Puntos por Equipo", "grupo": "EQG", "jugador": "", "equipo_obj": eq_t,
                "gkey": gkey, "partido": partido_lbl,
                "label": f"{eq_t} Over {ln_eq:.1f} pts (Alt)", "sub": f"{eq_t} proy IA: {exp_t:.1f} pts",
                "prob": p_eq, "cuota_est": momio_realista_casa(p_eq, "alt"),
                "score": round(p_eq - 1.0, 1), "apto_parlay": True,
                "eval_key": "h_over" if es_ht else "a_over", "eval_val": ln_eq, "es_equipo": True
            })
        else:
            ln_eq = np.floor(ref_eq) + 0.5
            p_oe = round(float(np.clip((1.0 - norm.cdf(ln_eq, loc=exp_t, scale=sigma_eq)) * 100.0, 5.0, 91.0)), 1)
            p_ue = round(100.0 - p_oe, 1)
            if p_oe >= p_ue:
                mercados_tot.append({
                    "mercado": "Puntos por Equipo", "grupo": "EQG", "jugador": "", "equipo_obj": eq_t,
                    "gkey": gkey, "partido": partido_lbl,
                    "label": f"{eq_t} Over {ln_eq:.1f} pts", "sub": f"{eq_t} proy IA: {exp_t:.1f} pts",
                    "prob": p_oe, "cuota_est": momio_realista_casa(p_oe, "main"),
                    "score": round(p_oe - 1.5, 1), "apto_parlay": True,
                    "eval_key": "h_over" if es_ht else "a_over", "eval_val": ln_eq, "es_equipo": True
                })
            else:
                mercados_tot.append({
                    "mercado": "Puntos por Equipo", "grupo": "EQG", "jugador": "", "equipo_obj": eq_t,
                    "gkey": gkey, "partido": partido_lbl,
                    "label": f"{eq_t} Under {ln_eq:.1f} pts", "sub": f"{eq_t} proy IA: {exp_t:.1f} pts",
                    "prob": p_ue, "cuota_est": momio_realista_casa(p_ue, "main"),
                    "score": round(p_ue - 1.5, 1), "apto_parlay": True,
                    "eval_key": "h_under" if es_ht else "a_under", "eval_val": ln_eq, "es_equipo": True
                })

    for m_it in mercados_res + mercados_tot:
        er_m, vr_m = evaluar_pick_equipo_nba(m_it, j)
        m_it["est_real"] = er_m
        m_it["val_real_txt"] = vr_m

    # --- C. PROPS DE JUGADORES DEL PARTIDO FILTRADOS POR LESIONES ---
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

    candidatos_este_juego = props_juego + mercados_tot + mercados_res
    sgp_este_juego = armar_sgp_nba(candidatos_este_juego, patas_sgp, mercados_activos)

    # Patrones Libreta L10
    lh_f = analizar_libreta_nba(logs_h, tot_ref)
    la_f = analizar_libreta_nba(logs_a, tot_ref)
    patrones = []
    if lh_f and lh_f["home_n"] >= 3 and lh_f["home_w"] / lh_f["home_n"] >= 0.75:
        patrones.append(f"<span class='hl-green'>{ht} es fuerte en casa</span> ({lh_f['home_w']}/{lh_f['home_n']}).")
    if la_f and la_f["away_n"] >= 3 and la_f["away_w"] / la_f["away_n"] >= 0.75:
        patrones.append(f"<span class='hl-green'>{at} gana fuera</span> ({la_f['away_w']}/{la_f['away_n']}).")
    if lh_f and la_f and lh_f["over_cnt"] >= 6 and la_f["over_cnt"] >= 6:
        patrones.append(f"<span class='hl-yellow'>Ambos superan {tot_ref:.1f} pts</span> ({lh_f['over_cnt']}/10 y {la_f['over_cnt']}/10).")
    elif lh_f and la_f and lh_f["over_cnt"] <= 4 and la_f["over_cnt"] <= 4:
        patrones.append(f"<span class='hl-yellow'>Tendencia a bajas</span> (superan {tot_ref:.1f} solo {lh_f['over_cnt']}/10 y {la_f['over_cnt']}/10).")
    if h_b2b and not a_b2b:
        patrones.append(f"<span class='hl-pink'>{ht} juega Back-to-Back</span> (jugó anoche).")
    elif a_b2b and not h_b2b:
        patrones.append(f"<span class='hl-pink'>{at} juega Back-to-Back</span> (jugó anoche).")

    marc_str = f"{ht} {int(j['home_score'])}-{int(j['away_score'])} {at} [Final]" if (terminado and j["home_score"] is not None) else ""
    titulo_tab = marc_str if marc_str else f"{j['hora']} · {at} @ {ht}"

    partidos_analizados.append({
        "titulo": titulo_tab, "juego": j, "ht": ht, "at": at, "gkey": gkey,
        "terminado": terminado, "marc_str": marc_str,
        "exp_h": exp_h, "exp_a": exp_a, "tot_fin": total_fin, "tot_ref": tot_ref, "abs_sp": abs_sp,
        "h_b2b": h_b2b, "a_b2b": a_b2b,
        "props": props_juego, "vetados": vetados_juego,
        "mercados_tot": mercados_tot, "mercados_res": mercados_res,
        "sgp": sgp_este_juego,
        "inj_h": inj_h, "inj_a": inj_a,
        "logs_h": logs_h, "logs_a": logs_a, "patrones": patrones,
    })

    if es_pasada or (not terminado):
        bolsa_combinado_nba.extend(candidatos_este_juego)

if not bolsa_combinado_nba and partidos_analizados:
    for p_it in partidos_analizados:
        bolsa_combinado_nba.extend(p_it["props"] + p_it["mercados_tot"] + p_it["mercados_res"])

# --- ENCABEZADO ---
st.title(f"🏀 IA NBA · Jornada {fecha_str}")
st.caption(f"{len(partidos_analizados)} partidos · {modo_pick} · Enfoque: **{enfoque_parlay}**")

# ==========================================================
# SECCIÓN 1: PARLAY COMBINADO DE PURO NBA (PARTIDOS DISTINTOS)
# ==========================================================
parlay_combo = armar_parlay_combinado_nba(bolsa_combinado_nba, patas_combinado, mercados_activos)

if parlay_combo:
    grupos_combo_txt = resumen_grupos(parlay_combo)
    st.markdown(
        f"<div class='parlay-banner'>"
        f"<div class='parlay-tag'>{'AUDITORÍA · PARLAY COMBINADO NBA' if es_pasada else '1. PARLAY COMBINADO DE PURO NBA (PARTIDOS DISTINTOS)'}</div>"
        f"<div class='parlay-title'>Combinado IA de {len(parlay_combo)} Patas · {grupos_combo_txt}</div>"
        f"<div style='font-size:12px;color:#b8d4c2;'>1 jugada por partido distinto · Triples (3PM) solo entra si el tirador tiene números élite y alta consistencia.</div>"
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
                key=f"nba_combo_{fecha_str}_{es_alta_prob}_{enfoque_parlay}_{i_c}_{leg['gkey']}_{leg['mercado']}",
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
        elif leg["est_real"] in ("⚪ DNP", "⚪ PUSH"):
            br = f" &nbsp; <b style='color:#cbd5e1;'>{leg['est_real']}</b>"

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
        elif leg["est_real"] in ("⚪ DNP", "⚪ PUSH"):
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

    if st.button("＋ Pasar Parlay Combinado NBA a mi Boleto", type="primary"):
        st.session_state["nba_boleto"] = [
            {"partido": l["partido"], "pick": l["label"], "prob": l["prob"], "cuota": cuotas_combo[idx]}
            for idx, l in enumerate(parlay_combo)
        ]
        st.toast("Parlay Combinado NBA cargado al boleto.")
        st.rerun()

st.divider()

# ==========================================================
# SECCIÓN 2: ESCOGER PARTIDO -> PARLAY DE ESE MISMO JUEGO (SGP) + PROPS + LIBRETA L10
# ==========================================================
st.subheader("2. Escoge un partido para ver SU Parlay Armado (SGP) y Libreta L10")
titulos = [p["titulo"] for p in partidos_analizados]
sel_idx = st.selectbox("Partido seleccionado:", range(len(titulos)), format_func=lambda i: titulos[i], label_visibility="collapsed")
P = partidos_analizados[sel_idx]

vista = st.radio(
    "Vista del partido",
    ["🎯 Parlay del Partido (SGP) y Props", "📒 Libreta (Últimos 10 Partidos)"],
    horizontal=True,
    label_visibility="collapsed",
)

if vista.startswith("🎯"):
    ht, at, j = P["ht"], P["at"], P["juego"]
    hdr_pill = (
        f"<div class='proj-pill'>Final: {P['marc_str'].replace(' [Final]', '')}</div>"
        if P["terminado"] and P["marc_str"]
        else f"<div class='proj-pill'>Proy {P['exp_h']:.1f} - {P['exp_a']:.1f} · Total {P['tot_fin']:.1f}</div>"
    )
    st.markdown(
        f"<div class='match-card'><div class='match-header'>"
        f"<div><div class='team-code'>{ht}</div><div class='team-sub'>LOCAL · {j['hora']}</div></div>"
        f"<div style='color:#9aa0a6;font-weight:700;font-size:13px;'>VS</div>"
        f"<div style='text-align:right;'><div class='team-code'>{at}</div><div class='team-sub'>VISITA</div>{hdr_pill}</div>"
        f"</div></div>",
        unsafe_allow_html=True,
    )

    fatiga_txt = f"{at}: {'B2B (Cansado)' if P['a_b2b'] else 'OK'} · {ht}: {'B2B (Cansado)' if P['h_b2b'] else 'OK'}"
    chips = f"<span class='chip-blue'>Fatiga: {fatiga_txt}</span>"
    chips += f"<span class='chip-green'>Fuente: {j['fuente_odds']}</span>"
    if P["abs_sp"] >= 12.5:
        chips += f"<span class='chip-inj'>⚠️ Riesgo de paliza (Spread {P['abs_sp']:.1f}) · Cuidado minutos 4Q</span>"
    for inj in P["inj_h"][:6]:
        chips += f"<span class='chip-inj'>{ht} · {inj['nombre']} ({inj['pos']}) {inj['estado']}</span>"
    for inj in P["inj_a"][:6]:
        chips += f"<span class='chip-inj'>{at} · {inj['nombre']} ({inj['pos']}) {inj['estado']}</span>"
    st.markdown(f"<div class='chips-row'>{chips}</div>", unsafe_allow_html=True)

    # --- BLOQUE ESTRELLA: PARLAY DE ESTE MISMO PARTIDO (SGP) ---
    sgp_legs = P["sgp"]
    if sgp_legs:
        grupos_sgp_txt = resumen_grupos(sgp_legs)
        st.markdown(
            f"<div class='sgp-banner'>"
            f"<div class='sgp-tag'>PARLAY ARMADO DE ESTE MISMO PARTIDO · SAME-GAME PARLAY ({at} @ {ht})</div>"
            f"<div class='sgp-title'>SGP de {len(sgp_legs)} Patas · {grupos_sgp_txt}</div>"
            f"<div style='font-size:12px;color:#bae6fd;'>Jugadores distintos del mismo partido sin contradicciones. Teclea abajo la cuota total de Crea tu Apuesta en Draftea/Caliente.</div>"
            f"</div>",
            unsafe_allow_html=True,
        )

        p_sgp = 1.0
        sgp_ok, sgp_bad, sgp_void = 0, 0, 0

        for i_s, leg in enumerate(sgp_legs):
            justa_l = cuota_justa(leg["prob"])
            cs1, cs2, cs3 = st.columns([4.8, 1.15, 1.25])

            br = ""
            if leg["est_real"] == "✅ GANADA":
                br = f" &nbsp; <b style='color:#4ade80;'>✅ GANADA{leg['val_real_txt']}</b>"
            elif leg["est_real"] == "❌ PERDIDA":
                br = f" &nbsp; <b style='color:#f87171;'>❌ PERDIDA{leg['val_real_txt']}</b>"
            elif leg["est_real"] in ("⚪ DNP", "⚪ PUSH"):
                br = f" &nbsp; <b style='color:#cbd5e1;'>{leg['est_real']}</b>"

            with cs3:
                c_l = st.number_input(
                    "cuota leg", min_value=1.01, max_value=25.0, value=clamp_cuota(leg["cuota_est"]),
                    step=0.01, format="%.2f",
                    key=f"nba_sgp_leg_{fecha_str}_{es_alta_prob}_{enfoque_parlay}_{ht}_{at}_{i_s}_{leg['mercado']}",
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

            p_sgp *= (leg["prob"] / 100.0)
            if leg["est_real"] == "✅ GANADA":
                sgp_ok += 1
            elif leg["est_real"] == "❌ PERDIDA":
                sgp_bad += 1
            elif leg["est_real"] in ("⚪ DNP", "⚪ PUSH"):
                sgp_void += 1

        p_sgp_pct = round(float(np.clip(p_sgp * 100.0, 4.0, 90.0)), 1)
        cuota_sgp_est = momio_realista_casa(p_sgp_pct, "sgp")

        sc1, sc2, sc3, sc4 = st.columns(4)
        with sc1:
            cuota_sgp_casa = st.number_input(
                "Cuota SGP Draftea/Caliente (x)",
                min_value=1.05, max_value=50.0, value=float(cuota_sgp_est),
                step=0.05, format="%.2f",
                key=f"nba_sgp_tot_{fecha_str}_{es_alta_prob}_{enfoque_parlay}_{ht}_{at}_{len(sgp_legs)}"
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

        if st.button(f"＋ Pasar SGP ({at} @ {ht}) a mi Boleto", type="primary", key=f"nba_btn_sgp_{ht}_{at}"):
            resumen = " + ".join(l["label"] for l in sgp_legs)
            st.session_state["nba_boleto"].append({
                "partido": f"SGP {at} @ {ht}", "pick": resumen, "prob": p_sgp_pct, "cuota": cuota_sgp_casa
            })
            st.toast(f"SGP de {at} @ {ht} agregado al boleto.")
            st.rerun()
    else:
        st.warning("No quedaron suficientes props con los mercados seleccionados para armar el SGP de este juego.")

    # --- EXPLORADOR COMPLETO DE LOS 13 MERCADOS DEL PARTIDO ---
    st.divider()

    def render_barra_nba(item, idx_k):
        justa = cuota_justa(item["prob"])
        c_add, c_bar, c_pct, c_inp = st.columns([0.65, 4.4, 1.15, 1.25])
        with c_inp:
            c_u = st.number_input(
                "cuota", min_value=1.01, max_value=25.0, value=clamp_cuota(item["cuota_est"]),
                step=0.01, format="%.2f", key=f"nba_ex_{fecha_str}_{ht}_{at}_{idx_k}", label_visibility="collapsed"
            )
        ev_p = ((item["prob"] / 100.0) * c_u - 1.0) * 100.0
        fc = "bar-fill-high" if item["prob"] >= 72.0 else "bar-fill"
        br = ""
        if item["est_real"] == "✅ GANADA":
            br = f" &nbsp; <b style='color:#4ade80;'>✅ GANADA{item['val_real_txt']}</b>"
        elif item["est_real"] == "❌ PERDIDA":
            br = f" &nbsp; <b style='color:#f87171;'>❌ PERDIDA{item['val_real_txt']}</b>"
        elif item["est_real"] in ("⚪ DNP", "⚪ PUSH"):
            br = f" &nbsp; <b style='color:#cbd5e1;'>{item['est_real']}</b>"

        with c_add:
            if st.button("＋", key=f"nba_ex_add_{fecha_str}_{ht}_{at}_{idx_k}", help="Agregar al boleto"):
                st.session_state["nba_boleto"].append({"partido": f"{at} @ {ht}", "pick": item["label"], "prob": item["prob"], "cuota": c_u})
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

    with st.expander(f"▶ TODOS LOS PROPS DE JUGADORES DE ESTE PARTIDO ({len(P['props'])} · 9 MERCADOS)", expanded=True):
        tab_pts, tab_ra, tab_comb, tab_3p = st.tabs([
            "Puntos / Tiros (FGM)",
            "Rebotes / Asistencias",
            "Combinados (PRA / PR / PA / RA)",
            "Triples (3PM)",
        ])
        with tab_pts:
            lst = [x for x in P["props"] if x["grupo"] == "PTS"]
            if not lst:
                st.caption("Sin props de puntos/tiros disponibles tras filtros.")
            for iq, it in enumerate(lst[:14]):
                render_barra_nba(it, f"pts_{iq}_{it['jugador']}_{it['mercado']}")
        with tab_ra:
            lst = [x for x in P["props"] if x["grupo"] in ("REB", "AST")]
            if not lst:
                st.caption("Sin props de rebotes/asistencias disponibles tras filtros.")
            for ir, it in enumerate(lst[:14]):
                render_barra_nba(it, f"ra_{ir}_{it['jugador']}_{it['mercado']}")
        with tab_comb:
            lst = [x for x in P["props"] if x["grupo"] == "COMB"]
            if not lst:
                st.caption("Sin props combinados disponibles tras filtros.")
            for ic, it in enumerate(lst[:16]):
                render_barra_nba(it, f"cmb_{ic}_{it['jugador']}_{it['mercado']}")
        with tab_3p:
            lst = [x for x in P["props"] if x["grupo"] == "3PM"]
            if not lst:
                st.caption("Sin tiradores de triples con volumen suficiente en este partido.")
            for i3, it in enumerate(lst[:10]):
                if it["apto_parlay"]:
                    st.success(f"Apto para Parlay IA · {it['razon_3p']}")
                else:
                    st.info(f"Solo consulta · {it['razon_3p']}")
                render_barra_nba(it, f"t3_{i3}_{it['jugador']}")

        if P["vetados"]:
            st.caption("Descartados automáticamente por lesión: " + ", ".join(sorted(set(P["vetados"]))))

    with st.expander("▶ MERCADOS DE PARTIDO (MONEY LINE · SPREAD · PUNTOS TOTALES · PUNTOS POR EQUIPO)"):
        t_tot, t_res = st.tabs(["Puntos Totales y Por Equipo", "Money Line y Spread"])
        with t_tot:
            for it_i, it in enumerate(P["mercados_tot"]):
                render_barra_nba(it, f"tot_{it_i}_{it['label']}")
        with t_res:
            for ir_i, it in enumerate(P["mercados_res"]):
                render_barra_nba(it, f"res_{ir_i}_{it['label']}")

else:
    ht, at = P["ht"], P["at"]
    ek = f"nba_lib_{fecha_str}_{ht}_{at}"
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
    st.markdown(
        render_libreta_nba_html(ht, at, P["logs_h"] if eq_a == ht else P["logs_a"], eq_a, eq_a == ht, P["tot_ref"], P["patrones"]),
        unsafe_allow_html=True,
    )
