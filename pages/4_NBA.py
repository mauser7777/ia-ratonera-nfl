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

st.set_page_config(page_title="IA NBA · Tarjeta y Libreta L10", layout="wide")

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
    margin-bottom: 6px;
}
.team-code { font-size: 26px; font-weight: 800; color: #ffffff; letter-spacing: 0.5px; line-height: 1.1; }
.team-sub { font-size: 11px; color: #9aa0a6; text-transform: uppercase; letter-spacing: 1px; }
.proj-pill { font-size: 13px; color: #9ee6b8; font-weight: 600; }

/* Filas con barra de probabilidad */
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
    font-size: 15px;
    width: 46px;
    height: 46px;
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


def clave_nombre_corta(nombre):
    partes = norm_name(nombre).split()
    if len(partes) < 2:
        return norm_name(nombre)
    return f"{partes[0][0]}_{partes[-1]}"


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
    p = float(prob_pct) / 100.0
    b = float(cuota_dec) - 1.0
    if b <= 0.02:
        return 0.0
    f = (p * b - (1.0 - p)) / b
    if f <= 0:
        return 0.0
    return round(float(np.clip(f * 0.25 * 100.0, 1.0, 5.0)), 1)


def fmt_signed(val):
    return "PK" if val == 0 else f"{val:+.1f}"


def http_get_json(url, params=None, timeout=12):
    r = requests.get(url, params=params, headers=BROWSER_HEADERS, timeout=timeout)
    r.raise_for_status()
    return r.json()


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
            "home_ml": h_od.get("moneyLine"),
            "away_ml": a_od.get("moneyLine"),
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
def obtener_lesionados_nba_por_equipo():
    por_equipo, por_nombre = {}, {}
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
                    "estado": "fuera" if es_fuera else "dudoso",
                    "es_fuera": es_fuera,
                }
                por_equipo.setdefault(eq, []).append(info)
                por_nombre[norm_name(nom)] = info
                if eq:
                    por_nombre[(eq, clave_nombre_corta(nom))] = info
    except Exception:
        pass
    return por_equipo, por_nombre


def _fetch_l10_nba_equipo(team_id, team_abbr, fecha_limite):
    """Descarga los últimos 10 partidos reales jugados ANTES de fecha_limite."""
    if not team_id:
        return team_abbr, []
    try:
        data = http_get_json(
            f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/teams/{team_id}/schedule",
            timeout=10,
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
                "pf": pf, "pa": pa,
                "dif": pf - pa, "tot": pf + pa,
                "gano": pf > pa,
            })
        juegos.sort(key=lambda x: x["date"], reverse=True)
        return team_abbr, juegos[:10]
    except Exception:
        return team_abbr, []


@st.cache_data(ttl=1800, show_spinner="Descargando últimos 10 partidos reales de cada equipo NBA...")
def cargar_l10_nba(equipos_ids_tuple, fecha_str):
    res = {}
    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(_fetch_l10_nba_equipo, tid, eq, fecha_str) for eq, tid in equipos_ids_tuple]
        for f in as_completed(futs):
            eq, logs = f.result()
            res[eq] = logs
    return res


# --- 2. PROPS DE JUGADORES ON-DEMAND SOLO PARA EL PARTIDO SELECCIONADO ---
def _fetch_top_rotation_from_event(event_id, team_abbr):
    if not event_id:
        return []
    try:
        data = http_get_json(
            "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary",
            params={"event": event_id},
            timeout=10,
        )
        for tblk in (data.get("boxscore") or {}).get("players", []):
            t_ab = norm_nba_team((tblk.get("team") or {}).get("abbreviation", ""))
            if t_ab != team_abbr:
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
                ath = arow.get("athlete") or {}
                aid = str(ath.get("id", "")).strip()
                nom = ath.get("displayName") or ath.get("shortName") or ""
                st_arr = arow.get("stats") or []
                mins = parse_float(st_arr[min_idx]) if min_idx < len(st_arr) else 0.0
                if aid and nom and mins >= 16.0:
                    cands.append((mins, aid, nom, team_abbr))
            cands.sort(key=lambda x: x[0], reverse=True)
            return [{"athlete_id": aid, "nombre": nom, "team": eq} for _, aid, nom, eq in cands[:6]]
    except Exception:
        pass
    return []


def _fetch_nba_player_gamelog(meta):
    aid = meta["athlete_id"]
    try:
        data = http_get_json(
            f"https://site.web.api.espn.com/apis/common/v3/sports/basketball/nba/athletes/{aid}/gamelog",
            timeout=10,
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
    i_fg  = idx_col(["fieldgoalsmade-fieldgoalsattempted", "fg"], ["FG"])
    i_3p  = idx_col(["threepointfieldgoalsmade-threepointfieldgoalsattempted", "3pt"], ["3PT"])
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
                    "reb": reb, "ast": ast, "pra": pts + reb + ast,
                    "ra": reb + ast, "pr": pts + reb, "pa": pts + ast,
                    "opp": opp_ab, "is_home": is_home,
                })
    filas.sort(key=lambda x: x["game_date"])
    return meta, filas


@st.cache_data(ttl=1800, show_spinner="Calculando props de jugadores del partido (LightGBM)...")
def generar_props_partido_nba(ht, at, last_ev_h, last_ev_a, fecha_str, es_alta_prob, abs_spread, h_b2b, a_b2b, opp_pa_h, opp_pa_a, liga_ppg):
    jugadores_meta = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        f_h = ex.submit(_fetch_top_rotation_from_event, last_ev_h, ht)
        f_a = ex.submit(_fetch_top_rotation_from_event, last_ev_a, at)
        jugadores_meta.extend(f_h.result())
        jugadores_meta.extend(f_a.result())

    if not jugadores_meta:
        return []

    logs_jug = []
    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(_fetch_nba_player_gamelog, m) for m in jugadores_meta]
        for f in as_completed(futs):
            meta, gl = f.result()
            if gl:
                logs_jug.append((meta, gl))

    stat_cols = ["pts", "fgm", "reb", "ast", "tpm", "pra", "ra", "pr", "pa"]
    filas_train, filas_pred, reales_jug = [], [], {}

    for meta, gl in logs_jug:
        aid, eq = meta["athlete_id"], meta["team"]
        for gi in gl:
            if gi["game_date"] == fecha_str:
                reales_jug[aid] = gi
                break

        prev = [gi for gi in gl if gi["game_date"] < fecha_str and gi["min"] >= 10.0]
        if len(prev) < 5:
            continue
        hdf = pd.DataFrame(prev)

        for k in range(5, len(hdf)):
            w5 = hdf.iloc[k - 5:k]
            w10 = hdf.iloc[max(0, k - 10):k]
            cur = hdf.iloc[k]
            rt = {"min_L5": w5["min"].mean(), "min_L10": w10["min"].mean(), "is_home": cur["is_home"]}
            for sc in stat_cols:
                rt[f"{sc}_L5"] = w5[sc].mean()
                rt[f"{sc}_L10"] = w10[sc].mean()
                rt[f"{sc}_std"] = float(w10[sc].std() or 1.0)
                rt[f"y_{sc}"] = cur[sc]
            filas_train.append(rt)

        w5, w10 = hdf.tail(5), hdf.tail(10)
        if w5["min"].mean() < 20.0:
            continue
        es_h = (eq == ht)
        rp = {
            "athlete_id": aid, "Jugador": meta["nombre"], "Equipo": eq,
            "min_L5": w5["min"].mean(), "min_L10": w10["min"].mean(),
            "is_home": 1 if es_h else 0,
            "b2b": h_b2b if es_h else a_b2b,
            "opp_pa": opp_pa_h if es_h else opp_pa_a,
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
        return []

    configs = [
        dict(cat="Individual", nombre="Puntos", col="pts", min_norm=11.5, min_rat=9.5, paso_n=1, paso_r=2, min_sig=4.2, min_avg=10.5, dist="normal"),
        dict(cat="Individual", nombre="Tiros de Campo (FGM)", col="fgm", min_norm=4.5, min_rat=3.5, paso_n=1, paso_r=1, min_sig=1.9, min_avg=4.5, dist="mix"),
        dict(cat="Individual", nombre="Rebotes", col="reb", min_norm=4.5, min_rat=3.5, paso_n=1, paso_r=1, min_sig=1.8, min_avg=4.2, dist="mix"),
        dict(cat="Individual", nombre="Asistencias", col="ast", min_norm=3.5, min_rat=2.5, paso_n=1, paso_r=1, min_sig=1.6, min_avg=3.5, dist="mix"),
        dict(cat="Individual", nombre="Triples (3PM)", col="tpm", min_norm=1.5, min_rat=0.5, paso_n=1, paso_r=1, min_sig=1.0, min_avg=1.6, dist="poisson"),
        dict(cat="Combinado",  nombre="PRA (Pts+Reb+Ast)", col="pra", min_norm=18.5, min_rat=15.5, paso_n=1, paso_r=2, min_sig=5.5, min_avg=18.0, dist="normal"),
        dict(cat="Combinado",  nombre="Reb + Ast (RA)", col="ra", min_norm=7.5, min_rat=5.5, paso_n=1, paso_r=1, min_sig=2.5, min_avg=7.5, dist="normal"),
        dict(cat="Combinado",  nombre="Pts + Reb (PR)", col="pr", min_norm=15.5, min_rat=12.5, paso_n=1, paso_r=2, min_sig=4.9, min_avg=15.0, dist="normal"),
        dict(cat="Combinado",  nombre="Pts + Ast (PA)", col="pa", min_norm=15.5, min_rat=12.5, paso_n=1, paso_r=2, min_sig=4.9, min_avg=15.0, dist="normal"),
    ]

    pred_df = pd.DataFrame(filas_pred)
    train_df = pd.DataFrame(filas_train)
    usa_lgb = len(train_df) >= 60
    alpha_obj = 0.28 if es_alta_prob else 0.40
    z_alpha = abs(norm.ppf(alpha_obj))
    params_lgb = dict(n_estimators=100, learning_rate=0.04, max_depth=3, min_child_samples=15, random_state=42, verbose=-1)

    salida = []
    for cfg in configs:
        sc = cfg["col"]
        feats = ["min_L5", "min_L10", "is_home", f"{sc}_L5", f"{sc}_L10", f"{sc}_std"]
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
            adj_b2b = 0.96 if r["b2b"] else 1.0
            adj_pace = float(np.clip(r["opp_pa"] / max(100.0, liga_ppg), 0.94, 1.06))

            if usa_lgb:
                X_r = pred_df.loc[[idx_p], feats]
                pred_med = float(0.55 * m_med.predict(X_r)[0] + 0.45 * r[f"{sc}_L10"]) * adj_pace * adj_b2b
                p_ref = r[f"{sc}_p28"] if es_alta_prob else r[f"{sc}_p38"]
                pred_low = float(0.55 * m_low.predict(X_r)[0] + 0.45 * p_ref) * adj_pace * adj_b2b
            else:
                pred_med = (0.55 * r[f"{sc}_L5"] + 0.45 * r[f"{sc}_L10"]) * adj_pace * adj_b2b
                pred_low = (r[f"{sc}_p28"] if es_alta_prob else r[f"{sc}_p38"]) * adj_pace * adj_b2b

            pred_med = max(0.3, pred_med)
            pred_low = max(0.2, min(pred_low, pred_med))

            min_c = cfg["min_rat"] if es_alta_prob else cfg["min_norm"]
            paso = cfg["paso_r"] if es_alta_prob else cfg["paso_n"]

            if cfg["dist"] == "poisson":
                if es_alta_prob:
                    linea = 2.5 if pred_med >= 3.4 else (1.5 if pred_med >= 2.25 else 0.5)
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

            prob_pct = round(float(np.clip(prob * 100.0, 5.0, 90.0)), 1)
            vals_h = r[f"{sc}_vals"]
            hits = sum(v > linea for v in vals_h)
            tot_g = len(vals_h)
            hr = hits / max(1, tot_g)

            min_p = 68.0 if es_alta_prob else 58.0
            min_hr = 0.65 if es_alta_prob else 0.50
            if prob_pct < min_p or hr < min_hr:
                continue

            # Evaluación real si es fecha pasada
            real_info = reales_jug.get(r["athlete_id"])
            est_real, val_real = None, None
            if real_info is not None:
                val_real = float(real_info.get(sc, 0.0))
                est_real = "✅ GANADA" if val_real > linea else "❌ PERDIDA"

            alerta = "⚠️ Paliza" if abs_spread >= 12.5 else ("⚠️ B2B" if r["b2b"] else "")
            salida.append({
                "cat": cfg["cat"],
                "mercado": cfg["nombre"],
                "jugador": r["Jugador"],
                "equipo": r["Equipo"],
                "label": f"{r['Jugador']} ({r['Equipo']}) · {cfg['nombre']} ↑ {linea:.1f}",
                "sub": f"Proy IA: {pred_med:.1f} · Hit L{tot_g}: {hits}/{tot_g} · Min: {r['min_L5']:.0f}m {alerta}".strip(),
                "prob": prob_pct,
                "score": prob_pct + hr * 12.0 - (4.0 if abs_spread >= 12.5 else 0.0),
                "est_real": est_real,
                "val_real": val_real,
            })

    salida.sort(key=lambda x: x["score"], reverse=True)
    return salida


# --- 3. ANÁLISIS DE LIBRETA NBA (ÚLTIMOS 10 PARTIDOS REALES) ---
def analizar_libreta_nba(logs, linea_tot):
    if not logs:
        return None
    n = len(logs)
    wins = sum(1 for x in logs if x["gano"])
    losses = n - wins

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
    anoto_115 = sum(1 for x in logs if x["pf"] >= 115)
    anoto_120 = sum(1 for x in logs if x["pf"] >= 120)
    perm_108 = sum(1 for x in logs if x["pa"] <= 108)
    gano_10 = sum(1 for x in logs if x["dif"] >= 10)

    pf_sum = sum(x["pf"] for x in logs)
    pa_sum = sum(x["pa"] for x in logs)
    tot_sum = sum(x["tot"] for x in logs)
    pf_avg = pf_sum / n
    pa_avg = pa_sum / n
    tot_avg = tot_sum / n
    pf_l3 = sum(x["pf"] for x in logs[:3]) / min(3, n)

    return {
        "n": n, "wins": wins, "losses": losses,
        "racha_tipo": "G" if primero else "P", "racha_len": racha,
        "home_w": home_w, "home_n": len(home_g),
        "away_w": away_w, "away_n": len(away_g),
        "over_cnt": over_cnt, "anoto_115": anoto_115, "anoto_120": anoto_120,
        "perm_108": perm_108, "gano_10": gano_10,
        "pf_sum": pf_sum, "pa_sum": pa_sum, "dif_sum": pf_sum - pa_sum, "tot_sum": tot_sum,
        "pf_avg": pf_avg, "pa_avg": pa_avg, "dif_avg": (pf_sum - pa_sum) / n, "tot_avg": tot_avg,
        "pf_l3": pf_l3,
    }


def render_libreta_nba_html(ht, at, logs_eq, eq_sel, es_home_sel, linea_tot, patrones):
    st_eq = analizar_libreta_nba(logs_eq, linea_tot)
    if not st_eq:
        return "<div class='libreta-card'>Sin historial reciente disponible para este equipo.</div>"

    nom_full = NBA_TEAMS_FULL.get(eq_sel, eq_sel)
    rol_txt = "Local · últimos 10 partidos" if es_home_sel else "Visita · últimos 10 partidos"
    n = st_eq["n"]

    pat_html = "".join(f"<div style='margin:2px 0;'>{p}</div>" for p in patrones) if patrones else "<div style='color:#c7bfb3;'>Partido parejo sin tendencia extrema dominante.</div>"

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
    bullets.append(f"{st_eq['over_cnt']} de {n} pasaron de {linea_tot:.1f} puntos (línea del partido: {tend_tot}).")

    if st_eq["anoto_120"] >= 5:
        bullets.append(f"<span class='hl-green'>Anotó 120 o más puntos en {st_eq['anoto_120']} de {n}</span>.")
    elif st_eq["anoto_115"] >= 6:
        bullets.append(f"<span class='hl-green'>Anotó 115 o más puntos en {st_eq['anoto_115']} de {n}</span>.")

    if st_eq["perm_108"] >= 5:
        bullets.append(f"<span class='hl-green'>Permitió 108 puntos o menos en {st_eq['perm_108']} de {n}</span>.")

    if st_eq["gano_10"] >= 4:
        bullets.append(f"<span class='hl-green'>Ganó por 10 o más puntos en {st_eq['gano_10']} de {n}</span>.")

    diff_l3 = st_eq["pf_l3"] - st_eq["pf_avg"]
    if diff_l3 >= 4.5:
        bullets.append(f"Ofensiva <span class='hl-yellow'>en alza</span>: {st_eq['pf_l3']:.1f} pts en los últimos 3 contra {st_eq['pf_avg']:.1f} de promedio.")
    elif diff_l3 <= -4.5:
        bullets.append(f"Ofensiva <span class='hl-pink'>a la baja</span>: {st_eq['pf_l3']:.1f} pts en los últimos 3 contra {st_eq['pf_avg']:.1f} de promedio.")

    bullets.append(f"Promedio: anota <b>{st_eq['pf_avg']:.1f}</b> y permite <b>{st_eq['pa_avg']:.1f}</b>.")
    bullets_html = "".join(f"<div class='lib-bullet'>✎ {b}</div>" for b in bullets)

    rows_html = []
    for i, g in enumerate(logs_eq):
        j_lbl = "Último" if i == 0 else f"Hace {i + 1}"
        res_b = "<span class='badge-g'>G</span>" if g["gano"] else "<span class='badge-p'>P</span>"
        dif_str = f"{g['dif']:+d}"
        dif_cell = f"<span class='badge-y'>{dif_str}</span>" if abs(g["dif"]) <= 5 else dif_str
        tot_cell = f"<span class='badge-y'>{g['tot']}</span>" if g["tot"] > linea_tot else f"{g['tot']}"
        rows_html.append(
            f"<tr><td>{j_lbl}</td><td>{g['rival_txt']}</td><td>{res_b}</td>"
            f"<td>{g['pf']}-{g['pa']}</td><td>{dif_cell}</td><td>{tot_cell}</td></tr>"
        )

    tabla_html = "".join(rows_html)
    return (
        f"<div class='libreta-card'>"
        f"<div class='lib-title'>📒 Libreta · {ht} vs {at}</div>"
        f"<div class='lib-sub'>Últimos {n} partidos reales de cada equipo. Línea de total usada: {linea_tot:.1f} puntos.</div>"
        f"<div class='lib-repeat'><div class='lib-repeat-hdr'>Lo que se repite en este partido</div>{pat_html}</div>"
        f"<div class='lib-team-hdr'>"
        f"<div class='lib-avatar'>{eq_sel}</div>"
        f"<div><div class='lib-team-name'>{nom_full}</div><div class='lib-sub' style='margin:0;'>{rol_txt}</div></div>"
        f"</div>"
        f"{bullets_html}"
        f"<div class='lib-legend'><span class='hl-yellow'>amarillo</span> = patrón / pasa la línea / juego cerrado (≤5 pts) &nbsp; "
        f"<span class='hl-green'>verde</span> = racha ganadora &nbsp; <span class='hl-pink'>rosa</span> = racha perdedora</div>"
        f"<table class='lib-table'>"
        f"<thead><tr><th>Juego</th><th>Rival</th><th>Res.</th><th>Marcador</th><th>Dif.</th><th>Total</th></tr></thead>"
        f"<tbody>{tabla_html}"
        f"<tr class='lib-foot-row'><td colspan='3'>SUMA {n} juegos</td><td>{st_eq['pf_sum']}-{st_eq['pa_sum']}</td><td>{st_eq['dif_sum']:+d}</td><td>{st_eq['tot_sum']}</td></tr>"
        f"<tr><td colspan='3' style='color:#c7bfb3;'>Promedio por juego</td><td>{st_eq['pf_avg']:.1f}-{st_eq['pa_avg']:.1f}</td><td>{st_eq['dif_avg']:+.1f}</td><td>{st_eq['tot_avg']:.1f}</td></tr>"
        f"</tbody></table>"
        f"<div class='lib-note'>Salen de los marcadores reales de la temporada que usa el modelo. Son tendencias, no garantías: úsalas junto con el pick, las lesiones y la cuota justa.</div>"
        f"</div>"
    )


def evaluar_resultado_nba(m, juego):
    if not juego["terminado"] or juego["home_score"] is None or juego["away_score"] is None:
        return None, None
    hs, as_ = int(juego["home_score"]), int(juego["away_score"])
    marc = f"{juego['home']} {hs}-{as_} {juego['away']}"
    k, v = m.get("eval_key", ""), float(m.get("eval_val", 0.0))

    if k == "ml_h": ok = hs > as_
    elif k == "ml_a": ok = as_ > hs
    elif k == "sp_h":
        mc = (hs - as_) + v
        return ("⚪ PUSH" if mc == 0 else ("✅ GANADA" if mc > 0 else "❌ PERDIDA")), marc
    elif k == "sp_a":
        mc = (as_ - hs) + v
        return ("⚪ PUSH" if mc == 0 else ("✅ GANADA" if mc > 0 else "❌ PERDIDA")), marc
    elif k == "over_tot":
        tot = hs + as_
        return ("⚪ PUSH" if tot == v else ("✅ GANADA" if tot > v else "❌ PERDIDA")), marc
    elif k == "under_tot":
        tot = hs + as_
        return ("⚪ PUSH" if tot == v else ("✅ GANADA" if tot < v else "❌ PERDIDA")), marc
    elif k == "h_over":
        return ("⚪ PUSH" if hs == v else ("✅ GANADA" if hs > v else "❌ PERDIDA")), marc
    elif k == "h_under":
        return ("⚪ PUSH" if hs == v else ("✅ GANADA" if hs < v else "❌ PERDIDA")), marc
    elif k == "a_over":
        return ("⚪ PUSH" if as_ == v else ("✅ GANADA" if as_ > v else "❌ PERDIDA")), marc
    elif k == "a_under":
        return ("⚪ PUSH" if as_ == v else ("✅ GANADA" if as_ < v else "❌ PERDIDA")), marc
    elif k == "h_win_over":
        ok = (hs > as_) and ((hs + as_) > v)
    elif k == "a_win_over":
        ok = (as_ > hs) and ((hs + as_) > v)
    else:
        return None, None
    return ("✅ GANADA" if ok else "❌ PERDIDA"), marc


# --- ESTADO DEL BOLETO COMBINADO ---
if "nba_boleto" not in st.session_state:
    st.session_state["nba_boleto"] = []

# --- BARRA LATERAL ---
hoy_mx = (datetime.utcnow() - timedelta(hours=6)).date()

fecha_default = hoy_mx
aviso_salto = None
if not obtener_scoreboard_nba(hoy_mx.strftime("%Y-%m-%d")):
    for d_off in (1, 2, 3, -1):
        cand = hoy_mx + timedelta(days=d_off)
        if obtener_scoreboard_nba(cand.strftime("%Y-%m-%d")):
            fecha_default = cand
            aviso_salto = f"Hoy ({hoy_mx.strftime('%Y-%m-%d')}) no hay juegos de NBA; se cargó la jornada más cercana ({cand.strftime('%Y-%m-%d')})."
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
        "Estrategia del Pick Sugerido",
        ["Alta Probabilidad (75%–82% real)", "Valor Equilibrado (55%–70%)"],
        index=0,
    )
    es_alta_prob = modo_pick.startswith("Alta Probabilidad")
    bank_total = st.number_input("Tu Bankroll ($ MXN)", min_value=100, value=1000, step=100)

    if st.button("Actualizar datos y lesiones NBA"):
        st.cache_data.clear()
        st.rerun()

    st.divider()
    st.subheader(f"🧾 Tu Boleto NBA ({len(st.session_state['nba_boleto'])})")
    if st.session_state["nba_boleto"]:
        p_tot, c_tot = 1.0, 1.0
        for bi, b in enumerate(st.session_state["nba_boleto"]):
            p_tot *= (b["prob"] / 100.0)
            c_tot *= b["cuota"]
            st.caption(f"**{bi+1}. {b['partido']}** · {b['pick']} ({b['prob']:.1f}% @ `{b['cuota']:.2f}x`)")
        ev_b = ((p_tot * c_tot) - 1.0) * 100.0
        stake_sug = round(bank_total * (kelly_pct_bank(p_tot * 100, c_tot) / 100.0), 0)
        st.metric("Cuota Parlay", f"{c_tot:.2f}x", delta=f"Prob real: {p_tot*100:.1f}%")
        st.metric("Valor (+EV)", f"{ev_b:+.1f}%", delta=f"Sugerido: ${stake_sug:,.0f} MXN" if stake_sug > 0 else "Cuota justa/cara")
        if st.button("Limpiar boleto NBA"):
            st.session_state["nba_boleto"] = []
            st.rerun()
    else:
        st.caption("Pícale a `＋` o `+ BOLETO` en cualquier mercado o prop de jugador para armar tu parlay.")

# --- CARGA DE JORNADA ---
if aviso_salto and fecha_sel == fecha_default:
    st.info(aviso_salto)

juegos_dia = obtener_scoreboard_nba(fecha_str)
if not juegos_dia:
    st.warning(f"No hay partidos de NBA programados para el **{fecha_str}**. Cambia la fecha en la barra lateral.")
    st.stop()

ayer_str = (fecha_sel - timedelta(days=1)).strftime("%Y-%m-%d")
juegos_ayer = obtener_scoreboard_nba(ayer_str)
b2b_set = {x["home"] for x in juegos_ayer} | {x["away"] for x in juegos_ayer}

standings = obtener_standings_nba()
liga_ppg = float(np.mean([v["ppg"] for v in standings.values()])) if standings else 113.5
inj_por_eq, inj_por_nom = obtener_lesionados_nba_por_equipo() if not es_pasada else ({}, {})

equipos_ids = {}
for j in juegos_dia:
    equipos_ids[j["home"]] = j["home_id"]
    equipos_ids[j["away"]] = j["away_id"]

l10_map = cargar_l10_nba(tuple(sorted(equipos_ids.items())), fecha_str)

# --- PROCESAR CADA PARTIDO NBA ---
partidos_analizados = []
sigma_m, sigma_tot, sigma_eq = 11.8, 15.5, 10.6

for j in juegos_dia:
    ht, at = j["home"], j["away"]
    logs_h = l10_map.get(ht, [])
    logs_a = l10_map.get(at, [])
    lib_h_base = analizar_libreta_nba(logs_h, 225.5)
    lib_a_base = analizar_libreta_nba(logs_a, 225.5)

    st_h = standings.get(ht, {"ppg": liga_ppg, "oppg": liga_ppg, "record": "-"})
    st_a = standings.get(at, {"ppg": liga_ppg, "oppg": liga_ppg, "record": "-"})

    h_pf = 0.45 * st_h["ppg"] + 0.40 * (lib_h_base["pf_avg"] if lib_h_base else st_h["ppg"]) + 0.15 * (lib_h_base["pf_l3"] if lib_h_base else st_h["ppg"])
    h_pa = 0.50 * st_h["oppg"] + 0.50 * (lib_h_base["pa_avg"] if lib_h_base else st_h["oppg"])
    a_pf = 0.45 * st_a["ppg"] + 0.40 * (lib_a_base["pf_avg"] if lib_a_base else st_a["ppg"]) + 0.15 * (lib_a_base["pf_l3"] if lib_a_base else st_a["ppg"])
    a_pa = 0.50 * st_a["oppg"] + 0.50 * (lib_a_base["pa_avg"] if lib_a_base else st_a["oppg"])

    h_b2b, a_b2b = ht in b2b_set, at in b2b_set
    inj_h = inj_por_eq.get(ht, [])
    inj_a = inj_por_eq.get(at, [])
    out_h = sum(1 for x in inj_h if x["es_fuera"])
    out_a = sum(1 for x in inj_a if x["es_fuera"])

    proj_h = (h_pf + a_pa) / 2.0 + 1.2 - (1.8 if h_b2b else 0.0) + (0.7 if a_b2b else 0.0) - min(3.5, out_h * 0.7)
    proj_a = (a_pf + h_pa) / 2.0 - 1.2 - (1.8 if a_b2b else 0.0) + (0.7 if h_b2b else 0.0) - min(3.5, out_a * 0.7)

    margen_ia = proj_h - proj_a
    total_ia = proj_h + proj_a

    # Calibración con línea en vivo de ESPN si existe
    v_sp = j["spread_home_fav"]
    v_tot = j["over_under"]
    margen_fin = (0.60 * margen_ia + 0.40 * v_sp) if v_sp is not None else margen_ia
    total_fin = (0.60 * total_ia + 0.40 * v_tot) if v_tot is not None else total_ia

    spread_ref = round((v_sp if v_sp is not None else margen_ia) * 2.0) / 2.0
    total_ref = round((v_tot if v_tot is not None else total_ia) * 2.0) / 2.0

    exp_h = (total_fin + margen_fin) / 2.0
    exp_a = (total_fin - margen_fin) / 2.0

    p_ml_h = float(np.clip((1.0 - norm.cdf(0.0, loc=margen_fin, scale=sigma_m)) * 100.0, 5.0, 94.0))
    p_ml_a = round(100.0 - p_ml_h, 1)
    p_ml_h = round(p_ml_h, 1)

    fav_es_h = (margen_fin >= 0)
    fav_code = ht if fav_es_h else at
    dog_code = at if fav_es_h else ht
    abs_sp = max(0.5, abs(spread_ref))

    # Spread principal (ej. BOS -5.5 / NYK +5.5)
    sp_fav_line = -abs_sp
    sp_dog_line = +abs_sp
    mu_fav = abs(margen_fin)
    p_sp_fav = round(float(np.clip((1.0 - norm.cdf(abs_sp, loc=mu_fav, scale=sigma_m)) * 100.0, 5.0, 93.0)), 1)
    p_sp_dog = round(100.0 - p_sp_fav, 1)

    p_over = round(float(np.clip((1.0 - norm.cdf(total_ref, loc=total_fin, scale=sigma_tot)) * 100.0, 5.0, 93.0)), 1)
    p_under = round(100.0 - p_over, 1)

    # Combo: Favorito gana + Over alternativo (-8.5 pts)
    alt_tot_combo = round((total_ref - 8.5) * 2.0) / 2.0
    p_ov_combo = float(1.0 - norm.cdf(alt_tot_combo, loc=total_fin, scale=sigma_tot))
    p_fav_combo = round(float(np.clip((max(p_ml_h, p_ml_a) / 100.0) * p_ov_combo * 100.0, 5.0, 88.0)), 1)

    mercados_main = [
        {"label": f"{ht} gana (ML)", "prob": p_ml_h, "cuota_def": americano_a_dec(j["home_ml"]), "eval_key": "ml_h", "eval_val": 0.0},
        {"label": f"{at} gana (ML)", "prob": p_ml_a, "cuota_def": americano_a_dec(j["away_ml"]), "eval_key": "ml_a", "eval_val": 0.0},
        {"label": f"{fav_code} {fmt_signed(sp_fav_line)}", "prob": p_sp_fav, "cuota_def": 1.91,
         "eval_key": "sp_h" if fav_es_h else "sp_a", "eval_val": sp_fav_line},
        {"label": f"{dog_code} {fmt_signed(sp_dog_line)}", "prob": p_sp_dog, "cuota_def": 1.91,
         "eval_key": "sp_a" if fav_es_h else "sp_h", "eval_val": sp_dog_line},
        {"label": f"Over {total_ref:.1f} pts", "prob": p_over, "cuota_def": 1.91, "eval_key": "over_tot", "eval_val": total_ref},
        {"label": f"Under {total_ref:.1f} pts", "prob": p_under, "cuota_def": 1.91, "eval_key": "under_tot", "eval_val": total_ref},
        {"label": f"{fav_code} gana + Over {alt_tot_combo:.1f}", "prob": p_fav_combo, "cuota_def": None,
         "eval_key": "h_win_over" if fav_es_h else "a_win_over", "eval_val": alt_tot_combo},
    ]

    # Más mercados de partido (Spreads alternativos seguros, Totales Alt y Puntos por Equipo)
    sp_fav_alt = round((-abs_sp + 6.5) * 2.0) / 2.0  # Colchón +6.5 pts al favorito
    p_sp_fav_alt = round(float(np.clip((1.0 - norm.cdf(-sp_fav_alt, loc=mu_fav, scale=sigma_m)) * 100.0, 5.0, 92.0)), 1)

    tot_ov_alt = round((total_ref - 10.5) * 2.0) / 2.0
    p_tot_ov_alt = round(float(np.clip((1.0 - norm.cdf(tot_ov_alt, loc=total_fin, scale=sigma_tot)) * 100.0, 5.0, 92.0)), 1)
    tot_un_alt = round((total_ref + 10.5) * 2.0) / 2.0
    p_tot_un_alt = round(float(np.clip(norm.cdf(tot_un_alt, loc=total_fin, scale=sigma_tot) * 100.0, 5.0, 92.0)), 1)

    ln_h_eq = np.floor(exp_h) + 0.5
    ln_a_eq = np.floor(exp_a) + 0.5
    ln_h_alt = np.floor(exp_h - 7.5) + 0.5
    ln_a_alt = np.floor(exp_a - 7.5) + 0.5

    p_h_alt = round(float(np.clip((1.0 - norm.cdf(ln_h_alt, loc=exp_h, scale=sigma_eq)) * 100.0, 5.0, 90.0)), 1)
    p_a_alt = round(float(np.clip((1.0 - norm.cdf(ln_a_alt, loc=exp_a, scale=sigma_eq)) * 100.0, 5.0, 90.0)), 1)
    p_h_std = round(float(np.clip((1.0 - norm.cdf(ln_h_eq, loc=exp_h, scale=sigma_eq)) * 100.0, 5.0, 90.0)), 1)
    p_a_std = round(float(np.clip((1.0 - norm.cdf(ln_a_eq, loc=exp_a, scale=sigma_eq)) * 100.0, 5.0, 90.0)), 1)

    mercados_extra = [
        {"label": f"{fav_code} {fmt_signed(sp_fav_alt)} (Spread Alt)", "prob": p_sp_fav_alt,
         "eval_key": "sp_h" if fav_es_h else "sp_a", "eval_val": sp_fav_alt, "tag": "ALTA PROB · SPREAD ALTERNATIVO"},
        {"label": f"Over {tot_ov_alt:.1f} pts (Total Alt)", "prob": p_tot_ov_alt,
         "eval_key": "over_tot", "eval_val": tot_ov_alt, "tag": "ALTA PROB · TOTAL ALT"},
        {"label": f"Under {tot_un_alt:.1f} pts (Total Alt)", "prob": p_tot_un_alt,
         "eval_key": "under_tot", "eval_val": tot_un_alt, "tag": "ALTA PROB · UNDER ALT"},
        {"label": f"{ht} ↑ {ln_h_alt:.1f} pts (Equipo Alt)", "prob": p_h_alt,
         "eval_key": "h_over", "eval_val": ln_h_alt, "tag": "ALTA PROB · PUNTOS EQUIPO"},
        {"label": f"{at} ↑ {ln_a_alt:.1f} pts (Equipo Alt)", "prob": p_a_alt,
         "eval_key": "a_over", "eval_val": ln_a_alt, "tag": "ALTA PROB · PUNTOS EQUIPO"},
        {"label": f"{ht} ↑ {ln_h_eq:.1f} pts (Estándar)", "prob": p_h_std,
         "eval_key": "h_over", "eval_val": ln_h_eq, "tag": "PUNTOS EQUIPO"},
        {"label": f"{at} ↑ {ln_a_eq:.1f} pts (Estándar)", "prob": p_a_std,
         "eval_key": "a_over", "eval_val": ln_a_eq, "tag": "PUNTOS EQUIPO"},
    ]

    # Detectar patrones que se repiten en la Libreta L10
    patrones = []
    lib_h = analizar_libreta_nba(logs_h, total_ref)
    lib_a = analizar_libreta_nba(logs_a, total_ref)
    if lib_h and lib_h["home_n"] >= 3 and lib_h["home_w"] / lib_h["home_n"] >= 0.75:
        patrones.append(f"<span class='hl-green'>{ht} es fuerte en casa</span> ({lib_h['home_w']}/{lib_h['home_n']}).")
    if lib_a and lib_a["away_n"] >= 3 and lib_a["away_w"] / lib_a["away_n"] >= 0.75:
        patrones.append(f"<span class='hl-green'>{at} gana fuera</span> ({lib_a['away_w']}/{lib_a['away_n']}).")
    if lib_h and lib_a and lib_h["over_cnt"] >= 6 and lib_a["over_cnt"] >= 6:
        patrones.append(f"<span class='hl-yellow'>Ambos superan {total_ref:.1f} pts</span> ({lib_h['over_cnt']}/10 y {lib_a['over_cnt']}/10).")
    elif lib_h and lib_a and lib_h["over_cnt"] <= 4 and lib_a["over_cnt"] <= 4:
        patrones.append(f"<span class='hl-yellow'>Tendencia a bajas</span> (pasan de {total_ref:.1f} solo {lib_h['over_cnt']}/10 y {lib_a['over_cnt']}/10).")
    if h_b2b and not a_b2b:
        patrones.append(f"<span class='hl-pink'>{ht} juega Back-to-Back</span> (jugó anoche).")
    elif a_b2b and not h_b2b:
        patrones.append(f"<span class='hl-pink'>{at} juega Back-to-Back</span> (jugó anoche).")

    # Selección de Apuesta Sugerida
    if es_alta_prob:
        pool_seg = [m for m in mercados_extra[:5] if 74.0 <= m["prob"] <= 85.0]
        if max(p_ml_h, p_ml_a) >= 74.0:
            pool_seg.append(mercados_main[0] if fav_es_h else mercados_main[1])
        pick_sug = max(pool_seg, key=lambda x: x["prob"] - (10.0 if x["prob"] > 86.0 else 0.0)) if pool_seg else mercados_extra[0]
        cuota_min = round(cuota_justa(pick_sug["prob"]) * 1.03, 2)
        tag_sug = pick_sug.get("tag", "ALTA PROBABILIDAD · CONFLUENCIA IA + L10")
        desc_sug = (
            f"La IA proyecta {pick_sug['prob']:.1f}% de acierto real (marcador estimado {ht} {exp_h:.1f} - {exp_a:.1f} {at}). "
            f"Juégala derecha o en parlay corto de 2 patas solo si tu casa paga {cuota_min:.2f} o más."
        )
    else:
        p_fav_ml = max(p_ml_h, p_ml_a)
        if p_fav_ml >= 68.0:
            pick_sug = mercados_main[2]  # Spread favorito
            tag_sug = f"FAVORITO · SPREAD {fmt_signed(sp_fav_line)}"
            cuota_min = round(cuota_justa(pick_sug["prob"]) * 1.03, 2)
            desc_sug = (
                f"{fav_code} tiene {p_fav_ml:.1f}% de ganar, pero su ML paga bajo. "
                f"El spread {fmt_signed(sp_fav_line)} tiene {pick_sug['prob']:.1f}% y mejor cuota. "
                f"Valida la cuota real de tu casa arriba."
            )
        else:
            pick_sug = mercados_main[0] if fav_es_h else mercados_main[1]
            tag_sug = "PICK PRINCIPAL · MONEY LINE"
            cuota_min = round(cuota_justa(pick_sug["prob"]) * 1.03, 2)
            desc_sug = (
                f"Duelo parejo con ventaja estructural para {fav_code} ({pick_sug['prob']:.1f}%). "
                f"Juégala solo si tu casa paga {cuota_min:.2f} o más."
            )

    senales_verdes = []
    if h_pf > a_pf + 4.0 and h_pa < a_pa - 2.0:
        senales_verdes.append(f"{ht} domina ataque + defensa")
    elif a_pf > h_pf + 4.0 and a_pa < h_pa - 2.0:
        senales_verdes.append(f"{at} domina ataque + defensa")
    elif fav_es_h:
        senales_verdes.append(f"{ht} favorito en casa ({p_ml_h:.0f}%)")
    else:
        senales_verdes.append(f"{at} favorito de visita ({p_ml_a:.0f}%)")
    if abs_sp >= 12.5:
        senales_verdes.append(f"Riesgo de paliza ({fmt_signed(sp_fav_line)}) · Cuidado con props 4Q")

    titulo_tab = (
        f"{ht} {j['home_score']}-{j['away_score']} {at}"
        if (j["terminado"] and j["home_score"] is not None)
        else f"{ht} vs {at} ({j['hora']})"
    )

    partidos_analizados.append({
        "titulo": titulo_tab, "juego": j, "ht": ht, "at": at,
        "exp_h": exp_h, "exp_a": exp_a, "total_fin": total_fin,
        "total_ref": total_ref, "abs_sp": abs_sp,
        "h_b2b": h_b2b, "a_b2b": a_b2b,
        "opp_pa_h": a_pa, "opp_pa_a": h_pa,
        "mercados_main": mercados_main, "mercados_extra": mercados_extra,
        "pick_sug": pick_sug, "tag_sug": tag_sug, "desc_sug": desc_sug, "cuota_min": cuota_min,
        "senales_verdes": senales_verdes, "inj_h": inj_h, "inj_a": inj_a,
        "logs_h": logs_h, "logs_a": logs_a, "patrones": patrones,
    })

# --- ENCABEZADO Y SELECTOR DE PARTIDO ---
st.title("🏀 IA NBA · Tarjeta de Valor, Props y Libreta L10")
st.caption(f"Jornada **{fecha_str}** · {len(partidos_analizados)} partidos · Modo: **{modo_pick}**")

if any(p["juego"]["terminado"] for p in partidos_analizados):
    gan_d, per_d = 0, 0
    for p in partidos_analizados:
        est, _ = evaluar_resultado_nba(p["pick_sug"], p["juego"])
        if est == "✅ GANADA": gan_d += 1
        elif est == "❌ PERDIDA": per_d += 1
    if (gan_d + per_d) > 0:
        st.success(f"Auditoría de picks sugeridos ({fecha_str}): **{gan_d} de {gan_d + per_d} ganados ({gan_d/(gan_d+per_d)*100:.1f}%)**")

titulos = [p["titulo"] for p in partidos_analizados]
sel_idx = st.selectbox("Elige el partido a analizar:", range(len(titulos)), format_func=lambda i: titulos[i])
P = partidos_analizados[sel_idx]

vista_sel = st.radio(
    "Vista",
    ["📊 Tarjeta de Partido y Props", "📒 Libreta (Últimos 10 Partidos)"],
    horizontal=True,
    label_visibility="collapsed",
)

# ==========================================================
# VISTA 1: TARJETA DEL PARTIDO + PROPS DE JUGADORES
# ==========================================================
if vista_sel.startswith("📊"):
    ht, at, j = P["ht"], P["at"], P["juego"]
    est_sug, marc_real = evaluar_resultado_nba(P["pick_sug"], j)

    marc_hdr = (
        f"<div class='proj-pill'>Final: {marc_real}</div>"
        if marc_real
        else f"<div class='proj-pill'>Proy {P['exp_h']:.1f} - {P['exp_a']:.1f} · Total {P['total_fin']:.1f}</div>"
    )
    st.markdown(
        f"<div class='match-card'>"
        f"<div class='match-header'>"
        f"<div><div class='team-code'>{ht}</div><div class='team-sub'>LOCAL · {j['hora']}</div></div>"
        f"<div style='color:#9aa0a6;font-weight:700;font-size:13px;'>VS</div>"
        f"<div style='text-align:right;'><div class='team-code'>{at}</div><div class='team-sub'>VISITA</div>{marc_hdr}</div>"
        f"</div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    def render_barra(label, prob, idx_key, cuota_def=None, sub_txt="", est_real=None, val_real_txt=""):
        justa = cuota_justa(prob)
        c_add, c_bar, c_pct, c_inp = st.columns([0.65, 4.4, 1.15, 1.25])

        key_cuota = f"nba_c_{fecha_str}_{ht}_{at}_{idx_key}"
        def_c = float(cuota_def) if cuota_def else justa

        with c_inp:
            cuota_usr = st.number_input(
                "cuota", min_value=1.01, max_value=25.0, value=round(def_c, 2),
                step=0.01, format="%.2f", key=key_cuota, label_visibility="collapsed"
            )

        ev_pct = ((prob / 100.0) * cuota_usr - 1.0) * 100.0
        fill_cls = "bar-fill-high" if prob >= 75.0 else "bar-fill"

        badge_r = ""
        if est_real == "✅ GANADA":
            badge_r = f" &nbsp; <b style='color:#4ade80;'>{est_real}{val_real_txt}</b>"
        elif est_real == "❌ PERDIDA":
            badge_r = f" &nbsp; <b style='color:#f87171;'>{est_real}{val_real_txt}</b>"
        elif est_real == "⚪ PUSH":
            badge_r = f" &nbsp; <b style='color:#cbd5e1;'>{est_real}</b>"

        with c_add:
            if st.button("＋", key=f"nba_add_{fecha_str}_{ht}_{at}_{idx_key}", help="Agregar al boleto NBA"):
                st.session_state["nba_boleto"].append({
                    "partido": f"{ht} vs {at}",
                    "pick": label, "prob": prob, "cuota": cuota_usr
                })
                st.toast(f"Agregado al boleto: {label}")
                st.rerun()

        sub_html = f"<div class='bar-sub'>{sub_txt}</div>" if sub_txt else ""
        with c_bar:
            st.markdown(
                f"<div class='bar-wrap'>"
                f"<div><span class='bar-title'>{label}</span><span class='bar-fair'>justa {justa:.2f}</span>{badge_r}</div>"
                f"{sub_html}"
                f"<div class='bar-track'><div class='{fill_cls}' style='width:{min(100, prob):.1f}%;'></div></div>"
                f"</div>",
                unsafe_allow_html=True,
            )

        with c_pct:
            ev_html = f"<div class='ev-pos'>+{ev_pct:.1f}% EV</div>" if ev_pct >= 0.5 else (f"<div class='ev-neg'>{ev_pct:.1f}%</div>" if cuota_usr != round(justa, 2) else "")
            st.markdown(f"<div class='pct-txt'>{prob:.1f}%</div>{ev_html}", unsafe_allow_html=True)

    # 1. Mercados principales del partido
    for i_m, m in enumerate(P["mercados_main"]):
        est_r, _ = evaluar_resultado_nba(m, j)
        render_barra(m["label"], m["prob"], f"main_{i_m}", m.get("cuota_def"), est_real=est_r)

    # 2. Más mercados de partido (Spreads Alt, Totales Alt, Puntos por Equipo)
    with st.expander("▶ MÁS MERCADOS DE PARTIDO (SPREADS ALT · TOTALES ALT · PUNTOS POR EQUIPO)"):
        for i_e, me in enumerate(P["mercados_extra"]):
            est_r, _ = evaluar_resultado_nba(me, j)
            render_barra(me["label"], me["prob"], f"ext_{i_e}", est_real=est_r)

    # 3. Props de Jugadores del partido (9 mercados: Pts, FGM, Reb, Ast, 3PM, PRA, RA, PR, PA)
    with st.expander("▶ PROPS DE JUGADORES (PTS · TIROS FGM · REB · AST · 3PM · PRA · RA · PR · PA)"):
        last_ev_h = P["logs_h"][0]["event_id"] if P["logs_h"] else ""
        last_ev_a = P["logs_a"][0]["event_id"] if P["logs_a"] else ""

        props_raw = generar_props_partido_nba(
            ht, at, last_ev_h, last_ev_a, fecha_str, es_alta_prob,
            P["abs_sp"], P["h_b2b"], P["a_b2b"], P["opp_pa_h"], P["opp_pa_a"], liga_ppg
        )

        # Filtrar lesionados OUT / Questionable en vivo
        props_limpios = []
        vetados_props = []
        for pr in props_raw:
            if not es_pasada:
                les = inj_por_nom.get(norm_name(pr["jugador"])) or inj_por_nom.get((pr["equipo"], clave_nombre_corta(pr["jugador"])))
                if les and les["es_fuera"]:
                    vetados_props.append(f"{pr['jugador']} ({les['estado']})")
                    continue
                if les:
                    pr = dict(pr)
                    pr["sub"] = pr["sub"] + f" · ⚠️ {les['estado'].upper()}"
            props_limpios.append(pr)

        if not props_limpios:
            st.caption("No se encontraron props de alta confianza con los filtros actuales para este partido.")
        else:
            c_f1, c_f2 = st.columns([2, 2])
            with c_f1:
                filtro_cat = st.radio("Tipo de prop", ["Todos", "Individual", "Combinado"], horizontal=True, key=f"fcat_{ht}_{at}")
            with c_f2:
                merc_opts = ["Todos los mercados"] + sorted(list({x["mercado"] for x in props_limpios}))
                filtro_merc = st.selectbox("Filtrar mercado:", merc_opts, key=f"fmerc_{ht}_{at}", label_visibility="collapsed")

            lista_ver = props_limpios
            if filtro_cat != "Todos":
                lista_ver = [x for x in lista_ver if x["cat"] == filtro_cat]
            if filtro_merc != "Todos los mercados":
                lista_ver = [x for x in lista_ver if x["mercado"] == filtro_merc]

            for i_p, pr in enumerate(lista_ver[:18]):
                vr_txt = f" ({pr['val_real']:.0f})" if pr["val_real"] is not None else ""
                render_barra(
                    pr["label"], pr["prob"], f"prop_{i_p}_{pr['jugador']}_{pr['mercado']}",
                    sub_txt=pr["sub"], est_real=pr["est_real"], val_real_txt=vr_txt
                )

            if vetados_props:
                st.caption("Excluidos por lesión (OUT): " + ", ".join(sorted(set(vetados_props))))

    # 4. Caja verde de Apuesta Sugerida + % del Bank + Botón + BOLETO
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
            st.session_state["nba_boleto"].append({
                "partido": f"{ht} vs {at}",
                "pick": ps["label"], "prob": ps["prob"], "cuota": P["cuota_min"]
            })
            st.toast(f"Sugerida agregada: {ps['label']}")
            st.rerun()

    # 5. Chips verdes de señal + chips amarillos de lesionados
    chips_html = "".join(f"<span class='chip-green'>{s}</span>" for s in P["senales_verdes"])
    for inj in P["inj_h"][:7]:
        chips_html += f"<span class='chip-inj'>{ht} · {inj['nombre']} ({inj['pos']}) {inj['estado']}</span>"
    for inj in P["inj_a"][:7]:
        chips_html += f"<span class='chip-inj'>{at} · {inj['nombre']} ({inj['pos']}) {inj['estado']}</span>"
    if not P["inj_h"] and not P["inj_a"] and not es_pasada:
        chips_html += "<span class='chip-green'>Sin lesionados reportados en ESPN</span>"

    st.markdown(f"<div class='chips-row'>{chips_html}</div>", unsafe_allow_html=True)

# ==========================================================
# VISTA 2: LIBRETA · ÚLTIMOS 10 PARTIDOS NBA
# ==========================================================
else:
    ht, at = P["ht"], P["at"]
    eq_key = f"nba_lib_eq_{fecha_str}_{ht}_{at}"
    if eq_key not in st.session_state:
        st.session_state[eq_key] = ht

    c_t1, c_t2 = st.columns(2)
    with c_t1:
        if st.button(f"{ht} (Local)", use_container_width=True,
                     type="primary" if st.session_state[eq_key] == ht else "secondary"):
            st.session_state[eq_key] = ht
            st.rerun()
    with c_t2:
        if st.button(f"{at} (Visita)", use_container_width=True,
                     type="primary" if st.session_state[eq_key] == at else "secondary"):
            st.session_state[eq_key] = at
            st.rerun()

    eq_act = st.session_state[eq_key]
    es_h_act = (eq_act == ht)
    logs_act = P["logs_h"] if es_h_act else P["logs_a"]

    html_lib = render_libreta_nba_html(ht, at, logs_act, eq_act, es_h_act, P["total_ref"], P["patrones"])
    st.markdown(html_lib, unsafe_allow_html=True)
