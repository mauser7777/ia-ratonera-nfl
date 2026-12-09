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

st.set_page_config(page_title="IA NBA · Picks, Parlays y Auditoría", layout="wide")

BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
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

ESTATUS_VETO = {
    "out", "doubtful", "injured", "ir", "suspended", "inactive", "g league", "rest"
}

TODOS_MERCADOS_NBA = [
    "Money Line",
    "Spread",
    "Puntos Totales",
    "Puntos por Equipo",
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

ODDS_API_NBA_MARKETS = {
    "Money Line": ("h2h", "h2h"),
    "Spread": ("spreads", "alternate_spreads"),
    "Puntos Totales": ("totals", "alternate_totals"),
    "Puntos (Jugador)": ("player_points", "player_points_alternate"),
    "Rebotes (Jugador)": ("player_rebounds", "player_rebounds_alternate"),
    "Asistencias (Jugador)": ("player_assists", "player_assists_alternate"),
    "Triples (3PM)": ("player_threes", "player_threes_alternate"),
    "PRA (Pts+Reb+Ast)": ("player_points_rebounds_assists", "player_points_rebounds_assists_alternate"),
    "Reb + Ast (RA)": ("player_rebounds_assists", "player_rebounds_assists_alternate"),
    "Pts + Reb (PR)": ("player_points_rebounds", "player_points_rebounds_alternate"),
    "Pts + Ast (PA)": ("player_points_assists", "player_points_assists_alternate"),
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
    s = unicodedata.normalize("NFKD", str(nombre)).encode("ascii", "ignore").decode("ascii")
    s = s.lower().replace(".", "").replace("'", "").replace("-", " ")
    s = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", s)
    return " ".join(s.split())


def clave_nombre_corta(nombre):
    partes = norm_name(nombre).split()
    if len(partes) < 2:
        return norm_name(nombre)
    return f"{partes[0][0]}_{partes[-1]}"


def nombres_coinciden(a, b):
    na, nb = norm_name(a), norm_name(b)
    if not na or not nb:
        return False
    return (na == nb) or (clave_nombre_corta(na) == clave_nombre_corta(nb))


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
        limpio = str(iso_str).replace("Z", "+00:00")
        dt = datetime.fromisoformat(limpio)
        # Convertir a hora centro de México (UTC-6) para alinear con jornada nocturna
        dt_mx = dt.replace(tzinfo=None) - timedelta(hours=6)
        return dt_mx.strftime("%Y-%m-%d")
    except Exception:
        return str(iso_str)[:10]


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
    return (100.0 / abs(us)) + 1.0 if us < 0 else (us / 100.0) + 1.0


def estimar_momio_casa(prob_pct, margen=1.05):
    prob_vig = min(0.93, max(0.12, (prob_pct / 100.0) * margen))
    return max(1.06, round(1.0 / prob_vig, 2))


def fmt_signed(val):
    return "PK" if val == 0 else f"{val:+.1f}"


def http_get_json(url, params=None, timeout=12):
    r = requests.get(url, params=params, headers=BROWSER_HEADERS, timeout=timeout)
    r.raise_for_status()
    return r.json()


def recalcular_prob_nba(row, nueva_linea):
    dist = row.get("_dist", "normal")
    mu = float(row.get("_mu", 0.0))
    sigma = max(float(row.get("_sigma", 1.0)), 0.4)

    if dist == "ml":
        return float(row["Prob_IA_%"])
    elif dist == "spread":
        prob = float(1.0 - norm.cdf(-float(nueva_linea), loc=mu, scale=sigma))
    elif dist == "total":
        if row.get("_dir") == "Over":
            prob = float(1.0 - norm.cdf(float(nueva_linea), loc=mu, scale=sigma))
        else:
            prob = float(norm.cdf(float(nueva_linea), loc=mu, scale=sigma))
    elif dist == "poisson":
        k = int(np.floor(float(nueva_linea)))
        prob = float(1.0 - poisson.cdf(k, mu=max(0.1, mu)))
    elif dist == "mix_count":
        p_n = float(1.0 - norm.cdf(float(nueva_linea), loc=mu, scale=sigma))
        p_p = float(1.0 - poisson.cdf(int(np.floor(float(nueva_linea))), mu=max(0.5, mu)))
        prob = 0.65 * p_n + 0.35 * p_p
    else:
        prob = float(1.0 - norm.cdf(float(nueva_linea), loc=mu, scale=sigma))

    return round(float(np.clip(prob * 100.0, 5.0, 94.0)), 1)


# --- 1. APIS ESPN NBA (GRATIS, SIN LLAVE, SIN BLOQUEOS EN NUBE) ---
@st.cache_data(ttl=900, show_spinner=False)
def obtener_scoreboard_nba(fecha_str):
    ymd = fecha_str.replace("-", "")
    try:
        data = http_get_json(
            "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard",
            params={"dates": ymd},
        )
    except Exception:
        return []

    juegos = []
    for ev in data.get("events", []):
        comp = (ev.get("competitions") or [{}])[0]
        ht, at, h_id, a_id, hs, as_ = "", "", "", "", None, None
        for c in comp.get("competitors") or []:
            t_obj = c.get("team") or {}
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

        # Extraer momios en vivo de ESPN (Spread, Over/Under, Moneylines)
        odds_list = comp.get("odds") or []
        od = odds_list[0] if odds_list else {}
        h_od = od.get("homeTeamOdds") or {}
        a_od = od.get("awayTeamOdds") or {}

        spread_home_fav = None  # >0 si el local es favorito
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

        if terminado and hs is not None and as_ is not None:
            etiq = f"{at} @ {ht} [{as_}-{hs} Final]"
        elif en_vivo and hs is not None and as_ is not None:
            etiq = f"EN VIVO · {at} @ {ht} [{as_}-{hs}]"
        else:
            etiq = f"{at} @ {ht}"

        juegos.append({
            "event_id": str(ev.get("id", "")),
            "home_team": ht, "away_team": at,
            "home_id": h_id, "away_id": a_id,
            "home_score": hs, "away_score": as_,
            "state": "FINAL" if terminado else ("LIVE" if en_vivo else "FUT"),
            "terminado": terminado, "en_vivo": en_vivo,
            "spread_home_fav": spread_home_fav,
            "over_under": over_under,
            "home_ml": h_od.get("moneyLine"),
            "away_ml": a_od.get("moneyLine"),
            "fuente_odds": (od.get("provider") or {}).get("name", "ESPN") if od else "",
            "partido_filtro": etiq,
            "game_key": "-".join(sorted([ht, at])),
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
        smap = {s.get("name"): s.get("value") for s in ent.get("stats", []) if s.get("name")}
        w = int(float(smap.get("wins") or 0))
        l_ = int(float(smap.get("losses") or 0))
        gp = max(1.0, float(smap.get("gamesPlayed") or (w + l_) or 1.0))

        ppg = float(smap.get("avgPointsFor") or 0.0)
        oppg = float(smap.get("avgPointsAgainst") or 0.0)
        if ppg <= 50.0:
            pf_tot = float(smap.get("pointsFor") or 0.0)
            ppg = (pf_tot / gp) if pf_tot > 100 else 113.5
        if oppg <= 50.0:
            pa_tot = float(smap.get("pointsAgainst") or 0.0)
            oppg = (pa_tot / gp) if pa_tot > 100 else 113.5

        eqs[ab] = {
            "ppg": ppg, "oppg": oppg,
            "diff": ppg - oppg,
            "win_pct": float(smap.get("winPercent") or (w / gp)),
            "record": f"{w}-{l_}",
        }
    return eqs


@st.cache_data(ttl=1800, show_spinner="Consultando reporte de lesionados NBA en vivo...")
def obtener_lesionados_nba():
    por_nombre, por_equipo_corta = {}, {}
    total, err = 0, None
    try:
        data = http_get_json("https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries", timeout=15)
        for team_block in data.get("injuries", []):
            t_ab = norm_nba_team(TEAM_NAME_TO_NBA.get(team_block.get("displayName", ""), ""))
            for item in team_block.get("injuries", []):
                ath = item.get("athlete", {}) or {}
                nombre = ath.get("displayName") or ath.get("fullName") or ""
                if not nombre:
                    continue
                ath_team = norm_nba_team((ath.get("team") or {}).get("abbreviation", "")) or t_ab
                status_raw = str(item.get("status", "")).strip()
                details = item.get("details", {}) or {}
                les_tipo = str(details.get("type", "") or "").strip()
                st_low = status_raw.lower()

                if any(v in st_low for v in ESTATUS_VETO):
                    cat = "OUT"
                elif "questionable" in st_low or "day-to-day" in st_low or "probable" in st_low:
                    cat = "QUESTIONABLE"
                elif st_low in ("active", "healthy", ""):
                    continue
                else:
                    cat = "QUESTIONABLE"

                info = {
                    "jugador": nombre, "equipo": ath_team,
                    "status": status_raw or "Lesionado",
                    "categoria": cat, "lesion": les_tipo,
                }
                por_nombre[norm_name(nombre)] = info
                if ath_team:
                    por_equipo_corta[(ath_team, clave_nombre_corta(nombre))] = info
                total += 1
    except Exception as e:
        err = f"No se pudo conectar al reporte de lesionados NBA ({e})."
    return por_nombre, por_equipo_corta, total, err


def buscar_lesion_nba(jugador, equipo, por_nombre, por_equipo_corta):
    info = por_nombre.get(norm_name(jugador))
    if info:
        return info
    return por_equipo_corta.get((norm_nba_team(equipo), clave_nombre_corta(jugador)))


# --- 2. DETECCIÓN RÁPIDA DE ROTACIÓN ACTIVA + DESCARGA DE GAME LOGS NBA ---
def _fetch_boxscore_top_players(event_id, equipos_objetivo):
    encontrados = {}
    try:
        data = http_get_json(
            "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary",
            params={"event": event_id},
            timeout=10,
        )
        for tblk in (data.get("boxscore") or {}).get("players", []):
            t_ab = norm_nba_team((tblk.get("team") or {}).get("abbreviation", ""))
            if t_ab not in equipos_objetivo:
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
                nombre = ath.get("displayName") or ath.get("shortName") or ""
                st_arr = arow.get("stats") or []
                mins = parse_float(st_arr[min_idx]) if min_idx < len(st_arr) else 0.0
                if aid and nombre and mins >= 12.0:
                    cands.append((mins, aid, nombre, t_ab))
            cands.sort(key=lambda x: x[0], reverse=True)
            if cands:
                encontrados[t_ab] = [
                    {"athlete_id": aid, "nombre": nom, "team": eq}
                    for _, aid, nom, eq in cands[:6]
                ]
    except Exception:
        pass
    return encontrados


def _fetch_roster_fallback(team_id, team_abbr):
    if not team_id:
        return []
    try:
        data = http_get_json(f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/teams/{team_id}/roster", timeout=10)
        salida = []
        for ath in (data.get("athletes") or [])[:6]:
            aid = str(ath.get("id", "")).strip()
            nom = ath.get("displayName") or ath.get("fullName") or ""
            if aid and nom:
                salida.append({"athlete_id": aid, "nombre": nom, "team": team_abbr})
        return salida
    except Exception:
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

    def idx_col(cand_names, cand_labels):
        for cn in cand_names:
            if cn in names:
                return names.index(cn)
        for cl in cand_labels:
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

    vistos = set()
    filas = []

    for st_blk in data.get("seasonTypes") or []:
        st_name = str(st_blk.get("displayName", "")).lower()
        if "preseason" in st_name:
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

                mins = parse_float(st_arr[i_min]) if i_min >= 0 and i_min < len(st_arr) else 25.0
                fgm = parse_made(st_arr[i_fg]) if i_fg >= 0 and i_fg < len(st_arr) else 0.0
                tpm = parse_made(st_arr[i_3p]) if i_3p >= 0 and i_3p < len(st_arr) else 0.0
                reb = parse_float(st_arr[i_reb])
                ast = parse_float(st_arr[i_ast])
                pts = parse_float(st_arr[i_pts])

                opp_ab = norm_nba_team((ev_meta.get("opponent") or {}).get("abbreviation", ""))
                is_home = 0 if str(ev_meta.get("atVs", "")).strip() == "@" else 1

                filas.append({
                    "game_date": gdate,
                    "min": mins, "pts": pts, "fgm": fgm, "tpm": tpm,
                    "reb": reb, "ast": ast,
                    "pra": pts + reb + ast,
                    "ra": reb + ast,
                    "pr": pts + reb,
                    "pa": pts + ast,
                    "opp": opp_ab, "is_home": is_home,
                })

    filas.sort(key=lambda x: x["game_date"])
    return meta, filas


@st.cache_data(ttl=7200, show_spinner="Descargando rotaciones y game logs NBA (ESPN)...")
def cargar_logs_nba_para_equipos(fecha_str, equipos_ids_tuple, max_por_equipo):
    fecha_dt = datetime.strptime(fecha_str, "%Y-%m-%d").date()
    equipos_obj = {eq for eq, _ in equipos_ids_tuple}
    id_por_eq = {eq: tid for eq, tid in equipos_ids_tuple}

    # Buscar el partido terminado más reciente de cada equipo en los últimos 8 días
    fechas_scan = [(fecha_dt - timedelta(days=d)).strftime("%Y-%m-%d") for d in range(1, 9)]
    ultimo_evento_eq = {}

    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(obtener_scoreboard_nba, f): f for f in fechas_scan}
        por_fecha = {}
        for fut in as_completed(futs):
            por_fecha[futs[fut]] = fut.result()

    for f in fechas_scan:
        for j in por_fecha.get(f, []):
            if not j["terminado"] or not j["event_id"]:
                continue
            for eq in (j["home_team"], j["away_team"]):
                if eq in equipos_obj and eq not in ultimo_evento_eq:
                    ultimo_evento_eq[eq] = j["event_id"]

    eventos_unicos = {}
    for eq, ev_id in ultimo_evento_eq.items():
        eventos_unicos.setdefault(ev_id, set()).add(eq)

    rotacion_por_eq = {}
    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(_fetch_boxscore_top_players, ev_id, eqs) for ev_id, eqs in eventos_unicos.items()]
        for fut in as_completed(futs):
            res = fut.result()
            for eq, plist in res.items():
                rotacion_por_eq[eq] = plist[:max_por_equipo]

    # Respaldo con roster para equipos sin partido reciente en 8 días
    faltantes = [eq for eq in equipos_obj if eq not in rotacion_por_eq]
    if faltantes:
        with ThreadPoolExecutor(max_workers=6) as ex:
            futs = {ex.submit(_fetch_roster_fallback, id_por_eq.get(eq, ""), eq): eq for eq in faltantes}
            for fut in as_completed(futs):
                rotacion_por_eq[futs[fut]] = fut.result()[:max_por_equipo]

    jugadores_meta = []
    for eq in sorted(rotacion_por_eq.keys()):
        jugadores_meta.extend(rotacion_por_eq[eq])

    logs_salida = []
    with ThreadPoolExecutor(max_workers=14) as ex:
        futs = [ex.submit(_fetch_nba_player_gamelog, m) for m in jugadores_meta]
        for fut in as_completed(futs):
            meta, gl = fut.result()
            if gl:
                logs_salida.append((meta, gl))
    return logs_salida


# --- 3. THE ODDS API OPCIONAL PARA NBA ---
@st.cache_data(ttl=1800, show_spinner="Consultando líneas y momios reales NBA (FanDuel / DraftKings)...")
def consultar_the_odds_api_nba(api_key, picks_clave, es_normal):
    base = "https://api.the-odds-api.com/v4/sports/basketball_nba"
    try:
        r_ev = requests.get(f"{base}/events", params={"apiKey": api_key}, timeout=15)
        if r_ev.status_code != 200:
            return {}, None, f"Error de The Odds API ({r_ev.status_code}): revisa tu clave."
        eventos = r_ev.json()
    except Exception as e:
        return {}, None, f"Error de conexión con The Odds API: {e}"

    ev_por_equipo = {}
    for ev in eventos:
        ev_por_equipo[ev["home_team"]] = ev["id"]
        ev_por_equipo[ev["away_team"]] = ev["id"]

    mercados_por_ev, mapa_pick = {}, {}
    for jug, eq, merc, linea, dir_tot in picks_clave:
        par_mk = ODDS_API_NBA_MARKETS.get(merc)
        eq_full = NBA_TEAMS_FULL.get(norm_nba_team(eq), "")
        ev_id = ev_por_equipo.get(eq_full)
        if not ev_id and eq == "LAC":
            ev_id = ev_por_equipo.get("LA Clippers")
        if not par_mk or not ev_id:
            continue
        m_key = par_mk[0] if es_normal else par_mk[1]
        mercados_por_ev.setdefault(ev_id, set()).add(m_key)
        mapa_pick[(jug, merc)] = (ev_id, m_key, eq, float(linea), dir_tot)

    resultados, restantes = {}, None
    for ev_id, m_set in mercados_por_ev.items():
        try:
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
        except Exception:
            continue

        for (jug, merc), (p_ev_id, p_mkey, eq, linea_ia, dir_tot) in mapa_pick.items():
            if p_ev_id != ev_id:
                continue
            eq_names = {NBA_TEAMS_FULL.get(norm_nba_team(eq), "")}
            if eq == "LAC":
                eq_names.add("LA Clippers")
            mejor = None

            for bk in data.get("bookmakers", []):
                bk_name = bk.get("title", "Libro")
                for mk in bk.get("markets", []):
                    if mk.get("key") != p_mkey:
                        continue
                    for out in mk.get("outcomes", []):
                        precio = float(out.get("price", 0) or 0)
                        if precio <= 1.01:
                            continue
                        pt = out.get("point")

                        if merc == "Money Line":
                            if out.get("name") in eq_names:
                                if mejor is None or precio > mejor[1]:
                                    mejor = (0.0, precio, None, bk_name)
                        elif merc == "Spread":
                            if out.get("name") in eq_names and pt is not None:
                                diff = abs(float(pt) - linea_ia)
                                if mejor is None or diff < mejor[0]:
                                    mejor = (diff, precio, float(pt), bk_name)
                        elif merc == "Puntos Totales":
                            if out.get("name") == dir_tot and pt is not None:
                                diff = abs(float(pt) - linea_ia)
                                if mejor is None or diff < mejor[0]:
                                    mejor = (diff, precio, float(pt), bk_name)
                        else:
                            if out.get("name") != "Over" or pt is None:
                                continue
                            if not nombres_coinciden(jug, out.get("description", "")):
                                continue
                            diff = abs(float(pt) - linea_ia)
                            if mejor is None or diff < mejor[0]:
                                mejor = (diff, precio, float(pt), bk_name)

            if mejor:
                resultados[(jug, merc)] = {
                    "decimal": round(mejor[1], 2),
                    "linea": mejor[2],
                    "fuente": mejor[3],
                }
    return resultados, restantes, None


# --- 4. MOTOR PRINCIPAL IA NBA (13 MERCADOS + AUDITORÍA SIN FUGA DE DATOS) ---
@st.cache_data(ttl=1800, show_spinner="Entrenando IA NBA (13 mercados + LightGBM)...")
def generar_predicciones_nba(fecha_str, perfil_lineas):
    es_normal = (perfil_lineas == "Normal de Casa (Estándar)")
    fecha_dt = datetime.strptime(fecha_str, "%Y-%m-%d").date()
    ayer_str = (fecha_dt - timedelta(days=1)).strftime("%Y-%m-%d")

    juegos_dia = obtener_scoreboard_nba(fecha_str)
    if not juegos_dia:
        return pd.DataFrame(), [], 0

    juegos_ayer = obtener_scoreboard_nba(ayer_str)
    b2b_set = {g["home_team"] for g in juegos_ayer} | {g["away_team"] for g in juegos_ayer}

    standings = obtener_standings_nba()
    liga_ppg = float(np.mean([v["ppg"] for v in standings.values()])) if standings else 113.5

    resultados_all = []
    info_equipo = {}
    equipos_ids = {}
    espn_odds_cnt = 0

    # ==========================================================
    # BLOQUE A: 4 MERCADOS DE PARTIDO (ML, SPREAD, TOTALES, POR EQUIPO)
    # ==========================================================
    for j in juegos_dia:
        ht, at = j["home_team"], j["away_team"]
        equipos_ids[ht] = j["home_id"]
        equipos_ids[at] = j["away_id"]

        h_b2b, a_b2b = ht in b2b_set, at in b2b_set
        j["home_b2b"], j["away_b2b"] = h_b2b, a_b2b

        st_h = standings.get(ht, {"ppg": liga_ppg, "oppg": liga_ppg, "diff": 0.0, "record": "-"})
        st_a = standings.get(at, {"ppg": liga_ppg, "oppg": liga_ppg, "diff": 0.0, "record": "-"})

        # Proyección base de puntos (ritmo + ventaja de casa ~2.4 pts + fatiga B2B ~2.2 pts)
        proj_h = (st_h["ppg"] + st_a["oppg"]) / 2.0 + 1.2 - (1.8 if h_b2b else 0.0) + (0.8 if a_b2b else 0.0)
        proj_a = (st_a["ppg"] + st_h["oppg"]) / 2.0 - 1.2 - (1.8 if a_b2b else 0.0) + (0.8 if h_b2b else 0.0)

        margen_ia = proj_h - proj_a
        total_ia = proj_h + proj_a

        fuente_part = "Modelo IA NBA"
        vegas_sp = j["spread_home_fav"]
        vegas_tot = j["over_under"]

        if vegas_sp is not None or vegas_tot is not None:
            espn_odds_cnt += 1
            fuente_part = f"En vivo ({j['fuente_odds'] or 'ESPN'})"

        # Mezcla 60% IA + 40% Vegas cuando hay línea en vivo (calibración realista)
        if vegas_sp is not None:
            margen_final = 0.60 * margen_ia + 0.40 * vegas_sp
            spread_ref = float(vegas_sp)
        else:
            margen_final = margen_ia
            spread_ref = round(margen_ia * 2.0) / 2.0

        if vegas_tot is not None:
            total_final = 0.60 * total_ia + 0.40 * vegas_tot
            total_ref = float(vegas_tot)
        else:
            total_final = total_ia
            total_ref = round(total_ia * 2.0) / 2.0

        exp_h = (total_final + margen_final) / 2.0
        exp_a = (total_final - margen_final) / 2.0
        abs_spread = abs(spread_ref)
        fatiga_txt = f"{at}: {'B2B' if a_b2b else 'OK'} / {ht}: {'B2B' if h_b2b else 'OK'}"

        info_equipo[ht] = {
            "opp": at, "is_home": 1, "b2b": int(h_b2b),
            "b2b_txt": "B2B (Cansado)" if h_b2b else "Descansado",
            "opp_pa": st_a["oppg"], "abs_spread": abs_spread, "tot_esp": total_final,
            "partido": f"{at} @ {ht}", "partido_filtro": j["partido_filtro"],
            "game_key": j["game_key"], "terminado": j["terminado"],
        }
        info_equipo[at] = {
            "opp": ht, "is_home": 0, "b2b": int(a_b2b),
            "b2b_txt": "B2B (Cansado)" if a_b2b else "Descansado",
            "opp_pa": st_h["oppg"], "abs_spread": abs_spread, "tot_esp": total_final,
            "partido": f"{at} @ {ht}", "partido_filtro": j["partido_filtro"],
            "game_key": j["game_key"], "terminado": j["terminado"],
        }

        sigma_margin = 11.8
        sigma_total = 15.5
        sigma_team = 10.6

        # A1. MONEY LINE
        p_h_ml = float(1.0 - norm.cdf(0.0, loc=margen_final, scale=sigma_margin))
        if p_h_ml >= 0.5:
            gan, p_ml, ml_us, rec_g = ht, p_h_ml, j["home_ml"], st_h["record"]
        else:
            gan, p_ml, ml_us, rec_g = at, 1.0 - p_h_ml, j["away_ml"], st_a["record"]
        p_ml_pct = round(float(np.clip(p_ml * 100.0, 5.0, 93.0)), 1)
        if p_ml_pct >= (56.0 if es_normal else 63.0):
            ml_dec = americano_a_dec(ml_us) or estimar_momio_casa(p_ml_pct)
            resultados_all.append({
                "Tipo": "PARTIDO", "Mercado": "Money Line",
                "Jugador": f"{gan} (Ganador)", "athlete_id": "", "Equipo": gan,
                "Partido": f"{at} @ {ht}", "Partido_Filtro": j["partido_filtro"],
                "Terminado": j["terminado"], "Linea_Txt": f"{gan} ML",
                "Mediana_IA": round(abs(margen_final), 1), "Prob_IA_%": p_ml_pct,
                "Hit_Reciente": f"Rec {gan}: {rec_g} · Proy: {at} {exp_a:.0f}-{exp_h:.0f} {ht}",
                "Fatiga": fatiga_txt, "Momio_Ref_Dec": round(ml_dec, 2),
                "Fuente_Ref": fuente_part, "Score_Base": round(p_ml_pct + 3.0, 1),
                "Alerta_Base": "OK", "_dist": "ml", "_mu": abs(margen_final),
                "_sigma": sigma_margin, "_dir": "", "_step_edit": 0.5,
                "_umbral_hit": 0.0, "_stat_col": "", "_es_home": (gan == ht),
                "_game_key": j["game_key"], "_home": ht, "_away": at,
                "_hs": j["home_score"], "_as": j["away_score"],
            })

        # A2. SPREAD (Normal: línea Vegas | Ratonero: +4.5 pts alternativos)
        colchon = 0.0 if es_normal else 4.5
        p_hc = float(1.0 - norm.cdf(spread_ref - colchon, loc=margen_final, scale=sigma_margin))
        p_ac = float(norm.cdf(spread_ref + colchon, loc=margen_final, scale=sigma_margin))
        if p_hc >= p_ac:
            eq_sp, ln_sp, p_sp, mu_eq = ht, round((-spread_ref + colchon) * 2.0) / 2.0, p_hc, margen_final
        else:
            eq_sp, ln_sp, p_sp, mu_eq = at, round((spread_ref + colchon) * 2.0) / 2.0, p_ac, -margen_final
        p_sp_pct = round(float(np.clip(p_sp * 100.0, 5.0, 92.0)), 1)
        if p_sp_pct >= (53.5 if es_normal else 64.0):
            m_sp = 1.91 if es_normal else estimar_momio_casa(p_sp_pct, 1.06)
            resultados_all.append({
                "Tipo": "PARTIDO", "Mercado": "Spread",
                "Jugador": f"{eq_sp} (Hándicap)", "athlete_id": "", "Equipo": eq_sp,
                "Partido": f"{at} @ {ht}", "Partido_Filtro": j["partido_filtro"],
                "Terminado": j["terminado"],
                "Linea_Txt": f"{eq_sp} {fmt_signed(ln_sp)}" + ("" if es_normal else " (Alt)"),
                "Mediana_IA": round(mu_eq, 1), "Prob_IA_%": p_sp_pct,
                "Hit_Reciente": f"Proy margen {eq_sp}: {mu_eq:+.1f} pts",
                "Fatiga": fatiga_txt, "Momio_Ref_Dec": round(m_sp, 2),
                "Fuente_Ref": fuente_part if es_normal else "Estimado (Alt)",
                "Score_Base": round(p_sp_pct + 2.0, 1), "Alerta_Base": "OK",
                "_dist": "spread", "_mu": mu_eq, "_sigma": sigma_margin, "_dir": "",
                "_step_edit": 0.5, "_umbral_hit": float(ln_sp), "_stat_col": "",
                "_es_home": (eq_sp == ht), "_game_key": j["game_key"],
                "_home": ht, "_away": at, "_hs": j["home_score"], "_as": j["away_score"],
            })

        # A3. PUNTOS TOTALES
        if es_normal:
            ln_tot = round(total_ref * 2.0) / 2.0
            p_ov = float(1.0 - norm.cdf(ln_tot, loc=total_final, scale=sigma_total))
            p_un = 1.0 - p_ov
            dir_t, p_tot = ("Over", p_ov) if p_ov >= p_un else ("Under", p_un)
        else:
            ln_ov = round((total_ref - 6.0) * 2.0) / 2.0
            ln_un = round((total_ref + 6.0) * 2.0) / 2.0
            p_ov = float(1.0 - norm.cdf(ln_ov, loc=total_final, scale=sigma_total))
            p_un = float(norm.cdf(ln_un, loc=total_final, scale=sigma_total))
            dir_t, ln_tot, p_tot = ("Over", ln_ov, p_ov) if p_ov >= p_un else ("Under", ln_un, p_un)
        p_tot_pct = round(float(np.clip(p_tot * 100.0, 5.0, 92.0)), 1)
        if p_tot_pct >= (53.5 if es_normal else 64.0):
            fl = "↑" if dir_t == "Over" else "↓"
            resultados_all.append({
                "Tipo": "PARTIDO", "Mercado": "Puntos Totales",
                "Jugador": f"Total ({at} @ {ht})", "athlete_id": "", "Equipo": ht,
                "Partido": f"{at} @ {ht}", "Partido_Filtro": j["partido_filtro"],
                "Terminado": j["terminado"], "Linea_Txt": f"{fl} {ln_tot:.1f} pts ({dir_t})",
                "Mediana_IA": round(total_final, 1), "Prob_IA_%": p_tot_pct,
                "Hit_Reciente": f"Proy total IA: {total_final:.1f} pts (Ref: {total_ref:.1f})",
                "Fatiga": fatiga_txt,
                "Momio_Ref_Dec": 1.91 if es_normal else estimar_momio_casa(p_tot_pct, 1.06),
                "Fuente_Ref": fuente_part if es_normal else "Estimado (Alt)",
                "Score_Base": round(p_tot_pct + 1.5, 1), "Alerta_Base": "OK",
                "_dist": "total", "_mu": total_final, "_sigma": sigma_total, "_dir": dir_t,
                "_step_edit": 1.0, "_umbral_hit": float(ln_tot), "_stat_col": "",
                "_es_home": True, "_game_key": j["game_key"],
                "_home": ht, "_away": at, "_hs": j["home_score"], "_as": j["away_score"],
            })

        # A4. PUNTOS TOTALES POR EQUIPO (Local y Visita)
        for eq_t, es_h_t, exp_t in [(ht, True, exp_h), (at, False, exp_a)]:
            ref_eq = (total_ref + (spread_ref if es_h_t else -spread_ref)) / 2.0
            if es_normal:
                ln_eq = np.floor(ref_eq) + 0.5
                p_oe = float(1.0 - norm.cdf(ln_eq, loc=exp_t, scale=sigma_team))
                p_ue = 1.0 - p_oe
                dir_e, p_eq = ("Over", p_oe) if p_oe >= p_ue else ("Under", p_ue)
            else:
                ln_oe = np.floor(ref_eq - 4.5) + 0.5
                ln_ue = np.floor(ref_eq + 4.5) + 0.5
                p_oe = float(1.0 - norm.cdf(ln_oe, loc=exp_t, scale=sigma_team))
                p_ue = float(norm.cdf(ln_ue, loc=exp_t, scale=sigma_team))
                dir_e, ln_eq, p_eq = ("Over", ln_oe, p_oe) if p_oe >= p_ue else ("Under", ln_ue, p_ue)

            p_eq_pct = round(float(np.clip(p_eq * 100.0, 5.0, 91.0)), 1)
            if p_eq_pct >= (54.0 if es_normal else 64.0):
                fl = "↑" if dir_e == "Over" else "↓"
                resultados_all.append({
                    "Tipo": "PARTIDO", "Mercado": "Puntos por Equipo",
                    "Jugador": f"{eq_t} (Puntos equipo)", "athlete_id": "", "Equipo": eq_t,
                    "Partido": f"{at} @ {ht}", "Partido_Filtro": j["partido_filtro"],
                    "Terminado": j["terminado"], "Linea_Txt": f"{eq_t} {fl} {ln_eq:.1f} pts ({dir_e})",
                    "Mediana_IA": round(exp_t, 1), "Prob_IA_%": p_eq_pct,
                    "Hit_Reciente": f"{eq_t} proy: {exp_t:.1f} pts",
                    "Fatiga": fatiga_txt, "Momio_Ref_Dec": estimar_momio_casa(p_eq_pct),
                    "Fuente_Ref": "Modelo IA NBA", "Score_Base": round(p_eq_pct + 1.5, 1),
                    "Alerta_Base": "OK", "_dist": "total", "_mu": exp_t,
                    "_sigma": sigma_team, "_dir": dir_e, "_step_edit": 1.0,
                    "_umbral_hit": float(ln_eq), "_stat_col": "", "_es_home": es_h_t,
                    "_game_key": j["game_key"], "_home": ht, "_away": at,
                    "_hs": j["home_score"], "_as": j["away_score"],
                })

    # ==========================================================
    # BLOQUE B: 9 MERCADOS DE JUGADORES (ENTRENADOS SIN FUGA DE DATOS)
    # ==========================================================
    max_jug_eq = 5 if len(juegos_dia) >= 8 else 6
    logs_jug = cargar_logs_nba_para_equipos(
        fecha_str, tuple(sorted(equipos_ids.items())), max_por_equipo=max_jug_eq
    )

    reales_jug = {}
    filas_train = []
    filas_pred = []

    stat_cols = ["pts", "fgm", "reb", "ast", "tpm", "pra", "ra", "pr", "pa"]

    for meta, gl in logs_jug:
        aid = meta["athlete_id"]
        eq = meta["team"]
        if eq not in info_equipo:
            continue

        # Guardar resultado real si jugó en fecha_str (para auditoría)
        for gi in gl:
            if gi["game_date"] == fecha_str:
                reales_jug[aid] = gi
                break

        # Estrictamente juegos ANTERIORES a fecha_str
        prev = [gi for gi in gl if gi["game_date"] < fecha_str and gi["min"] >= 8.0]
        if len(prev) < 5:
            continue

        hdf = pd.DataFrame(prev)
        hdf["opp_pa"] = hdf["opp"].map(lambda x: standings.get(x, {}).get("oppg", liga_ppg))

        for k in range(5, len(hdf)):
            w5 = hdf.iloc[k - 5:k]
            w10 = hdf.iloc[max(0, k - 10):k]
            cur = hdf.iloc[k]
            row_t = {
                "min_L5": w5["min"].mean(), "min_L10": w10["min"].mean(),
                "is_home": cur["is_home"], "opp_pa": cur["opp_pa"],
            }
            for sc in stat_cols:
                row_t[f"{sc}_L5"] = w5[sc].mean()
                row_t[f"{sc}_L10"] = w10[sc].mean()
                row_t[f"{sc}_std"] = float(w10[sc].std() or 1.0)
                row_t[f"y_{sc}"] = cur[sc]
            filas_train.append(row_t)

        w5 = hdf.tail(5)
        w10 = hdf.tail(10)
        if w5["min"].mean() < 20.0:
            continue

        ctx = info_equipo[eq]
        row_p = {
            "athlete_id": aid, "Jugador": meta["nombre"], "Equipo": eq,
            "min_L5": w5["min"].mean(), "min_L10": w10["min"].mean(),
            "min_floor": float(w10["min"].quantile(0.20)),
            "is_home": ctx["is_home"], "opp_pa": ctx["opp_pa"],
            "ctx": ctx,
        }
        for sc in stat_cols:
            row_p[f"{sc}_L5"] = w5[sc].mean()
            row_p[f"{sc}_L10"] = w10[sc].mean()
            row_p[f"{sc}_p30"] = float(w10[sc].quantile(0.30))
            row_p[f"{sc}_std"] = float(w10[sc].std() or 1.0)
            row_p[f"{sc}_vals"] = w10[sc].tolist()
        filas_pred.append(row_p)

    configs_nba_props = [
        dict(nombre="Puntos (Jugador)", col="pts", min_norm=11.5, min_rat=9.5, paso_norm=1, paso_rat=2,
             min_sigma=4.2, min_avg=10.5, dist="normal", step_ed=1.0),
        dict(nombre="Tiros de Campo (FGM)", col="fgm", min_norm=4.5, min_rat=3.5, paso_norm=1, paso_rat=1,
             min_sigma=1.9, min_avg=4.5, dist="mix_count", step_ed=1.0),
        dict(nombre="Rebotes (Jugador)", col="reb", min_norm=4.5, min_rat=3.5, paso_norm=1, paso_rat=1,
             min_sigma=1.8, min_avg=4.2, dist="mix_count", step_ed=1.0),
        dict(nombre="Asistencias (Jugador)", col="ast", min_norm=3.5, min_rat=2.5, paso_norm=1, paso_rat=1,
             min_sigma=1.6, min_avg=3.5, dist="mix_count", step_ed=1.0),
        dict(nombre="Triples (3PM)", col="tpm", min_norm=1.5, min_rat=0.5, paso_norm=1, paso_rat=1,
             min_sigma=1.0, min_avg=1.6, dist="poisson", step_ed=1.0),
        dict(nombre="PRA (Pts+Reb+Ast)", col="pra", min_norm=18.5, min_rat=15.5, paso_norm=1, paso_rat=2,
             min_sigma=5.5, min_avg=18.0, dist="normal", step_ed=1.0),
        dict(nombre="Reb + Ast (RA)", col="ra", min_norm=7.5, min_rat=5.5, paso_norm=1, paso_rat=1,
             min_sigma=2.5, min_avg=7.5, dist="normal", step_ed=1.0),
        dict(nombre="Pts + Reb (PR)", col="pr", min_norm=15.5, min_rat=12.5, paso_norm=1, paso_rat=2,
             min_sigma=4.9, min_avg=15.0, dist="normal", step_ed=1.0),
        dict(nombre="Pts + Ast (PA)", col="pa", min_norm=15.5, min_rat=12.5, paso_norm=1, paso_rat=2,
             min_sigma=4.9, min_avg=15.0, dist="normal", step_ed=1.0),
    ]

    if filas_pred:
        pred_df = pd.DataFrame(filas_pred)
        train_df = pd.DataFrame(filas_train)
        usa_lgbm = len(train_df) >= 80
        alpha_obj = 0.40 if es_normal else 0.28
        z_alpha = abs(norm.ppf(alpha_obj))
        params_lgb = dict(n_estimators=120, learning_rate=0.04, max_depth=3, min_child_samples=18, random_state=42, verbose=-1)

        for cfg in configs_nba_props:
            sc = cfg["col"]
            feats = ["min_L5", "min_L10", "is_home", "opp_pa", f"{sc}_L5", f"{sc}_L10", f"{sc}_std"]

            m_low, m_med = None, None
            if usa_lgbm:
                if cfg["dist"] == "poisson":
                    m_med = lgb.LGBMRegressor(objective="poisson", **params_lgb).fit(
                        train_df[feats], np.maximum(train_df[f"y_{sc}"], 0)
                    )
                    m_low = m_med
                else:
                    m_low = lgb.LGBMRegressor(objective="quantile", alpha=alpha_obj, **params_lgb).fit(
                        train_df[feats], train_df[f"y_{sc}"]
                    )
                    m_med = lgb.LGBMRegressor(objective="quantile", alpha=0.50, **params_lgb).fit(
                        train_df[feats], train_df[f"y_{sc}"]
                    )

            for idx_p, r in pred_df.iterrows():
                if r[f"{sc}_L10"] < cfg["min_avg"]:
                    continue
                ctx = r["ctx"]
                adj_b2b = 0.96 if ctx["b2b"] == 1 else 1.0
                adj_pace = float(np.clip(ctx["opp_pa"] / max(100.0, liga_ppg), 0.93, 1.07))

                if usa_lgbm:
                    X_r = pred_df.loc[[idx_p], feats]
                    pred_med = float(0.60 * m_med.predict(X_r)[0] + 0.40 * r[f"{sc}_L10"]) * adj_b2b
                    pred_low = float(0.60 * m_low.predict(X_r)[0] + 0.40 * r[f"{sc}_p30"]) * adj_b2b
                else:
                    pred_med = (0.55 * r[f"{sc}_L5"] + 0.45 * r[f"{sc}_L10"]) * adj_pace * adj_b2b
                    pred_low = min(pred_med - 0.5, r[f"{sc}_p30"] * adj_b2b)

                pred_med = max(0.3, pred_med)
                pred_low = max(0.2, min(pred_low, pred_med))

                min_casa = cfg["min_norm"] if es_normal else cfg["min_rat"]
                paso = cfg["paso_norm"] if es_normal else cfg["paso_rat"]

                if cfg["dist"] == "poisson":
                    if es_normal:
                        linea_casa = 2.5 if pred_med >= 2.8 else (1.5 if pred_med >= 1.75 else 0.5)
                    else:
                        linea_casa = 2.5 if pred_med >= 3.4 else (1.5 if pred_med >= 2.25 else 0.5)
                    linea_casa = max(min_casa, linea_casa)
                    prob = float(1.0 - poisson.cdf(int(np.floor(linea_casa)), mu=pred_med))
                    sigma_use = cfg["min_sigma"]
                else:
                    base = np.floor(pred_low / paso) * paso + 0.5
                    linea_casa = round(max(min_casa, base), 1)
                    sigma_q = (pred_med - pred_low) / max(z_alpha, 0.25)
                    sigma_use = max(sigma_q, float(r[f"{sc}_std"]) * 0.78, cfg["min_sigma"])
                    if cfg["dist"] == "mix_count":
                        p_n = float(1.0 - norm.cdf(linea_casa, loc=pred_med, scale=sigma_use))
                        p_p = float(1.0 - poisson.cdf(int(np.floor(linea_casa)), mu=max(0.5, pred_med)))
                        prob = 0.65 * p_n + 0.35 * p_p
                    else:
                        prob = float(1.0 - norm.cdf(linea_casa, loc=pred_med, scale=sigma_use))

                prob_pct = round(float(np.clip(prob * 100.0, 5.0, 91.0)), 1)
                vals_h = r[f"{sc}_vals"]
                hits = sum(v > linea_casa for v in vals_h)
                tot_g = len(vals_h)
                hr = hits / max(1, tot_g)

                min_prob_ok = 58.0 if es_normal else 67.0
                min_hit_ok = 0.50 if es_normal else 0.65
                if prob_pct < min_prob_ok or hr < min_hit_ok:
                    continue

                alerta = "OK"
                pen_alerta = 0.0
                if ctx["abs_spread"] >= 12.5:
                    alerta = "Riesgo paliza (4Q)"
                    pen_alerta = 5.0
                elif ctx["b2b"] == 1:
                    alerta = "Fatiga B2B"
                    pen_alerta = 2.5

                cv = float(r[f"{sc}_std"]) / max(1.0, float(r[f"{sc}_L10"]))
                bono_min = 2.0 if r["min_floor"] >= 28.0 else 0.0
                score = prob_pct - (min(cv, 0.6) * 14.0) + (hr * 12.0) + bono_min - pen_alerta

                resultados_all.append({
                    "Tipo": "JUGADOR", "Mercado": cfg["nombre"],
                    "Jugador": r["Jugador"], "athlete_id": r["athlete_id"], "Equipo": r["Equipo"],
                    "Partido": ctx["partido"], "Partido_Filtro": ctx["partido_filtro"],
                    "Terminado": ctx["terminado"], "Linea_Txt": f"Over {linea_casa:.1f}",
                    "Mediana_IA": round(pred_med, 1), "Prob_IA_%": prob_pct,
                    "Hit_Reciente": f"Hit L{tot_g}: {hits}/{tot_g} · Min: {r['min_L5']:.0f}m",
                    "Fatiga": ctx["b2b_txt"], "Momio_Ref_Dec": estimar_momio_casa(prob_pct),
                    "Fuente_Ref": "Modelo IA NBA", "Score_Base": round(score, 1),
                    "Alerta_Base": alerta, "_dist": cfg["dist"], "_mu": pred_med,
                    "_sigma": sigma_use, "_dir": "Over", "_step_edit": cfg["step_ed"],
                    "_umbral_hit": float(linea_casa), "_stat_col": sc, "_es_home": bool(ctx["is_home"]),
                    "_game_key": ctx["game_key"], "_home": "", "_away": "",
                    "_hs": None, "_as": None,
                })

    df_out = pd.DataFrame(resultados_all)
    if not df_out.empty:
        reales, estados = [], []
        for _, r in df_out.iterrows():
            if not r["Terminado"]:
                reales.append("-")
                estados.append("⏳ Pendiente")
                continue

            if r["Tipo"] == "PARTIDO":
                hs, as_ = r["_hs"], r["_as"]
                if hs is None or as_ is None:
                    reales.append("-")
                    estados.append("⏳ Pendiente")
                    continue
                hs_i, as_i = int(hs), int(as_)
                ht, at = r["_home"], r["_away"]
                marc = f"{at} {as_i} - {hs_i} {ht}"
                if r["Mercado"] == "Money Line":
                    reales.append(marc)
                    gan_r = ht if hs_i > as_i else at
                    estados.append("✅ GANADA" if gan_r == r["Equipo"] else "❌ PERDIDA")
                elif r["Mercado"] == "Spread":
                    diff_eq = (hs_i - as_i) if r["_es_home"] else (as_i - hs_i)
                    reales.append(f"{marc} ({r['Equipo']} {diff_eq:+d})")
                    mcov = diff_eq + float(r["_umbral_hit"])
                    estados.append("✅ GANADA" if mcov > 0 else ("⚪ PUSH" if mcov == 0 else "❌ PERDIDA"))
                elif r["Mercado"] == "Puntos Totales":
                    tot_r = hs_i + as_i
                    reales.append(f"{tot_r} pts ({marc})")
                    ok = (tot_r > r["_umbral_hit"]) if r["_dir"] == "Over" else (tot_r < r["_umbral_hit"])
                    estados.append("⚪ PUSH" if tot_r == r["_umbral_hit"] else ("✅ GANADA" if ok else "❌ PERDIDA"))
                elif r["Mercado"] == "Puntos por Equipo":
                    p_eq_r = hs_i if r["_es_home"] else as_i
                    reales.append(f"{r['Equipo']} anotó {p_eq_r} ({marc})")
                    ok = (p_eq_r > r["_umbral_hit"]) if r["_dir"] == "Over" else (p_eq_r < r["_umbral_hit"])
                    estados.append("⚪ PUSH" if p_eq_r == r["_umbral_hit"] else ("✅ GANADA" if ok else "❌ PERDIDA"))
                else:
                    reales.append(marc)
                    estados.append("⏳ Pendiente")
            else:
                st_r = reales_jug.get(str(r["athlete_id"]))
                if st_r is None:
                    reales.append("No jugó (DNP)")
                    estados.append("⚪ DNP (Anulada)")
                else:
                    val = float(st_r.get(r["_stat_col"], 0.0))
                    reales.append(f"{val:.0f}")
                    estados.append("✅ GANADA" if val > float(r["_umbral_hit"]) else "❌ PERDIDA")

        df_out["Dato_Real"] = reales
        df_out["Resultado"] = estados

    return df_out, juegos_dia, espn_odds_cnt


def aplicar_lesionados_nba(df, por_nombre, por_equipo_corta, vetar_q, aplicar_vivo):
    if df.empty:
        return df, pd.DataFrame()
    df = df.copy()
    saluds, alertas, scores, vetados, motivos = [], [], [], [], []

    for _, r in df.iterrows():
        score = float(r["Score_Base"])
        alerta = r["Alerta_Base"]
        es_vetado, motivo = False, ""

        if not aplicar_vivo or r["Terminado"]:
            saluds.append("Histórico" if r["Terminado"] else "Sin verificar")
            alertas.append(alerta)
            scores.append(round(score, 1))
            vetados.append(False)
            motivos.append("")
            continue

        if r["Tipo"] == "JUGADOR":
            les = buscar_lesion_nba(r["Jugador"], r["Equipo"], por_nombre, por_equipo_corta)
            if les:
                det = f" ({les['lesion']})" if les["lesion"] else ""
                if les["categoria"] == "OUT":
                    saluds.append(f"FUERA: {les['status']}{det}")
                    es_vetado = True
                    motivo = f"Lesión ({les['status']}{det})"
                else:
                    saluds.append(f"Duda: {les['status']}{det}")
                    score -= 6.0
                    if vetar_q:
                        es_vetado = True
                        motivo = f"Cuestionable ({les['status']}{det})"
                    elif alerta == "OK":
                        alerta = f"Duda: {les['status']}"
            else:
                saluds.append("Sano")
        else:
            saluds.append("Mercado equipo")

        alertas.append(alerta)
        scores.append(round(score, 1))
        vetados.append(es_vetado)
        motivos.append(motivo)

    df["Salud"] = saluds
    df["Alerta"] = alertas
    df["Score_IA"] = scores
    df["Motivo_Veto"] = motivos

    df_vet = df[vetados].sort_values("Prob_IA_%", ascending=False).copy()
    df_act = df[[not v for v in vetados]].sort_values(["Score_IA", "Prob_IA_%"], ascending=[False, False]).copy()
    return df_act, df_vet


def armar_parlay_nba(df, num_patas, evitar_mismo_partido, diversificar):
    if df.empty:
        return pd.DataFrame()
    pool = df[df["Alerta"] == "OK"].copy()
    if len(pool) < num_patas:
        pool = df.copy()
    pool = pool.sort_values(["Score_IA", "Prob_IA_%"], ascending=[False, False])

    elegidas = []
    usados, juegos_usados, ml_sp_juego = set(), set(), set()
    mercados_cnt = {}

    for pasadas in (1, 2):
        for _, row in pool.iterrows():
            if len(elegidas) == num_patas:
                break
            id_u = (row["Jugador"], row["Mercado"])
            if id_u in usados:
                continue
            if row["Tipo"] == "JUGADOR" and any(j == row["Jugador"] for j, _ in usados):
                continue
            if evitar_mismo_partido and row["_game_key"] in juegos_usados:
                continue
            if row["Mercado"] in ("Money Line", "Spread") and row["_game_key"] in ml_sp_juego:
                continue
            if pasadas == 1 and diversificar and mercados_cnt.get(row["Mercado"], 0) >= 1:
                continue

            elegidas.append(row)
            usados.add(id_u)
            juegos_usados.add(row["_game_key"])
            if row["Mercado"] in ("Money Line", "Spread"):
                ml_sp_juego.add(row["_game_key"])
            mercados_cnt[row["Mercado"]] = mercados_cnt.get(row["Mercado"], 0) + 1

    return pd.DataFrame(elegidas)


# --- INTERFAZ WEB NBA ---
st.title("IA NBA · 13 Mercados, Líneas en Vivo y Auditoría")

hoy_mx = (datetime.utcnow() - timedelta(hours=6)).date()

# Si hoy no hay juegos de NBA, preseleccionar automáticamente el siguiente día con cartelera
fecha_default = hoy_mx
aviso_salto = None
if not obtener_scoreboard_nba(hoy_mx.strftime("%Y-%m-%d")):
    for d_off in (1, 2, 3):
        cand = hoy_mx + timedelta(days=d_off)
        if obtener_scoreboard_nba(cand.strftime("%Y-%m-%d")):
            fecha_default = cand
            aviso_salto = f"Hoy ({hoy_mx.strftime('%Y-%m-%d')}) no hay juegos de NBA; se cargó automáticamente la próxima cartelera ({cand.strftime('%Y-%m-%d')}). Puedes elegir ayer para auditar."
            break

try:
    api_key_secret = st.secrets.get("ODDS_API_KEY", "")
except Exception:
    api_key_secret = ""

if "nba_odds_cache" not in st.session_state:
    st.session_state["nba_odds_cache"] = {}
if "nba_odds_ver" not in st.session_state:
    st.session_state["nba_odds_ver"] = 0

with st.sidebar:
    st.header("Fecha y Estilo NBA")
    fecha_sel = st.date_input(
        "Jornada (Próxima o Pasada para auditar)",
        value=fecha_default,
        min_value=hoy_mx - timedelta(days=30),
        max_value=hoy_mx + timedelta(days=5),
    )
    fecha_str = fecha_sel.strftime("%Y-%m-%d")
    es_fecha_pasada = (fecha_sel < hoy_mx)

    perfil_lineas = st.radio(
        "Rango de líneas",
        ["Normal de Casa (Estándar)", "Ratonero Realista (Altas alcanzables)"],
        index=0,
    )

if aviso_salto and fecha_sel == fecha_default:
    st.info(aviso_salto)

df_raw, juegos_dia, espn_cnt = generar_predicciones_nba(fecha_str, perfil_lineas)

if not juegos_dia:
    st.warning(f"No hay partidos de NBA programados para el **{fecha_str}**. Cambia la fecha en la barra lateral.")
    st.stop()

hay_pendientes = (not df_raw.empty) and bool((~df_raw["Terminado"]).any())
if hay_pendientes and not es_fecha_pasada:
    por_nombre, por_equipo_corta, total_les, err_les = obtener_lesionados_nba()
else:
    por_nombre, por_equipo_corta, total_les, err_les = {}, {}, 0, None

with st.sidebar:
    st.divider()
    st.header("Seleccionar Partido")
    ocultar_fin = st.checkbox(
        "Ocultar juegos ya finalizados",
        value=(not es_fecha_pasada) and hay_pendientes,
    )
    df_menu = df_raw[~df_raw["Terminado"]] if (not df_raw.empty and ocultar_fin) else df_raw
    if df_menu.empty:
        df_menu = df_raw

    lista_p = sorted(df_menu["Partido_Filtro"].unique().tolist()) if not df_menu.empty else []
    opciones_p = ["Todos los partidos del día"] + lista_p
    idx_p = 1 if len(lista_p) == 1 else 0
    partido_sel = st.selectbox("Enfoque de análisis", opciones_p, index=idx_p)
    es_un_partido = (partido_sel != "Todos los partidos del día")

    st.divider()
    st.header("Mercados NBA (13)")
    mercados_sel = st.multiselect("Incluir en la IA:", TODOS_MERCADOS_NBA, default=TODOS_MERCADOS_NBA)

    st.divider()
    st.header("Configurar Parlay IA")
    num_patas = st.slider("Número de patas", 2, 6, 3)
    diversificar = st.checkbox("Variar mercados en el parlay", value=True)
    evitar_mismo_juego = False if es_un_partido else st.checkbox("Evitar repetir partido (ideal Draftea)", value=True)

    st.divider()
    st.header("Blindaje en Vivo")
    vetar_q = st.checkbox("Excluir jugadores Questionable / GTD", value=True)

    st.divider()
    st.header("Calculadora y Momios")
    formato_momio = st.radio("Formato de momios", ["Decimal (x)", "Americano (+/-)"], index=0)
    monto_apuesta = st.number_input("Monto a jugar ($ MXN)", min_value=10, value=100, step=50)
    odds_api_key = st.text_input(
        "The Odds API Key (Opcional)",
        value=api_key_secret,
        type="password",
        help="Sin clave ya tienes ESPN en vivo + editor manual. Con clave gratis jala props reales de FanDuel/DraftKings."
    )

    st.divider()
    if st.button("Refrescar Datos NBA"):
        st.cache_data.clear()
        st.rerun()

if df_raw.empty:
    st.warning("No se generaron proyecciones para esta fecha.")
    st.stop()

df_trabajo = df_raw[~df_raw["Terminado"]].copy() if ocultar_fin else df_raw.copy()
if df_trabajo.empty:
    df_trabajo = df_raw.copy()
if es_un_partido:
    df_trabajo = df_trabajo[df_trabajo["Partido_Filtro"] == partido_sel].copy()
df_trabajo = df_trabajo[df_trabajo["Mercado"].isin(mercados_sel)].copy()

df_picks, df_vetados = aplicar_lesionados_nba(
    df_trabajo, por_nombre, por_equipo_corta, vetar_q, aplicar_vivo=(not es_fecha_pasada)
)

badge_espn = f" · Momios ESPN en vivo: {espn_cnt} juego(s)" if espn_cnt > 0 else ""
st.caption(
    f"Fecha: **{fecha_str}** · Partidos NBA: **{len(juegos_dia)}** · "
    f"Estilo: **{perfil_lineas}** · Lesionados monitoreados: {total_les}{badge_espn}"
)
if err_les:
    st.warning(err_les)

if df_picks.empty:
    st.warning("No quedaron picks con los filtros actuales. Prueba activar más mercados o desmarcar Questionable.")
    st.stop()

# --- SECCIÓN 1: PARLAY AUTOMÁTICO NBA ---
hay_pend_p = bool((df_picks["Resultado"] == "⏳ Pendiente").any())
st.subheader(
    f"Parlay Recomendado por la IA · NBA ({fecha_str})"
    if hay_pend_p else f"Auditoría del Parlay IA · NBA ({fecha_str})"
)

parlay_ia = armar_parlay_nba(df_picks, num_patas, evitar_mismo_juego, diversificar)

if hay_pend_p:
    if odds_api_key:
        if st.button("Jalar líneas y momios reales NBA (FanDuel / DraftKings)"):
            picks_clv = tuple(
                (r["Jugador"], r["Equipo"], r["Mercado"], float(r["_umbral_hit"]), r["_dir"])
                for _, r in parlay_ia.iterrows()
                if r["Resultado"] == "⏳ Pendiente"
            )
            res_v, rest, err_a = consultar_the_odds_api_nba(
                odds_api_key, picks_clv, es_normal=perfil_lineas.startswith("Normal")
            )
            if err_a:
                st.error(err_a)
            else:
                st.session_state["nba_odds_cache"] = res_v
                st.session_state["nba_odds_ver"] += 1
                msg_r = f" (Créditos restantes: {rest})" if rest is not None else ""
                st.success(f"Se cargaron {len(res_v)} línea(s) reales{msg_r}.")
    else:
        st.caption(
            "Modo sin llave activo: Money Line, Spread y Totales se sincronizan con **ESPN en vivo**. "
            "Ajusta cualquier línea o momio (`x`) de **Draftea/Caliente** en las cajitas y la IA recalcula la probabilidad exacta."
        )

odds_cache = st.session_state.get("nba_odds_cache", {})
ver = st.session_state.get("nba_odds_ver", 0)

prob_conjunta = 1.0
cuota_parlay = 1.0
cuota_efectiva = 1.0
ganadas_p, perdidas_p, anuladas_p, pendientes_p = 0, 0, 0, 0

for idx, (_, r) in enumerate(parlay_ia.iterrows()):
    res_pata = r["Resultado"]
    dato_real = r["Dato_Real"]
    es_pend = res_pata.startswith("⏳")

    info_api = odds_cache.get((r["Jugador"], r["Mercado"])) if es_pend else None
    dec_default = float(info_api["decimal"]) if info_api else float(r["Momio_Ref_Dec"])
    fuente_lbl = f"En vivo ({info_api['fuente']})" if info_api else r["Fuente_Ref"]
    ln_default = float(info_api["linea"]) if (info_api and info_api["linea"] is not None) else float(r["_umbral_hit"])

    c1, c2, c3, c4 = st.columns([3.0, 1.5, 1.5, 1.8])

    with c2:
        if es_pend and r["_dist"] != "ml":
            lbl_ln = (
                f"Spread ({r['Equipo']})" if r["_dist"] == "spread"
                else (f"{r['_dir']} Pts" if r["_dist"] == "total" else "Línea casa")
            )
            ln_edit = st.number_input(
                lbl_ln, value=float(ln_default), step=float(r["_step_edit"]),
                format="%.1f", key=f"nba_ln_v{ver}_{fecha_str}_{perfil_lineas}_{idx}_{r['Jugador']}_{r['Mercado']}"
            )
            prob_actual = recalcular_prob_nba(r, ln_edit)
            if r["_dist"] == "spread":
                ln_mostrar = f"{r['Equipo']} {fmt_signed(ln_edit)}"
            elif r["_dist"] == "total":
                fl = "↑" if r["_dir"] == "Over" else "↓"
                pref_eq = f"{r['Equipo']} " if r["Mercado"] == "Puntos por Equipo" else ""
                ln_mostrar = f"{pref_eq}{fl} {ln_edit:.1f} pts ({r['_dir']})"
            else:
                ln_mostrar = f"Over {ln_edit:.1f}"
        else:
            prob_actual = float(r["Prob_IA_%"])
            ln_mostrar = r["Linea_Txt"]
        st.metric("Prob. IA", f"{prob_actual:.1f}%")

    with c1:
        alerta_b = f" · ⚠️ {r['Alerta']}" if r["Alerta"] != "OK" else ""
        st.markdown(f"**{idx + 1}. {r['Jugador']} — `{r['Mercado']}`: {ln_mostrar}**")
        st.caption(
            f"{r['Partido']} · Salud: **{r['Salud']}** · {r['Fatiga']}{alerta_b}  \n"
            f"Proyección IA: {r['Mediana_IA']} · {r['Hit_Reciente']} · Fuente: {fuente_lbl}"
        )

    with c3:
        if formato_momio == "Decimal (x)":
            cuota_dec = st.number_input(
                "Momio casa", min_value=1.01, max_value=25.0, value=dec_default,
                step=0.01, format="%.2f",
                key=f"nba_dec_v{ver}_{fecha_str}_{perfil_lineas}_{idx}_{r['Jugador']}_{r['Mercado']}"
            )
        else:
            m_us = st.number_input(
                "Momio casa", value=int(dec_a_americano(dec_default)), step=10,
                key=f"nba_us_v{ver}_{fecha_str}_{perfil_lineas}_{idx}_{r['Jugador']}_{r['Mercado']}"
            )
            cuota_dec = americano_a_dec(m_us) or dec_default

    with c4:
        prob_ia = prob_actual / 100.0
        if es_pend:
            ev_ind = ((prob_ia * cuota_dec) - 1) * 100
            st.metric("Ventaja (+EV)", f"{ev_ind:+.1f}%", delta="VALOR (+EV)" if ev_ind >= 0 else "CARA", delta_color="normal" if ev_ind >= 0 else "inverse")
        else:
            col_d = "normal" if "GANADA" in res_pata else ("inverse" if "PERDIDA" in res_pata else "off")
            st.metric("Resultado Real", dato_real, delta=res_pata, delta_color=col_d)

    prob_conjunta *= prob_ia
    cuota_parlay *= cuota_dec
    if "GANADA" in res_pata:
        ganadas_p += 1
        cuota_efectiva *= cuota_dec
    elif "PERDIDA" in res_pata:
        perdidas_p += 1
    elif "DNP" in res_pata or "PUSH" in res_pata:
        anuladas_p += 1
    else:
        pendientes_p += 1
        cuota_efectiva *= cuota_dec

st.divider()
ev_total = ((prob_conjunta * cuota_parlay) - 1) * 100
cobro_est = monto_apuesta * cuota_parlay

m1, m2, m3, m4 = st.columns(4)
m1.metric("Multiplicador Parlay", f"{cuota_parlay:.2f}x", delta=f"US {dec_a_americano(cuota_parlay):+d}", delta_color="off")
m2.metric("Prob. Real Acierto", f"{prob_conjunta * 100:.1f}%")

if perdidas_p > 0:
    m3.metric("Balance Simulado", f"-${monto_apuesta:,.2f} MXN", delta=f"Patas: {ganadas_p}/{len(parlay_ia)} ganadas", delta_color="inverse")
    m4.metric("Estado Ticket", "❌ PERDIDO", delta=f"{perdidas_p} fallada(s)", delta_color="inverse")
elif pendientes_p == 0 and ganadas_p > 0:
    cobro_r = monto_apuesta * cuota_efectiva
    m3.metric("Cobro Real Simulado", f"${cobro_r:,.2f} MXN", delta=f"+${cobro_r - monto_apuesta:,.2f} MXN", delta_color="normal")
    m4.metric("Estado Ticket", "✅ PARLAY GANADO", delta=f"{ganadas_p}/{len(parlay_ia) - anuladas_p} acertadas", delta_color="normal")
else:
    m3.metric("Cobro Estimado", f"${cobro_est:,.2f} MXN", delta=f"Ganancia: +${cobro_est - monto_apuesta:,.2f}", delta_color="off")
    if ganadas_p > 0:
        m4.metric("Estado Ticket", "⏳ VIVO", delta=f"{ganadas_p} ganada(s), {pendientes_p} pendiente(s)", delta_color="off")
    else:
        umbral = 0.25 if perfil_lineas.startswith("Normal") else 0.38
        m4.metric("Veredicto IA", "JUGAR" if (prob_conjunta >= umbral and ev_total >= -3.0) else "REVISAR MOMIOS", delta=f"EV: {ev_total:+.1f}%")

# --- SECCIÓN 2: AUDITORÍA GLOBAL ---
df_cal = df_picks[df_picks["Resultado"].isin(["✅ GANADA", "❌ PERDIDA"])].copy()
if not df_cal.empty:
    st.divider()
    st.subheader(f"Efectividad Real de la IA · NBA ({fecha_str})")
    df_cal["_ok"] = (df_cal["Resultado"] == "✅ GANADA").astype(int)
    aciertos = int(df_cal["_ok"].sum())
    tot_eval = len(df_cal)
    pct_real = aciertos / tot_eval * 100
    pct_esp = df_cal["Prob_IA_%"].mean()

    k1, k2, k3 = st.columns(3)
    k1.metric("Picks Evaluados", f"{aciertos} / {tot_eval}")
    k2.metric("Acierto Real IA", f"{pct_real:.1f}%", delta=f"{pct_real - pct_esp:+.1f}% vs esperado")
    k3.metric("Prob. Prom. Esperada", f"{pct_esp:.1f}%")

    res_m = df_cal.groupby("Mercado", as_index=False).agg(
        Ganados=("_ok", "sum"), Evaluados=("_ok", "count"), Prob_Esperada=("Prob_IA_%", "mean")
    )
    res_m["Acierto_Real_%"] = (res_m["Ganados"] / res_m["Evaluados"] * 100).round(1)
    res_m["Prob_Esperada"] = res_m["Prob_Esperada"].round(1)
    st.dataframe(res_m.sort_values("Acierto_Real_%", ascending=False), use_container_width=True, hide_index=True)

# --- SECCIÓN 3: MARCADORES Y EXPLORADOR POR MERCADO ---
st.divider()
with st.expander(f"Ver cartelera y marcadores NBA ({fecha_str})", expanded=es_fecha_pasada):
    filas_m = []
    for j in juegos_dia:
        marc = f"{j['away_score']} - {j['home_score']}" if (j["away_score"] is not None and j["home_score"] is not None) else "Por jugar"
        sp_txt = f"{j['home_team']} {-j['spread_home_fav']:+.1f}" if j["spread_home_fav"] is not None else "-"
        filas_m.append({
            "Visitante": j["away_team"], "Marcador": marc, "Local": j["home_team"],
            "Spread": sp_txt, "Total": j["over_under"] or "-", "Estado": j["state"],
            "Fatiga": f"{j['away_team']}: {'B2B' if j['away_b2b'] else 'OK'} | {j['home_team']}: {'B2B' if j['home_b2b'] else 'OK'}",
        })
    st.dataframe(pd.DataFrame(filas_m), use_container_width=True, hide_index=True)

st.subheader(f"Explorar los 13 mercados NBA ({len(df_picks)})")
t_all, t_eq, t_ind, t_comb = st.tabs([
    "Top General",
    "Partido (ML / Spread / Totales)",
    "Individuales (Pts / FGM / Reb / Ast / 3PM)",
    "Combinados (PRA / RA / PR / PA)"
])

cols_v = [
    "Mercado", "Jugador", "Partido", "Linea_Txt", "Mediana_IA",
    "Prob_IA_%", "Dato_Real", "Resultado", "Hit_Reciente", "Salud", "Alerta"
]

with t_all:
    st.dataframe(df_picks[cols_v], use_container_width=True, hide_index=True)
with t_eq:
    st.dataframe(df_picks[df_picks["Mercado"].isin(["Money Line", "Spread", "Puntos Totales", "Puntos por Equipo"])][cols_v], use_container_width=True, hide_index=True)
with t_ind:
    st.dataframe(df_picks[df_picks["Mercado"].isin(["Puntos (Jugador)", "Tiros de Campo (FGM)", "Rebotes (Jugador)", "Asistencias (Jugador)", "Triples (3PM)"])][cols_v], use_container_width=True, hide_index=True)
with t_comb:
    st.dataframe(df_picks[df_picks["Mercado"].isin(["PRA (Pts+Reb+Ast)", "Reb + Ast (RA)", "Pts + Reb (PR)", "Pts + Ast (PA)"])][cols_v], use_container_width=True, hide_index=True)

if not df_vetados.empty:
    with st.expander(f"Descartados automáticamente por lesión ({len(df_vetados)})"):
        st.dataframe(
            df_vetados[["Mercado", "Jugador", "Partido", "Linea_Txt", "Prob_IA_%", "Salud", "Motivo_Veto"]],
            use_container_width=True, hide_index=True
        )
