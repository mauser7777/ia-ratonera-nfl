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

st.set_page_config(page_title="IA NHL · Picks, Parlays y Auditoría", layout="wide")

BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nhl.com/",
    "Origin": "https://www.nhl.com",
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

ESTATUS_VETO = {
    "out", "injured reserve", "ir", "ltir", "long-term", "suspended",
    "inactive", "non-roster", "scratched"
}

TODOS_MERCADOS_NHL = [
    "Moneyline",
    "Puck Line",
    "Total de Goles",
    "Tiros a Puerta (SOG)",
    "Puntos (1+)",
    "Asistencias (1+)",
    "Goles (Anota)",
]

ODDS_API_NHL_MARKETS = {
    "Moneyline": ("h2h", "h2h"),
    "Puck Line": ("spreads", "alternate_spreads"),
    "Total de Goles": ("totals", "alternate_totals"),
    "Tiros a Puerta (SOG)": ("player_shots_on_goal", "player_shots_on_goal_alternate"),
    "Puntos (1+)": ("player_points", "player_points_alternate"),
    "Asistencias (1+)": ("player_assists", "player_assists_alternate"),
    "Goles (Anota)": ("player_goal_scorer_anytime", "player_goal_scorer_anytime"),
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


def norm_name(nombre):
    s = unicodedata.normalize("NFKD", str(nombre)).encode("ascii", "ignore").decode("ascii")
    s = s.lower().replace(".", "").replace("'", "").replace("-", " ")
    s = re.sub(r"\b(jr|sr|ii|iii|iv)\b", "", s)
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


def fmt_linea_signed(val):
    return f"{val:+.1f}"


def http_get_json(url, params=None, timeout=12):
    r = requests.get(url, params=params, headers=BROWSER_HEADERS, timeout=timeout)
    r.raise_for_status()
    return r.json()


# --- MATRIZ EXACTA DE GOLES NHL (INCLUYE TIEMPO EXTRA / SHOOTOUT) ---
def evaluar_partido_nhl(lam_h, lam_a):
    max_g = 12
    g = np.arange(max_g + 1)
    ph = poisson.pmf(g, max(0.6, lam_h))
    pa = poisson.pmf(g, max(0.6, lam_a))
    mat = np.outer(ph, pa)
    mat = mat / mat.sum()

    p_ot_h = float(np.clip(0.515 + 0.04 * (lam_h - lam_a), 0.44, 0.59))
    p_home_ml = 0.0
    dist_diff_h = {}
    dist_tot = {}

    for h in range(max_g + 1):
        for a in range(max_g + 1):
            p = float(mat[h, a])
            if h > a:
                p_home_ml += p
                dist_diff_h[h - a] = dist_diff_h.get(h - a, 0.0) + p
                dist_tot[h + a] = dist_tot.get(h + a, 0.0) + p
            elif a > h:
                dist_diff_h[h - a] = dist_diff_h.get(h - a, 0.0) + p
                dist_tot[h + a] = dist_tot.get(h + a, 0.0) + p
            else:
                p_home_ml += p * p_ot_h
                dist_diff_h[1] = dist_diff_h.get(1, 0.0) + p * p_ot_h
                dist_diff_h[-1] = dist_diff_h.get(-1, 0.0) + p * (1.0 - p_ot_h)
                dist_tot[h + a + 1] = dist_tot.get(h + a + 1, 0.0) + p

    return {
        "p_home_ml": p_home_ml,
        "p_away_ml": 1.0 - p_home_ml,
        "dist_diff_h": dist_diff_h,
        "dist_tot": dist_tot,
    }


def prob_puckline_desde_lam(lam_h, lam_a, es_home, linea_pl):
    res = evaluar_partido_nhl(lam_h, lam_a)
    prob = 0.0
    for diff_h, p in res["dist_diff_h"].items():
        diff_eq = diff_h if es_home else -diff_h
        if diff_eq + float(linea_pl) > 0:
            prob += p
    return float(np.clip(prob, 0.05, 0.94))


def prob_total_desde_lam(lam_h, lam_a, direccion, linea_tot):
    res = evaluar_partido_nhl(lam_h, lam_a)
    prob = 0.0
    for tot, p in res["dist_tot"].items():
        if direccion == "Over" and tot > float(linea_tot):
            prob += p
        elif direccion == "Under" and tot < float(linea_tot):
            prob += p
    return float(np.clip(prob, 0.05, 0.94))


def prob_nbinom_over(mu, var, linea):
    k = int(np.floor(float(linea)))
    mu = max(0.15, float(mu))
    if var <= mu * 1.05:
        return float(1.0 - poisson.cdf(k, mu=mu))
    p_nb = mu / var
    r_nb = (mu ** 2) / (var - mu)
    return float(1.0 - nbinom.cdf(k, r_nb, p_nb))


def recalcular_prob_nhl(row, nueva_linea):
    dist = row.get("_dist", "poisson")
    if dist == "ml":
        return float(row["Prob_IA_%"])
    elif dist == "puckline":
        p = prob_puckline_desde_lam(row["_lam_h"], row["_lam_a"], row["_es_home"], nueva_linea)
        return round(p * 100.0, 1)
    elif dist == "total":
        p = prob_total_desde_lam(row["_lam_h"], row["_lam_a"], row["_dir_tot"], nueva_linea)
        return round(p * 100.0, 1)
    elif dist == "nbinom":
        p = prob_nbinom_over(row["_mu"], row["_var"], nueva_linea)
        return round(float(np.clip(p * 100.0, 5.0, 93.0)), 1)
    else:
        k = int(np.floor(float(nueva_linea)))
        p = float(1.0 - poisson.cdf(k, mu=max(0.08, float(row["_mu"]))))
        return round(float(np.clip(p * 100.0, 5.0, 93.0)), 1)


# --- 1. APIS OFICIALES NHL CON CABECERAS + RESPALDO AUTOMÁTICO ESPN ---
@st.cache_data(ttl=900, show_spinner=False)
def obtener_score_nhl(fecha_str):
    errores = []

    # Intento 1: NHL Score oficial
    try:
        data = http_get_json(f"https://api-web.nhle.com/v1/score/{fecha_str}")
        games = data.get("games", [])
        if games:
            return games, "NHL API (score)", None
    except Exception as e:
        errores.append(f"NHL score: {e}")

    # Intento 2: NHL Schedule oficial
    try:
        data = http_get_json(f"https://api-web.nhle.com/v1/schedule/{fecha_str}")
        for dia in data.get("gameWeek", []):
            if str(dia.get("date", ""))[:10] == fecha_str:
                games = dia.get("games", [])
                if games:
                    return games, "NHL API (schedule)", None
    except Exception as e:
        errores.append(f"NHL schedule: {e}")

    # Intento 3: Respaldo automático con ESPN NHL Scoreboard
    try:
        ymd = fecha_str.replace("-", "")
        data = http_get_json(
            "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/scoreboard",
            params={"dates": ymd},
        )
        games_espn = []
        for ev in data.get("events", []):
            comp = (ev.get("competitions") or [{}])[0]
            h_obj, a_obj = {}, {}
            for c in comp.get("competitors") or []:
                ab = norm_nhl_team((c.get("team") or {}).get("abbreviation", ""))
                sc_raw = c.get("score")
                sc_val = int(sc_raw) if (sc_raw is not None and str(sc_raw).isdigit()) else None
                if c.get("homeAway") == "home":
                    h_obj = {"abbrev": ab, "score": sc_val}
                elif c.get("homeAway") == "away":
                    a_obj = {"abbrev": ab, "score": sc_val}

            if not h_obj.get("abbrev") or not a_obj.get("abbrev"):
                continue

            st_espn = str(((ev.get("status") or {}).get("type") or {}).get("state", "pre")).lower()
            state_map = {"pre": "FUT", "in": "LIVE", "post": "FINAL"}
            games_espn.append({
                "id": ev.get("id"),
                "homeTeam": h_obj,
                "awayTeam": a_obj,
                "gameState": state_map.get(st_espn, "FUT"),
            })
        if games_espn:
            nota = " | ".join(errores) if errores else None
            return games_espn, "ESPN (Respaldo)", nota
    except Exception as e:
        errores.append(f"ESPN scoreboard: {e}")

    return [], "Sin datos", " | ".join(errores) if errores else None


def _extraer_entries_espn(nodo, salida):
    if isinstance(nodo, dict):
        if "standings" in nodo and isinstance(nodo["standings"], dict):
            salida.extend(nodo["standings"].get("entries", []))
        for ch in nodo.get("children", []):
            _extraer_entries_espn(ch, salida)


@st.cache_data(ttl=3600, show_spinner=False)
def obtener_standings_nhl(fecha_ref_str, es_hoy_o_futuro):
    # Intento 1: NHL Standings oficial
    url = "https://api-web.nhle.com/v1/standings/now" if es_hoy_o_futuro else f"https://api-web.nhle.com/v1/standings/{fecha_ref_str}"
    try:
        data = http_get_json(url).get("standings", [])
        equipos = {}
        for row in data:
            ab = norm_nhl_team(row.get("teamAbbrev"))
            if not ab:
                continue
            gp = max(1, int(row.get("gamesPlayed", 1) or 1))
            gf = float(row.get("goalFor", 0) or 0)
            ga = float(row.get("goalAgainst", 0) or 0)
            l10_w = int(row.get("l10Wins", 5) or 0)
            l10_l = int(row.get("l10Losses", 5) or 0)
            l10_o = int(row.get("l10OtLosses", 0) or 0)
            l10_gp = max(1, l10_w + l10_l + l10_o)
            l10_gf = float(row.get("l10GoalsFor", gf / gp * l10_gp) or 0)
            l10_ga = float(row.get("l10GoalsAgainst", ga / gp * l10_gp) or 0)

            equipos[ab] = {
                "gp": gp,
                "gf_pg": gf / gp,
                "ga_pg": ga / gp,
                "l10_gf_pg": l10_gf / l10_gp,
                "l10_ga_pg": l10_ga / l10_gp,
                "l10_win_pct": l10_w / l10_gp,
                "l10_txt": f"L10: {l10_w}-{l10_l}-{l10_o}",
                "pt_pct": float(row.get("pointPctg", 0.5) or 0.5),
            }
        if equipos:
            return equipos
    except Exception:
        pass

    # Intento 2: Respaldo ESPN NHL Standings
    try:
        data = http_get_json("https://site.api.espn.com/apis/v2/sports/hockey/nhl/standings")
        entries = []
        _extraer_entries_espn(data, entries)
        equipos = {}
        for ent in entries:
            ab = norm_nhl_team((ent.get("team") or {}).get("abbreviation", ""))
            if not ab:
                continue
            smap = {s.get("name"): s.get("value") for s in ent.get("stats", []) if s.get("name")}
            gp = max(1.0, float(smap.get("gamesPlayed") or 1.0))
            gf = float(smap.get("pointsFor") or smap.get("goalsFor") or (3.0 * gp))
            ga = float(smap.get("pointsAgainst") or smap.get("goalsAgainst") or (3.0 * gp))
            w = int(float(smap.get("wins") or 0))
            l_ = int(float(smap.get("losses") or 0))
            ot = int(float(smap.get("otLosses") or 0))
            equipos[ab] = {
                "gp": int(gp),
                "gf_pg": gf / gp,
                "ga_pg": ga / gp,
                "l10_gf_pg": gf / gp,
                "l10_ga_pg": ga / gp,
                "l10_win_pct": w / gp,
                "l10_txt": f"Rec: {w}-{l_}-{ot}",
                "pt_pct": float(smap.get("winPercent") or (w / gp)),
            }
        return equipos
    except Exception:
        return {}


@st.cache_data(ttl=1800, show_spinner=False)
def obtener_momios_espn_nhl(fecha_str):
    ymd = fecha_str.replace("-", "")
    momios = {}
    try:
        data = http_get_json(
            "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/scoreboard",
            params={"dates": ymd},
        )
        for ev in data.get("events", []):
            comp = (ev.get("competitions") or [{}])[0]
            ht, at = "", ""
            for c in comp.get("competitors") or []:
                ab = norm_nhl_team((c.get("team") or {}).get("abbreviation", ""))
                if c.get("homeAway") == "home":
                    ht = ab
                elif c.get("homeAway") == "away":
                    at = ab
            if not ht or not at:
                continue
            odds_list = comp.get("odds") or []
            if not odds_list:
                continue
            od = odds_list[0] or {}
            h_od = od.get("homeTeamOdds") or {}
            a_od = od.get("awayTeamOdds") or {}

            momios[(at, ht)] = {
                "home_ml": h_od.get("moneyLine"),
                "away_ml": a_od.get("moneyLine"),
                "over_under": float(od["overUnder"]) if od.get("overUnder") is not None else None,
                "fuente": (od.get("provider") or {}).get("name", "ESPN"),
            }
    except Exception:
        pass
    return momios


@st.cache_data(ttl=1800, show_spinner="Consultando lesionados NHL en vivo...")
def obtener_lesionados_nhl():
    por_nombre, por_equipo_corta = {}, {}
    total_cargados, error = 0, None
    try:
        data = http_get_json("https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/injuries", timeout=15)
        for team_block in data.get("injuries", []):
            team_abbr = norm_nhl_team(TEAM_NAME_TO_NHL.get(team_block.get("displayName", ""), ""))
            for item in team_block.get("injuries", []):
                ath = item.get("athlete", {}) or {}
                nombre = ath.get("displayName") or ath.get("fullName") or ""
                if not nombre:
                    continue
                ath_team = norm_nhl_team((ath.get("team") or {}).get("abbreviation", "")) or team_abbr
                status_raw = str(item.get("status", "")).strip()
                details = item.get("details", {}) or {}
                lesion_tipo = str(details.get("type", "") or "").strip()
                st_low = status_raw.lower()

                if any(v in st_low for v in ESTATUS_VETO):
                    categoria = "OUT"
                elif "day-to-day" in st_low or "questionable" in st_low or "doubtful" in st_low:
                    categoria = "DTD"
                elif st_low in ("active", "healthy", ""):
                    continue
                else:
                    categoria = "DTD"

                info = {
                    "jugador": nombre, "equipo": ath_team,
                    "status": status_raw or "Lesionado",
                    "categoria": categoria, "lesion": lesion_tipo,
                }
                por_nombre[norm_name(nombre)] = info
                if ath_team:
                    por_equipo_corta[(ath_team, clave_nombre_corta(nombre))] = info
                total_cargados += 1
    except Exception as e:
        error = f"No se pudo cargar el reporte de lesionados NHL ({e})."
    return por_nombre, por_equipo_corta, total_cargados, error


def buscar_lesion_nhl(jugador, equipo, por_nombre, por_equipo_corta):
    info = por_nombre.get(norm_name(jugador))
    if info:
        return info
    return por_equipo_corta.get((norm_nhl_team(equipo), clave_nombre_corta(jugador)))


# --- DESCARGA PARALELA DE ROSTERS Y GAME LOGS NHL (CON CABECERAS DE NAVEGADOR) ---
def _fetch_club_skaters(team_abbr):
    try:
        data = http_get_json(f"https://api-web.nhle.com/v1/club-stats/{team_abbr}/now", timeout=10)
        skaters = data.get("skaters", [])
        validos = [s for s in skaters if int(s.get("gamesPlayed", 0) or 0) >= 4]
        top_shots = sorted(validos, key=lambda x: float(x.get("shots", 0) or 0) / max(1, int(x.get("gamesPlayed", 1))), reverse=True)[:5]
        top_pts = sorted(validos, key=lambda x: float(x.get("points", 0) or 0) / max(1, int(x.get("gamesPlayed", 1))), reverse=True)[:5]
        unicos = {}
        for p in top_shots + top_pts:
            pid = p.get("playerId")
            if pid and pid not in unicos:
                nombre = f"{get_str(p.get('firstName'))} {get_str(p.get('lastName'))}".strip()
                unicos[pid] = {
                    "player_id": int(pid),
                    "nombre": nombre,
                    "team": team_abbr,
                    "pos": get_str(p.get("positionCode")),
                }
            if len(unicos) >= 7:
                break
        return team_abbr, list(unicos.values())
    except Exception:
        return team_abbr, []


def _fetch_player_gamelog(meta):
    pid = meta["player_id"]
    try:
        data = http_get_json(f"https://api-web.nhle.com/v1/player/{pid}/game-log/now", timeout=10)
        return meta, data.get("gameLog", [])
    except Exception:
        return meta, []


@st.cache_data(ttl=7200, show_spinner="Descargando game logs oficiales de la NHL...")
def cargar_logs_equipos_nhl(equipos_tuple):
    jugadores_meta = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_fetch_club_skaters, eq) for eq in equipos_tuple]
        for f in as_completed(futs):
            _, lista = f.result()
            jugadores_meta.extend(lista)

    logs_por_jugador = []
    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(_fetch_player_gamelog, m) for m in jugadores_meta]
        for f in as_completed(futs):
            meta, gl = f.result()
            if gl:
                logs_por_jugador.append((meta, gl))

    return logs_por_jugador


# --- THE ODDS API OPCIONAL PARA NHL ---
@st.cache_data(ttl=1800, show_spinner="Consultando líneas y momios reales NHL (FanDuel / DraftKings)...")
def consultar_the_odds_api_nhl(api_key, picks_clave, es_normal):
    base = "https://api.the-odds-api.com/v4/sports/icehockey_nhl"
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
        par_mk = ODDS_API_NHL_MARKETS.get(merc)
        eq_full = NHL_TEAMS_FULL.get(norm_nhl_team(eq), "")
        ev_id = ev_por_equipo.get(eq_full)
        if not ev_id and eq == "UTA":
            ev_id = ev_por_equipo.get("Utah Mammoth")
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
            eq_names = {NHL_TEAMS_FULL.get(norm_nhl_team(eq), "")}
            if eq == "UTA":
                eq_names.add("Utah Mammoth")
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

                        if merc == "Moneyline":
                            if out.get("name") in eq_names:
                                if mejor is None or precio > mejor[1]:
                                    mejor = (0.0, precio, None, bk_name)
                        elif merc == "Puck Line":
                            if out.get("name") in eq_names and pt is not None:
                                diff = abs(float(pt) - linea_ia)
                                if mejor is None or diff < mejor[0]:
                                    mejor = (diff, precio, float(pt), bk_name)
                        elif merc == "Total de Goles":
                            if out.get("name") == dir_tot and pt is not None:
                                diff = abs(float(pt) - linea_ia)
                                if mejor is None or diff < mejor[0]:
                                    mejor = (diff, precio, float(pt), bk_name)
                        elif merc == "Goles (Anota)":
                            if nombres_coinciden(jug, out.get("description", "") or out.get("name", "")):
                                if mejor is None or precio > mejor[1]:
                                    mejor = (0.0, precio, 0.5, bk_name)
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


# --- 2. MOTOR PRINCIPAL IA NHL ---
@st.cache_data(ttl=1800, show_spinner="Entrenando IA NHL (LightGBM + Matriz OT/SO)...")
def generar_predicciones_nhl(fecha_str, perfil_lineas):
    es_normal = (perfil_lineas == "Normal de Casa (Estándar)")
    hoy_dt = (datetime.utcnow() - timedelta(hours=6)).date()
    fecha_dt = datetime.strptime(fecha_str, "%Y-%m-%d").date()
    fecha_ayer_str = (fecha_dt - timedelta(days=1)).strftime("%Y-%m-%d")
    es_hoy_o_futuro = (fecha_dt >= hoy_dt)

    games_raw, fuente_cal, diag_err = obtener_score_nhl(fecha_str)
    if not games_raw:
        return pd.DataFrame(), [], 0, fuente_cal, diag_err

    games_ayer, _, _ = obtener_score_nhl(fecha_ayer_str)
    equipos_b2b = set()
    for ga in games_ayer:
        equipos_b2b.add(norm_nhl_team((ga.get("homeTeam") or {}).get("abbrev")))
        equipos_b2b.add(norm_nhl_team((ga.get("awayTeam") or {}).get("abbrev")))

    standings = obtener_standings_nhl(fecha_ayer_str, es_hoy_o_futuro)
    espn_odds = obtener_momios_espn_nhl(fecha_str) if es_hoy_o_futuro else {}
    espn_cnt = 0

    juegos_dia = []
    equipos_hoy = set()
    info_por_equipo = {}

    for g in games_raw:
        ht = norm_nhl_team((g.get("homeTeam") or {}).get("abbrev"))
        at = norm_nhl_team((g.get("awayTeam") or {}).get("abbrev"))
        if not ht or not at:
            continue
        state = str(g.get("gameState", "FUT")).upper()
        terminado = state in ("FINAL", "OFF")
        en_vivo = state in ("LIVE", "CRIT")
        hs = (g.get("homeTeam") or {}).get("score")
        as_ = (g.get("awayTeam") or {}).get("score")

        if terminado and hs is not None and as_ is not None:
            etiq = f"{at} @ {ht} [{int(as_)}-{int(hs)} Final]"
        elif en_vivo and hs is not None and as_ is not None:
            etiq = f"EN VIVO · {at} @ {ht} [{int(as_)}-{int(hs)}]"
        else:
            etiq = f"{at} @ {ht}"

        gkey = "-".join(sorted([ht, at]))
        juegos_dia.append({
            "game_id": g.get("id"),
            "home_team": ht, "away_team": at,
            "state": state, "terminado": terminado,
            "home_score": hs, "away_score": as_,
            "partido_filtro": etiq, "game_key": gkey,
            "home_b2b": ht in equipos_b2b, "away_b2b": at in equipos_b2b,
        })
        equipos_hoy.add(ht)
        equipos_hoy.add(at)

    liga_gf = float(np.mean([v["gf_pg"] for v in standings.values()])) if standings else 3.05

    # BLOQUE A: MERCADOS DE PARTIDO
    resultados_all = []
    for j in juegos_dia:
        ht, at = j["home_team"], j["away_team"]
        st_h = standings.get(ht, {"gf_pg": 3.0, "ga_pg": 3.0, "l10_gf_pg": 3.0, "l10_ga_pg": 3.0, "l10_txt": "L10: -", "l10_win_pct": 0.5, "pt_pct": 0.5})
        st_a = standings.get(at, {"gf_pg": 3.0, "ga_pg": 3.0, "l10_gf_pg": 3.0, "l10_ga_pg": 3.0, "l10_txt": "L10: -", "l10_win_pct": 0.5, "pt_pct": 0.5})

        h_att = 0.60 * st_h["gf_pg"] + 0.40 * st_h["l10_gf_pg"]
        h_def = 0.60 * st_h["ga_pg"] + 0.40 * st_h["l10_ga_pg"]
        a_att = 0.60 * st_a["gf_pg"] + 0.40 * st_a["l10_gf_pg"]
        a_def = 0.60 * st_a["ga_pg"] + 0.40 * st_a["l10_ga_pg"]

        lam_h = (h_att * a_def) / max(2.2, liga_gf) * 1.045
        lam_a = (a_att * h_def) / max(2.2, liga_gf) * 0.965

        if j["home_b2b"] and not j["away_b2b"]:
            lam_h *= 0.95
            lam_a *= 1.05
        elif j["away_b2b"] and not j["home_b2b"]:
            lam_a *= 0.94
            lam_h *= 1.05

        eo = espn_odds.get((at, ht))
        fuente_partido = "Modelo IA NHL"
        if eo:
            espn_cnt += 1
            fuente_partido = f"En vivo ({eo['fuente']})"
            if eo.get("over_under"):
                ou_casa = float(eo["over_under"])
                tot_ia = lam_h + lam_a
                if tot_ia > 0:
                    fac = (0.75 * tot_ia + 0.25 * ou_casa) / tot_ia
                    lam_h *= fac
                    lam_a *= fac

        lam_h = float(np.clip(lam_h, 1.5, 4.8))
        lam_a = float(np.clip(lam_a, 1.5, 4.8))
        tot_esp = lam_h + lam_a
        mat_res = evaluar_partido_nhl(lam_h, lam_a)

        info_por_equipo[ht] = {
            "opp": at, "is_home": 1, "b2b": int(j["home_b2b"]),
            "b2b_txt": "B2B (Cansado)" if j["home_b2b"] else "Descansado",
            "opp_ga": a_def, "team_gf": h_att, "partido": f"{at} @ {ht}",
            "partido_filtro": j["partido_filtro"], "game_key": j["game_key"],
            "terminado": j["terminado"], "tot_esp": tot_esp,
        }
        info_por_equipo[at] = {
            "opp": ht, "is_home": 0, "b2b": int(j["away_b2b"]),
            "b2b_txt": "B2B (Cansado)" if j["away_b2b"] else "Descansado",
            "opp_ga": h_def, "team_gf": a_att, "partido": f"{at} @ {ht}",
            "partido_filtro": j["partido_filtro"], "game_key": j["game_key"],
            "terminado": j["terminado"], "tot_esp": tot_esp,
        }

        nota_b2b = f"{at}: {'B2B' if j['away_b2b'] else 'OK'} / {ht}: {'B2B' if j['home_b2b'] else 'OK'}"

        # A1. MONEYLINE
        p_h_ml, p_a_ml = mat_res["p_home_ml"], mat_res["p_away_ml"]
        if p_h_ml >= p_a_ml:
            gan, p_ml, es_h = ht, p_h_ml, True
            ml_us = eo.get("home_ml") if eo else None
            ref_txt = f"{ht} {st_h['l10_txt']} · Goles IA: {lam_h:.2f}-{lam_a:.2f}"
        else:
            gan, p_ml, es_h = at, p_a_ml, False
            ml_us = eo.get("away_ml") if eo else None
            ref_txt = f"{at} {st_a['l10_txt']} · Goles IA: {lam_a:.2f}-{lam_h:.2f}"

        p_ml_pct = round(p_ml * 100, 1)
        ml_dec = americano_a_dec(ml_us) or estimar_momio_casa(p_ml_pct)
        if p_ml_pct >= (54.0 if es_normal else 58.0):
            resultados_all.append({
                "Tipo": "PARTIDO", "Mercado": "Moneyline",
                "Jugador": f"{gan} (Ganador)", "player_id": 0, "Equipo": gan,
                "Partido": f"{at} @ {ht}", "Partido_Filtro": j["partido_filtro"],
                "Terminado": j["terminado"], "Linea_Txt": f"{gan} ML",
                "Mediana_IA": round(lam_h if es_h else lam_a, 2),
                "Prob_IA_%": p_ml_pct, "Hit_Reciente": ref_txt, "Fatiga": nota_b2b,
                "Momio_Ref_Dec": round(ml_dec, 2), "Fuente_Ref": fuente_partido,
                "Score_Base": round(p_ml_pct + 3.5, 1), "Alerta_Base": "OK",
                "_dist": "ml", "_lam_h": lam_h, "_lam_a": lam_a, "_es_home": es_h,
                "_dir_tot": "", "_mu": 0.0, "_var": 1.0, "_step_edit": 0.5,
                "_umbral_hit": 0.0, "_stat_col": "", "_game_key": j["game_key"],
                "_home_team": ht, "_away_team": at,
                "_home_score": j["home_score"], "_away_score": j["away_score"],
            })

        # A2. PUCK LINE
        if es_normal:
            cands_pl = [
                (ht, True, -1.5, prob_puckline_desde_lam(lam_h, lam_a, True, -1.5)),
                (ht, True, +1.5, prob_puckline_desde_lam(lam_h, lam_a, True, +1.5)),
                (at, False, -1.5, prob_puckline_desde_lam(lam_h, lam_a, False, -1.5)),
                (at, False, +1.5, prob_puckline_desde_lam(lam_h, lam_a, False, +1.5)),
            ]
            mejor_pl = max(cands_pl, key=lambda x: x[3] - (0.04 if x[2] > 0 else 0.0))
        else:
            cands_pl = [
                (ht, True, +1.5, prob_puckline_desde_lam(lam_h, lam_a, True, +1.5)),
                (at, False, +1.5, prob_puckline_desde_lam(lam_h, lam_a, False, +1.5)),
                (ht, True, +2.5, prob_puckline_desde_lam(lam_h, lam_a, True, +2.5)),
                (at, False, +2.5, prob_puckline_desde_lam(lam_h, lam_a, False, +2.5)),
            ]
            mejor_pl = max(cands_pl, key=lambda x: x[3] - (0.08 if x[2] == 2.5 else 0.0))

        eq_pl, es_h_pl, lin_pl, prob_pl = mejor_pl
        p_pl_pct = round(prob_pl * 100, 1)
        if p_pl_pct >= (54.0 if es_normal else 66.0):
            resultados_all.append({
                "Tipo": "PARTIDO", "Mercado": "Puck Line",
                "Jugador": f"{eq_pl} (Puck Line)", "player_id": 0, "Equipo": eq_pl,
                "Partido": f"{at} @ {ht}", "Partido_Filtro": j["partido_filtro"],
                "Terminado": j["terminado"], "Linea_Txt": f"{eq_pl} {fmt_linea_signed(lin_pl)}",
                "Mediana_IA": round((lam_h - lam_a) if es_h_pl else (lam_a - lam_h), 2),
                "Prob_IA_%": p_pl_pct,
                "Hit_Reciente": f"Proy. Goles: {at} {lam_a:.1f} - {lam_h:.1f} {ht}",
                "Fatiga": nota_b2b,
                "Momio_Ref_Dec": estimar_momio_casa(p_pl_pct), "Fuente_Ref": "Estimado IA NHL",
                "Score_Base": round(p_pl_pct + 2.0, 1), "Alerta_Base": "OK",
                "_dist": "puckline", "_lam_h": lam_h, "_lam_a": lam_a, "_es_home": es_h_pl,
                "_dir_tot": "", "_mu": 0.0, "_var": 1.0, "_step_edit": 1.0,
                "_umbral_hit": float(lin_pl), "_stat_col": "", "_game_key": j["game_key"],
                "_home_team": ht, "_away_team": at,
                "_home_score": j["home_score"], "_away_score": j["away_score"],
            })

        # A3. TOTAL DE GOLES
        if es_normal:
            lin_tot = 5.5 if tot_esp < 6.0 else 6.5
            p_ov = prob_total_desde_lam(lam_h, lam_a, "Over", lin_tot)
            p_un = prob_total_desde_lam(lam_h, lam_a, "Under", lin_tot)
            dir_t, p_tot = ("Over", p_ov) if p_ov >= p_un else ("Under", p_un)
        else:
            p_o45 = prob_total_desde_lam(lam_h, lam_a, "Over", 4.5)
            p_u75 = prob_total_desde_lam(lam_h, lam_a, "Under", 7.5)
            dir_t, lin_tot, p_tot = ("Over", 4.5, p_o45) if p_o45 >= p_u75 else ("Under", 7.5, p_u75)

        p_tot_pct = round(p_tot * 100, 1)
        if p_tot_pct >= (54.0 if es_normal else 65.0):
            resultados_all.append({
                "Tipo": "PARTIDO", "Mercado": "Total de Goles",
                "Jugador": f"Total ({at} @ {ht})", "player_id": 0, "Equipo": ht,
                "Partido": f"{at} @ {ht}", "Partido_Filtro": j["partido_filtro"],
                "Terminado": j["terminado"], "Linea_Txt": f"{dir_t} {lin_tot} Goles",
                "Mediana_IA": round(tot_esp, 2), "Prob_IA_%": p_tot_pct,
                "Hit_Reciente": f"Proy. Total: {tot_esp:.2f} goles", "Fatiga": nota_b2b,
                "Momio_Ref_Dec": estimar_momio_casa(p_tot_pct), "Fuente_Ref": fuente_partido,
                "Score_Base": round(p_tot_pct + 1.5, 1), "Alerta_Base": "OK",
                "_dist": "total", "_lam_h": lam_h, "_lam_a": lam_a, "_es_home": True,
                "_dir_tot": dir_t, "_mu": tot_esp, "_var": tot_esp, "_step_edit": 0.5,
                "_umbral_hit": float(lin_tot), "_stat_col": "", "_game_key": j["game_key"],
                "_home_team": ht, "_away_team": at,
                "_home_score": j["home_score"], "_away_score": j["away_score"],
            })

    # BLOQUE B: PROPS DE JUGADORES
    logs_jugadores = cargar_logs_equipos_nhl(tuple(sorted(equipos_hoy)))
    filas_train, filas_pred_jug = [], []
    reales_jug_fecha = {}

    for meta, gl in logs_jugadores:
        pid = meta["player_id"]
        eq = meta["team"]
        if eq not in info_por_equipo:
            continue

        for g_item in gl:
            if str(g_item.get("gameDate", ""))[:10] == fecha_str:
                reales_jug_fecha[pid] = {
                    "shots": int(g_item.get("shots", 0) or 0),
                    "points": int(g_item.get("points", 0) or 0),
                    "assists": int(g_item.get("assists", 0) or 0),
                    "goals": int(g_item.get("goals", 0) or 0),
                }
                break

        prev_games = [g_item for g_item in gl if str(g_item.get("gameDate", ""))[:10] < fecha_str]
        prev_games.sort(key=lambda x: str(x.get("gameDate", "")))
        if len(prev_games) < 5:
            continue

        es_def = 1 if meta["pos"] == "D" else 0
        hist_rows = []
        for gi in prev_games:
            opp_g = norm_nhl_team(gi.get("opponentAbbrev"))
            hist_rows.append({
                "shots": float(gi.get("shots", 0) or 0),
                "points": float(gi.get("points", 0) or 0),
                "assists": float(gi.get("assists", 0) or 0),
                "goals": float(gi.get("goals", 0) or 0),
                "pp_pts": float(gi.get("powerPlayPoints", 0) or 0),
                "toi": parse_toi_min(gi.get("toi")),
                "is_home": 1 if str(gi.get("homeRoadFlag", "")).upper() == "H" else 0,
                "opp_ga": standings.get(opp_g, {}).get("ga_pg", liga_gf),
            })

        hdf = pd.DataFrame(hist_rows)
        for k in range(5, len(hdf)):
            w5 = hdf.iloc[k - 5:k]
            w10 = hdf.iloc[max(0, k - 10):k]
            cur = hdf.iloc[k]
            filas_train.append({
                "sog_L5": w5["shots"].mean(), "sog_L10": w10["shots"].mean(), "sog_std": w10["shots"].std() or 1.0,
                "pts_L5": w5["points"].mean(), "pts_L10": w10["points"].mean(),
                "ast_L5": w5["assists"].mean(), "ast_L10": w10["assists"].mean(),
                "gol_L5": w5["goals"].mean(), "gol_L10": w10["goals"].mean(),
                "pp_L10": w10["pp_pts"].mean(), "toi_L5": w5["toi"].mean(),
                "is_home": cur["is_home"], "opp_ga": cur["opp_ga"], "es_def": es_def,
                "y_shots": cur["shots"], "y_points": cur["points"],
                "y_assists": cur["assists"], "y_goals": cur["goals"],
            })

        w5 = hdf.tail(5)
        w10 = hdf.tail(10)
        ctx = info_por_equipo[eq]
        if w5["toi"].mean() < 12.0:
            continue

        filas_pred_jug.append({
            "player_id": pid, "Jugador": meta["nombre"], "Equipo": eq, "Pos": meta["pos"],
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

    if filas_pred_jug:
        pred_jdf = pd.DataFrame(filas_pred_jug)
        train_jdf = pd.DataFrame(filas_train)
        feats_j = [
            "sog_L5", "sog_L10", "sog_std", "pts_L5", "pts_L10",
            "ast_L5", "ast_L10", "gol_L5", "gol_L10",
            "pp_L10", "toi_L5", "is_home", "opp_ga", "es_def"
        ]
        usa_lgbm = len(train_jdf) >= 80
        params_p = dict(
            objective="poisson", n_estimators=140, learning_rate=0.035,
            max_depth=3, min_child_samples=18, random_state=42, verbose=-1
        )
        modelos_j = {}
        if usa_lgbm:
            for ycol in ["y_shots", "y_points", "y_assists", "y_goals"]:
                modelos_j[ycol] = lgb.LGBMRegressor(**params_p).fit(train_jdf[feats_j], np.maximum(train_jdf[ycol], 0))

        for idx_p, r in pred_jdf.iterrows():
            ctx = r["ctx"]
            X_row = pred_jdf.loc[[idx_p], feats_j]
            adj_b2b = 0.95 if ctx["b2b"] == 1 else 1.0
            adj_opp = float(np.clip(ctx["opp_ga"] / max(2.2, liga_gf), 0.88, 1.14))

            if usa_lgbm:
                mu_sog = float(0.65 * modelos_j["y_shots"].predict(X_row)[0] + 0.35 * r["sog_L10"]) * adj_b2b
                mu_pts = float(0.60 * modelos_j["y_points"].predict(X_row)[0] + 0.40 * r["pts_L10"]) * adj_b2b
                mu_ast = float(0.60 * modelos_j["y_assists"].predict(X_row)[0] + 0.40 * r["ast_L10"]) * adj_b2b
                mu_gol = float(0.60 * modelos_j["y_goals"].predict(X_row)[0] + 0.40 * r["gol_L10"]) * adj_b2b
            else:
                mu_sog = (0.55 * r["sog_L5"] + 0.45 * r["sog_L10"]) * adj_opp * adj_b2b
                mu_pts = (0.55 * r["pts_L5"] + 0.45 * r["pts_L10"]) * adj_opp * adj_b2b
                mu_ast = (0.55 * r["ast_L5"] + 0.45 * r["ast_L10"]) * adj_opp * adj_b2b
                mu_gol = (0.55 * r["gol_L5"] + 0.45 * r["gol_L10"]) * adj_opp * adj_b2b

            # 1) SOG
            var_sog = max(mu_sog * 1.12, 0.5 * (r["sog_std"] ** 2) + 0.5 * mu_sog)
            if es_normal:
                lin_sog = 3.5 if mu_sog >= 3.65 else (2.5 if mu_sog >= 2.55 else 1.5)
            else:
                lin_sog = 2.5 if mu_sog >= 3.85 else 1.5

            p_sog_pct = round(float(np.clip(prob_nbinom_over(mu_sog, var_sog, lin_sog) * 100.0, 5.0, 91.0)), 1)
            hits_sog = sum(v > lin_sog for v in r["sog_vals"])
            tot_sog = len(r["sog_vals"])
            hr_sog = hits_sog / max(1, tot_sog)

            if p_sog_pct >= (58.0 if es_normal else 68.0) and hr_sog >= (0.50 if es_normal else 0.65):
                resultados_all.append({
                    "Tipo": "JUGADOR", "Mercado": "Tiros a Puerta (SOG)",
                    "Jugador": r["Jugador"], "player_id": int(r["player_id"]), "Equipo": r["Equipo"],
                    "Partido": ctx["partido"], "Partido_Filtro": ctx["partido_filtro"],
                    "Terminado": ctx["terminado"], "Linea_Txt": f"Over {lin_sog} SOG",
                    "Mediana_IA": round(mu_sog, 2), "Prob_IA_%": p_sog_pct,
                    "Hit_Reciente": f"Hit L{tot_sog}: {hits_sog}/{tot_sog} · TOI: {r['toi_L5']:.1f}m",
                    "Fatiga": ctx["b2b_txt"],
                    "Momio_Ref_Dec": estimar_momio_casa(p_sog_pct), "Fuente_Ref": "Estimado IA NHL",
                    "Score_Base": round(p_sog_pct + hr_sog * 12.0 + (2.0 if r["toi_L5"] >= 18 else 0.0), 1),
                    "Alerta_Base": "Fatiga B2B" if ctx["b2b"] == 1 else "OK",
                    "_dist": "nbinom", "_lam_h": 0.0, "_lam_a": 0.0, "_es_home": True,
                    "_dir_tot": "", "_mu": mu_sog, "_var": var_sog, "_step_edit": 1.0,
                    "_umbral_hit": float(lin_sog), "_stat_col": "shots", "_game_key": ctx["game_key"],
                    "_home_team": "", "_away_team": "", "_home_score": None, "_away_score": None,
                })

            # 2) PUNTOS
            lin_pts = 1.5 if (es_normal and mu_pts >= 1.55) else 0.5
            p_pts_pct = round(float(np.clip((1.0 - poisson.cdf(int(np.floor(lin_pts)), mu=max(0.1, mu_pts))) * 100.0, 5.0, 88.0)), 1)
            hits_pts = sum(v > lin_pts for v in r["pts_vals"])
            tot_pts = len(r["pts_vals"])
            hr_pts = hits_pts / max(1, tot_pts)

            if p_pts_pct >= (57.0 if es_normal else 64.0) and hr_pts >= 0.55:
                resultados_all.append({
                    "Tipo": "JUGADOR", "Mercado": "Puntos (1+)",
                    "Jugador": r["Jugador"], "player_id": int(r["player_id"]), "Equipo": r["Equipo"],
                    "Partido": ctx["partido"], "Partido_Filtro": ctx["partido_filtro"],
                    "Terminado": ctx["terminado"], "Linea_Txt": f"Over {lin_pts} Pts",
                    "Mediana_IA": round(mu_pts, 2), "Prob_IA_%": p_pts_pct,
                    "Hit_Reciente": f"Hit L{tot_pts}: {hits_pts}/{tot_pts} · TOI: {r['toi_L5']:.1f}m",
                    "Fatiga": ctx["b2b_txt"],
                    "Momio_Ref_Dec": estimar_momio_casa(p_pts_pct), "Fuente_Ref": "Estimado IA NHL",
                    "Score_Base": round(p_pts_pct + hr_pts * 10.0 + (2.0 if r["pp_L10"] >= 0.35 else 0.0), 1),
                    "Alerta_Base": "Fatiga B2B" if ctx["b2b"] == 1 else "OK",
                    "_dist": "poisson", "_lam_h": 0.0, "_lam_a": 0.0, "_es_home": True,
                    "_dir_tot": "", "_mu": mu_pts, "_var": mu_pts, "_step_edit": 1.0,
                    "_umbral_hit": float(lin_pts), "_stat_col": "points", "_game_key": ctx["game_key"],
                    "_home_team": "", "_away_team": "", "_home_score": None, "_away_score": None,
                })

            # 3) ASISTENCIAS
            p_ast_pct = round(float(np.clip((1.0 - poisson.cdf(0, mu=max(0.08, mu_ast))) * 100.0, 5.0, 82.0)), 1)
            hits_ast = sum(v >= 1 for v in r["ast_vals"])
            tot_ast = len(r["ast_vals"])
            hr_ast = hits_ast / max(1, tot_ast)

            if p_ast_pct >= (48.0 if es_normal else 56.0) and hr_ast >= 0.45:
                resultados_all.append({
                    "Tipo": "JUGADOR", "Mercado": "Asistencias (1+)",
                    "Jugador": r["Jugador"], "player_id": int(r["player_id"]), "Equipo": r["Equipo"],
                    "Partido": ctx["partido"], "Partido_Filtro": ctx["partido_filtro"],
                    "Terminado": ctx["terminado"], "Linea_Txt": "Over 0.5 Ast",
                    "Mediana_IA": round(mu_ast, 2), "Prob_IA_%": p_ast_pct,
                    "Hit_Reciente": f"Hit L{tot_ast}: {hits_ast}/{tot_ast} · TOI: {r['toi_L5']:.1f}m",
                    "Fatiga": ctx["b2b_txt"],
                    "Momio_Ref_Dec": estimar_momio_casa(p_ast_pct), "Fuente_Ref": "Estimado IA NHL",
                    "Score_Base": round(p_ast_pct + hr_ast * 8.0, 1),
                    "Alerta_Base": "Fatiga B2B" if ctx["b2b"] == 1 else "OK",
                    "_dist": "poisson", "_lam_h": 0.0, "_lam_a": 0.0, "_es_home": True,
                    "_dir_tot": "", "_mu": mu_ast, "_var": mu_ast, "_step_edit": 1.0,
                    "_umbral_hit": 0.5, "_stat_col": "assists", "_game_key": ctx["game_key"],
                    "_home_team": "", "_away_team": "", "_home_score": None, "_away_score": None,
                })

            # 4) GOLES
            p_gol_pct = round(float(np.clip((1.0 - poisson.cdf(0, mu=max(0.05, mu_gol))) * 100.0, 5.0, 72.0)), 1)
            hits_gol = sum(v >= 1 for v in r["gol_vals"])
            tot_gol = len(r["gol_vals"])
            hr_gol = hits_gol / max(1, tot_gol)

            if p_gol_pct >= (38.0 if es_normal else 48.0) and hr_gol >= 0.35:
                resultados_all.append({
                    "Tipo": "JUGADOR", "Mercado": "Goles (Anota)",
                    "Jugador": r["Jugador"], "player_id": int(r["player_id"]), "Equipo": r["Equipo"],
                    "Partido": ctx["partido"], "Partido_Filtro": ctx["partido_filtro"],
                    "Terminado": ctx["terminado"], "Linea_Txt": "Anota Gol (0.5+)",
                    "Mediana_IA": round(mu_gol, 2), "Prob_IA_%": p_gol_pct,
                    "Hit_Reciente": f"Hit L{tot_gol}: {hits_gol}/{tot_gol} · SOG L5: {r['sog_L5']:.1f}",
                    "Fatiga": ctx["b2b_txt"],
                    "Momio_Ref_Dec": estimar_momio_casa(p_gol_pct), "Fuente_Ref": "Estimado IA NHL",
                    "Score_Base": round(p_gol_pct + hr_gol * 6.0, 1),
                    "Alerta_Base": "Fatiga B2B" if ctx["b2b"] == 1 else "OK",
                    "_dist": "poisson", "_lam_h": 0.0, "_lam_a": 0.0, "_es_home": True,
                    "_dir_tot": "", "_mu": mu_gol, "_var": mu_gol, "_step_edit": 1.0,
                    "_umbral_hit": 0.5, "_stat_col": "goals", "_game_key": ctx["game_key"],
                    "_home_team": "", "_away_team": "", "_home_score": None, "_away_score": None,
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
                hs, as_ = r["_home_score"], r["_away_score"]
                if hs is None or as_ is None:
                    reales.append("-")
                    estados.append("⏳ Pendiente")
                    continue
                hs_i, as_i = int(hs), int(as_)
                ht, at = r["_home_team"], r["_away_team"]
                if r["Mercado"] == "Moneyline":
                    reales.append(f"{at} {as_i} - {hs_i} {ht}")
                    gan_r = ht if hs_i > as_i else at
                    estados.append("✅ GANADA" if gan_r == r["Equipo"] else "❌ PERDIDA")
                elif r["Mercado"] == "Puck Line":
                    diff_eq = (hs_i - as_i) if r["_es_home"] else (as_i - hs_i)
                    reales.append(f"{at} {as_i}-{hs_i} {ht} ({r['Equipo']} {diff_eq:+d})")
                    estados.append("✅ GANADA" if (diff_eq + float(r["_umbral_hit"])) > 0 else "❌ PERDIDA")
                elif r["Mercado"] == "Total de Goles":
                    tot_r = hs_i + as_i
                    reales.append(f"{tot_r} goles ({at} {as_i}-{hs_i} {ht})")
                    ok = (tot_r > float(r["_umbral_hit"])) if r["_dir_tot"] == "Over" else (tot_r < float(r["_umbral_hit"]))
                    estados.append("✅ GANADA" if ok else "❌ PERDIDA")
                else:
                    reales.append("-")
                    estados.append("⏳ Pendiente")
            else:
                st_r = reales_jug_fecha.get(int(r["player_id"]))
                if st_r is None:
                    reales.append("No jugó (DNP)")
                    estados.append("⚪ DNP (Anulada)")
                else:
                    val = float(st_r.get(r["_stat_col"], 0))
                    reales.append(f"{val:.0f}")
                    estados.append("✅ GANADA" if val > float(r["_umbral_hit"]) else "❌ PERDIDA")

        df_out["Dato_Real"] = reales
        df_out["Resultado"] = estados

    return df_out, juegos_dia, espn_cnt, fuente_cal, diag_err


def aplicar_lesionados_nhl(df, por_nombre, por_equipo_corta, vetar_dtd, aplicar_filtro_vivo):
    if df.empty:
        return df, pd.DataFrame()
    df = df.copy()
    saluds, alertas, scores, vetados, motivos = [], [], [], [], []

    for _, r in df.iterrows():
        score = float(r["Score_Base"])
        alerta = r["Alerta_Base"]
        es_vetado = False
        motivo = ""

        if not aplicar_filtro_vivo or r["Terminado"]:
            saluds.append("Histórico" if r["Terminado"] else "Sin verificar")
            alertas.append(alerta)
            scores.append(round(score, 1))
            vetados.append(False)
            motivos.append("")
            continue

        if r["Tipo"] == "JUGADOR":
            les = buscar_lesion_nhl(r["Jugador"], r["Equipo"], por_nombre, por_equipo_corta)
            if les:
                det = f" ({les['lesion']})" if les["lesion"] else ""
                if les["categoria"] == "OUT":
                    saluds.append(f"FUERA: {les['status']}{det}")
                    es_vetado = True
                    motivo = f"Lesión ({les['status']}{det})"
                else:
                    saluds.append(f"DTD: {les['status']}{det}")
                    score -= 6.0
                    if vetar_dtd:
                        es_vetado = True
                        motivo = f"Day-to-Day ({les['status']}{det})"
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


def armar_parlay_nhl(df, num_patas, evitar_mismo_partido, diversificar):
    if df.empty:
        return pd.DataFrame()
    pool = df[df["Alerta"] == "OK"].copy()
    if len(pool) < num_patas:
        pool = df.copy()
    pool = pool.sort_values(["Score_IA", "Prob_IA_%"], ascending=[False, False])

    elegidas = []
    usados, juegos_usados, ml_pl_juego = set(), set(), set()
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
            if row["Mercado"] in ("Moneyline", "Puck Line") and row["_game_key"] in ml_pl_juego:
                continue
            if pasadas == 1 and diversificar and mercados_cnt.get(row["Mercado"], 0) >= 1:
                continue

            elegidas.append(row)
            usados.add(id_u)
            juegos_usados.add(row["_game_key"])
            if row["Mercado"] in ("Moneyline", "Puck Line"):
                ml_pl_juego.add(row["_game_key"])
            mercados_cnt[row["Mercado"]] = mercados_cnt.get(row["Mercado"], 0) + 1

    return pd.DataFrame(elegidas)


# --- INTERFAZ WEB NHL ---
st.title("IA NHL · Parlays, Líneas en Vivo y Auditoría Diaria")

hoy_mx = (datetime.utcnow() - timedelta(hours=6)).date()

try:
    api_key_secret = st.secrets.get("ODDS_API_KEY", "")
except Exception:
    api_key_secret = ""

if "nhl_odds_cache" not in st.session_state:
    st.session_state["nhl_odds_cache"] = {}
if "nhl_odds_ver" not in st.session_state:
    st.session_state["nhl_odds_ver"] = 0

with st.sidebar:
    st.header("Fecha y Estilo NHL")
    fecha_sel = st.date_input(
        "Jornada (Hoy, Mañana o Pasada para auditar)",
        value=hoy_mx,
        min_value=hoy_mx - timedelta(days=45),
        max_value=hoy_mx + timedelta(days=3),
    )
    fecha_str = fecha_sel.strftime("%Y-%m-%d")
    es_fecha_pasada = (fecha_sel < hoy_mx)

    perfil_lineas = st.radio(
        "Rango de líneas",
        ["Normal de Casa (Estándar)", "Ratonero Realista (Altas alcanzables)"],
        index=0,
    )

df_raw, juegos_dia, espn_cnt, fuente_cal, diag_err = generar_predicciones_nhl(fecha_str, perfil_lineas)

if not juegos_dia:
    st.warning(f"No se encontraron partidos de la NHL para el **{fecha_str}**. Prueba cambiar la fecha en la barra lateral.")
    if diag_err:
        st.caption(f"Diagnóstico técnico: `{diag_err}`")
    if st.button("Reintentar conexión ahora"):
        st.cache_data.clear()
        st.rerun()
    st.stop()

hay_pendientes = (not df_raw.empty) and bool((~df_raw["Terminado"]).any())
if hay_pendientes and not es_fecha_pasada:
    por_nombre, por_equipo_corta, total_les, err_les = obtener_lesionados_nhl()
else:
    por_nombre, por_equipo_corta, total_les, err_les = {}, {}, 0, None

with st.sidebar:
    st.divider()
    st.header("Seleccionar Partido")
    ocultar_finalizados = st.checkbox(
        "Ocultar juegos ya finalizados",
        value=(not es_fecha_pasada) and hay_pendientes,
    )
    df_menu = df_raw[~df_raw["Terminado"]] if (not df_raw.empty and ocultar_finalizados) else df_raw
    if df_menu.empty:
        df_menu = df_raw

    lista_partidos = sorted(df_menu["Partido_Filtro"].unique().tolist()) if not df_menu.empty else []
    opciones_p = ["Todos los partidos del día"] + lista_partidos
    idx_p = 1 if len(lista_partidos) == 1 else 0
    partido_sel = st.selectbox("Enfoque de análisis", opciones_p, index=idx_p)
    es_un_partido = (partido_sel != "Todos los partidos del día")

    st.divider()
    st.header("Mercados NHL (7)")
    mercados_sel = st.multiselect("Incluir en la IA:", TODOS_MERCADOS_NHL, default=TODOS_MERCADOS_NHL)

    st.divider()
    st.header("Configurar Parlay IA")
    num_patas = st.slider("Número de patas", 2, 6, 3)
    diversificar = st.checkbox("Variar mercados en el parlay", value=True)
    evitar_mismo_juego = False if es_un_partido else st.checkbox("Evitar repetir partido", value=True)

    st.divider()
    st.header("Blindaje en Vivo")
    vetar_dtd = st.checkbox("Excluir jugadores Day-To-Day (Duda)", value=True)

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
    if st.button("Refrescar Datos NHL"):
        st.cache_data.clear()
        st.rerun()

if df_raw.empty:
    st.warning("No se pudieron generar proyecciones para esta fecha.")
    st.stop()

df_trabajo = df_raw[~df_raw["Terminado"]].copy() if ocultar_finalizados else df_raw.copy()
if df_trabajo.empty:
    df_trabajo = df_raw.copy()
if es_un_partido:
    df_trabajo = df_trabajo[df_trabajo["Partido_Filtro"] == partido_sel].copy()
df_trabajo = df_trabajo[df_trabajo["Mercado"].isin(mercados_sel)].copy()

df_picks, df_vetados = aplicar_lesionados_nhl(
    df_trabajo, por_nombre, por_equipo_corta, vetar_dtd, aplicar_filtro_vivo=(not es_fecha_pasada)
)

badge_espn = f" · Momios ESPN en vivo: {espn_cnt} juego(s)" if espn_cnt > 0 else ""
st.caption(
    f"Fecha: **{fecha_str}** · Partidos NHL: **{len(juegos_dia)}** · Fuente: **{fuente_cal}** · "
    f"Estilo: **{perfil_lineas}**{badge_espn}"
)
if diag_err:
    st.info(f"Aviso de respaldo: se usó {fuente_cal} porque la API primaria respondió: `{diag_err}`")
if err_les:
    st.warning(err_les)

if df_picks.empty:
    st.warning("No quedaron picks con los filtros actuales. Prueba activar más mercados o desmarcar Day-To-Day.")
    st.stop()

# --- SECCIÓN 1: PARLAY AUTOMÁTICO NHL ---
hay_pend_parlay = bool((df_picks["Resultado"] == "⏳ Pendiente").any())
st.subheader(
    f"Parlay Recomendado por la IA · NHL ({fecha_str})"
    if hay_pend_parlay else f"Auditoría del Parlay IA · NHL ({fecha_str})"
)

parlay_ia = armar_parlay_nhl(df_picks, num_patas, evitar_mismo_juego, diversificar)

if hay_pend_parlay:
    if odds_api_key:
        if st.button("Jalar líneas y momios reales NHL (FanDuel / DraftKings)"):
            picks_clv = tuple(
                (r["Jugador"], r["Equipo"], r["Mercado"], float(r["_umbral_hit"]), r["_dir_tot"])
                for _, r in parlay_ia.iterrows()
                if r["Resultado"] == "⏳ Pendiente"
            )
            res_v, rest, err_a = consultar_the_odds_api_nhl(
                odds_api_key, picks_clv, es_normal=perfil_lineas.startswith("Normal")
            )
            if err_a:
                st.error(err_a)
            else:
                st.session_state["nhl_odds_cache"] = res_v
                st.session_state["nhl_odds_ver"] += 1
                msg_r = f" (Créditos restantes: {rest})" if rest is not None else ""
                st.success(f"Se cargaron {len(res_v)} línea(s) reales{msg_r}.")
    else:
        st.caption(
            "Modo sin llave activo: Moneyline/Totales se sincronizan con **ESPN en vivo**. "
            "Ajusta cualquier línea o momio que veas en **Draftea/Caliente** y la IA recalcula la probabilidad exacta."
        )

odds_cache = st.session_state.get("nhl_odds_cache", {})
ver = st.session_state.get("nhl_odds_ver", 0)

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
    linea_default = float(info_api["linea"]) if (info_api and info_api["linea"] is not None) else float(r["_umbral_hit"])

    c1, c2, c3, c4 = st.columns([3.0, 1.5, 1.5, 1.8])

    with c2:
        if es_pend and r["_dist"] != "ml":
            lbl_ln = (
                f"Puck Line ({r['Equipo']})" if r["_dist"] == "puckline"
                else (f"{r['_dir_tot']} Goles" if r["_dist"] == "total" else "Línea casa")
            )
            linea_edit = st.number_input(
                lbl_ln, value=float(linea_default), step=float(r["_step_edit"]),
                format="%.1f", key=f"nhl_ln_v{ver}_{fecha_str}_{perfil_lineas}_{idx}_{r['Jugador']}_{r['Mercado']}"
            )
            prob_actual = recalcular_prob_nhl(r, linea_edit)
            linea_mostrar = (
                f"{r['Equipo']} {fmt_linea_signed(linea_edit)}" if r["_dist"] == "puckline"
                else (f"{r['_dir_tot']} {linea_edit:.1f} Goles" if r["_dist"] == "total" else f"Over {linea_edit:.1f}")
            )
        else:
            prob_actual = float(r["Prob_IA_%"])
            linea_mostrar = r["Linea_Txt"]
        st.metric("Prob. IA", f"{prob_actual:.1f}%")

    with c1:
        alerta_b = f" · ⚠️ {r['Alerta']}" if r["Alerta"] != "OK" else ""
        st.markdown(f"**{idx + 1}. {r['Jugador']} — `{r['Mercado']}`: {linea_mostrar}**")
        st.caption(
            f"{r['Partido']} · Salud: **{r['Salud']}** · {r['Fatiga']}{alerta_b}  \n"
            f"Proyección IA: {r['Mediana_IA']} · {r['Hit_Reciente']} · Fuente: {fuente_lbl}"
        )

    with c3:
        if formato_momio == "Decimal (x)":
            cuota_dec = st.number_input(
                "Momio casa", min_value=1.01, max_value=25.0, value=dec_default,
                step=0.01, format="%.2f",
                key=f"nhl_dec_v{ver}_{fecha_str}_{perfil_lineas}_{idx}_{r['Jugador']}_{r['Mercado']}"
            )
        else:
            momio_us = st.number_input(
                "Momio casa", value=int(dec_a_americano(dec_default)), step=10,
                key=f"nhl_us_v{ver}_{fecha_str}_{perfil_lineas}_{idx}_{r['Jugador']}_{r['Mercado']}"
            )
            cuota_dec = americano_a_dec(momio_us) or dec_default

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
    elif "DNP" in res_pata:
        anuladas_p += 1
    else:
        pendientes_p += 1
        cuota_efectiva *= cuota_dec

st.divider()
ev_total = ((prob_conjunta * cuota_parlay) - 1) * 100
momio_parlay_us = dec_a_americano(cuota_parlay)
cobro_est = monto_apuesta * cuota_parlay

m1, m2, m3, m4 = st.columns(4)
m1.metric("Momio Parlay", f"{cuota_parlay:.2f}x", delta=f"US {momio_parlay_us:+d}", delta_color="off")
m2.metric("Prob. Real Acierto", f"{prob_conjunta * 100:.1f}%")

if perdidas_p > 0:
    m3.metric("Balance Simulado", f"-${monto_apuesta:,.2f} MXN", delta=f"Patas: {ganadas_p}/{len(parlay_ia)} ganadas", delta_color="inverse")
    m4.metric("Estado del Ticket", "❌ PERDIDO", delta=f"{perdidas_p} fallada(s)", delta_color="inverse")
elif pendientes_p == 0 and ganadas_p > 0:
    cobro_real = monto_apuesta * cuota_efectiva
    m3.metric("Cobro Real Simulado", f"${cobro_real:,.2f} MXN", delta=f"+${cobro_real - monto_apuesta:,.2f} MXN", delta_color="normal")
    m4.metric("Estado del Ticket", "✅ PARLAY GANADO", delta=f"{ganadas_p}/{len(parlay_ia) - anuladas_p} acertadas", delta_color="normal")
else:
    m3.metric("Cobro Estimado", f"${cobro_est:,.2f} MXN", delta=f"Ganancia: +${cobro_est - monto_apuesta:,.2f}", delta_color="off")
    if ganadas_p > 0:
        m4.metric("Estado del Ticket", "⏳ VIVO", delta=f"{ganadas_p} ganada(s), {pendientes_p} pendiente(s)", delta_color="off")
    else:
        umbral = 0.25 if perfil_lineas.startswith("Normal") else 0.40
        m4.metric("Veredicto IA", "JUGAR" if (prob_conjunta >= umbral and ev_total >= -3.0) else "REVISAR MOMIOS", delta=f"EV: {ev_total:+.1f}%")

# --- SECCIÓN 2: AUDITORÍA GLOBAL DEL DÍA ---
df_cal = df_picks[df_picks["Resultado"].isin(["✅ GANADA", "❌ PERDIDA"])].copy()
if not df_cal.empty:
    st.divider()
    st.subheader(f"Efectividad Real de la IA · NHL ({fecha_str})")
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

# --- SECCIÓN 3: MARCADORES Y EXPLORADOR ---
st.divider()
with st.expander(f"Ver partidos y marcadores NHL ({fecha_str})", expanded=es_fecha_pasada):
    filas_m = []
    for j in juegos_dia:
        marc = f"{int(j['away_score'])} - {int(j['home_score'])}" if (j["away_score"] is not None and j["home_score"] is not None) else "Por jugar"
        filas_m.append({
            "Visitante": j["away_team"],
            "Marcador": marc,
            "Local": j["home_team"],
            "Estado": j["state"],
            "Fatiga": f"{j['away_team']}: {'B2B' if j['away_b2b'] else 'OK'} | {j['home_team']}: {'B2B' if j['home_b2b'] else 'OK'}",
        })
    st.dataframe(pd.DataFrame(filas_m), use_container_width=True, hide_index=True)

st.subheader(f"Explorar todos los picks NHL ({len(df_picks)})")
t_all, t_eq, t_sog, t_pts = st.tabs(["Top General", "Partido (ML / PL / Goles)", "Tiros a Puerta (SOG)", "Puntos / Asist / Goles"])
cols_v = ["Mercado", "Jugador", "Partido", "Linea_Txt", "Mediana_IA", "Prob_IA_%", "Dato_Real", "Resultado", "Hit_Reciente", "Fatiga", "Salud"]

with t_all:
    st.dataframe(df_picks[cols_v], use_container_width=True, hide_index=True)
with t_eq:
    st.dataframe(df_picks[df_picks["Mercado"].isin(["Moneyline", "Puck Line", "Total de Goles"])][cols_v], use_container_width=True, hide_index=True)
with t_sog:
    st.dataframe(df_picks[df_picks["Mercado"] == "Tiros a Puerta (SOG)"][cols_v], use_container_width=True, hide_index=True)
with t_pts:
    st.dataframe(df_picks[df_picks["Mercado"].isin(["Puntos (1+)", "Asistencias (1+)", "Goles (Anota)"])][cols_v], use_container_width=True, hide_index=True)

if not df_vetados.empty:
    with st.expander(f"Descartados por lesión ({len(df_vetados)})"):
        st.dataframe(
            df_vetados[["Mercado", "Jugador", "Partido", "Linea_Txt", "Prob_IA_%", "Salud", "Motivo_Veto"]],
            use_container_width=True, hide_index=True
        )
