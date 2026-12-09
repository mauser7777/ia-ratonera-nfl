import warnings
warnings.filterwarnings("ignore")

from datetime import datetime, timedelta
import requests
import streamlit as st
import pandas as pd
import numpy as np
from scipy.stats import poisson

st.set_page_config(page_title="IA NHL · Mercados Draftea", layout="wide")

BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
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

MERCADOS_DRAFTEA = [
    "Money Line",
    "1x2 (Sin TE)",
    "Spread",
    "Goles totales",
    "Ambos anotan (Sin TE)",
    "Total goles equipo",
    "¿Habrá tiempo extra?",
]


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


def http_get_json(url, params=None, timeout=12):
    r = requests.get(url, params=params, headers=BROWSER_HEADERS, timeout=timeout)
    r.raise_for_status()
    return r.json()


def americano_a_dec(us):
    if us is None or pd.isna(us) or us == 0:
        return None
    us = float(us)
    if us < 0:
        return (100.0 / abs(us)) + 1.0
    return (us / 100.0) + 1.0


def dec_a_americano(dec):
    if dec <= 1.01:
        return -10000
    if dec >= 2.0:
        return int(round((dec - 1) * 100))
    return int(round(-100 / (dec - 1)))


def estimar_momio_draftea(prob_pct, margen=1.05):
    prob_vig = min(0.95, max(0.08, (prob_pct / 100.0) * margen))
    return max(1.04, round(1.0 / prob_vig, 2))


def fmt_signed(val):
    return f"{val:+.1f}"


# --- MOTOR PROBABILÍSTICO COHERENTE (60 MIN REG + OT/SO CALIBRADO A NHL) ---
def construir_matriz_nhl(lam_h_reg, lam_a_reg):
    """
    Construye distribución conjunta de goles en 60 min (con ajuste Dixon-Coles
    en la diagonal de empates para reflejar la tasa real de ~22-23% de OT en NHL)
    y deriva los resultados finales incluyendo tiempo extra / shootout.
    """
    max_g = 12
    g = np.arange(max_g + 1)
    ph = poisson.pmf(g, max(0.6, lam_h_reg))
    pa = poisson.pmf(g, max(0.6, lam_a_reg))
    mat_reg = np.outer(ph, pa)

    # Calibración empírica NHL: los empates al minuto 60 ocurren ~1.46x más que Poisson puro
    for k in range(max_g + 1):
        mat_reg[k, k] *= 1.46
    mat_reg = mat_reg / mat_reg.sum()

    # Probabilidades exactas de 60 minutos (Sin TE ni penales)
    p_reg_home = float(np.sum(np.tril(mat_reg, k=-1)))  # fila h > col a
    p_reg_away = float(np.sum(np.triu(mat_reg, k=1)))   # col a > fila h
    p_reg_tie = float(np.trace(mat_reg))                # h == a -> Tiempo Extra

    # Ambos equipos anotan en 60 min (h >= 1 y a >= 1)
    p_btts_si = float(np.sum(mat_reg[1:, 1:]))
    p_btts_no = 1.0 - p_btts_si

    # Distribución final (incluyendo gol ganador de OT/SO cuando h == a)
    p_ot_home = float(np.clip(0.515 + 0.04 * (lam_h_reg - lam_a_reg), 0.44, 0.59))
    p_ml_home = p_reg_home + p_reg_tie * p_ot_home
    p_ml_away = 1.0 - p_ml_home

    dist_diff_h = {}   # margen final (home - away)
    dist_tot = {}      # goles totales finales
    dist_h_fin = {}    # goles finales local
    dist_a_fin = {}    # goles finales visita

    for h in range(max_g + 1):
        for a in range(max_g + 1):
            p = float(mat_reg[h, a])
            if h != a:
                dist_diff_h[h - a] = dist_diff_h.get(h - a, 0.0) + p
                dist_tot[h + a] = dist_tot.get(h + a, 0.0) + p
                dist_h_fin[h] = dist_h_fin.get(h, 0.0) + p
                dist_a_fin[a] = dist_a_fin.get(a, 0.0) + p
            else:
                ph_ot = p * p_ot_home
                pa_ot = p * (1.0 - p_ot_home)
                dist_diff_h[1] = dist_diff_h.get(1, 0.0) + ph_ot
                dist_diff_h[-1] = dist_diff_h.get(-1, 0.0) + pa_ot
                dist_tot[h + a + 1] = dist_tot.get(h + a + 1, 0.0) + p
                dist_h_fin[h + 1] = dist_h_fin.get(h + 1, 0.0) + ph_ot
                dist_h_fin[h] = dist_h_fin.get(h, 0.0) + pa_ot
                dist_a_fin[a] = dist_a_fin.get(a, 0.0) + ph_ot
                dist_a_fin[a + 1] = dist_a_fin.get(a + 1, 0.0) + pa_ot

    return {
        "p_ml_home": p_ml_home,
        "p_ml_away": p_ml_away,
        "p_reg_home": p_reg_home,
        "p_reg_tie": p_reg_tie,
        "p_reg_away": p_reg_away,
        "p_btts_si": p_btts_si,
        "p_btts_no": p_btts_no,
        "p_ot_si": p_reg_tie,
        "p_ot_no": 1.0 - p_reg_tie,
        "dist_diff_h": dist_diff_h,
        "dist_tot": dist_tot,
        "dist_h_fin": dist_h_fin,
        "dist_a_fin": dist_a_fin,
        "exp_h_fin": sum(k * v for k, v in dist_h_fin.items()),
        "exp_a_fin": sum(k * v for k, v in dist_a_fin.items()),
        "exp_tot_fin": sum(k * v for k, v in dist_tot.items()),
    }


def prob_spread(mat, es_home, linea):
    p = 0.0
    for diff_h, prob in mat["dist_diff_h"].items():
        diff_eq = diff_h if es_home else -diff_h
        if diff_eq + float(linea) > 0:
            p += prob
    return float(np.clip(p, 0.03, 0.96))


def prob_over_dist(dist_dict, direccion, linea):
    p = 0.0
    for goles, prob in dist_dict.items():
        if direccion == "Over" and goles > float(linea):
            p += prob
        elif direccion == "Under" and goles < float(linea):
            p += prob
    return float(np.clip(p, 0.03, 0.96))


def recalcular_prob_draftea(row, nueva_linea):
    mat = construir_matriz_nhl(float(row["_lam_h"]), float(row["_lam_a"]))
    tipo = row["_dist_tipo"]
    if tipo == "spread":
        return round(prob_spread(mat, bool(row["_es_home"]), nueva_linea) * 100.0, 1)
    if tipo == "total":
        return round(prob_over_dist(mat["dist_tot"], row["_dir"], nueva_linea) * 100.0, 1)
    if tipo == "team_total":
        d = mat["dist_h_fin"] if row["_es_home"] else mat["dist_a_fin"]
        return round(prob_over_dist(d, row["_dir"], nueva_linea) * 100.0, 1)
    return float(row["Prob_IA_%"])


# --- 1. CARGA DE PARTIDOS, STANDINGS Y MOMIOS (TRIPLE RESPALDO) ---
@st.cache_data(ttl=900, show_spinner=False)
def obtener_partidos_nhl(fecha_str):
    errores = []

    # Intento 1: NHL API score
    try:
        data = http_get_json(f"https://api-web.nhle.com/v1/score/{fecha_str}")
        games = data.get("games", [])
        if games:
            salida = []
            for g in games:
                ht = norm_nhl_team((g.get("homeTeam") or {}).get("abbrev"))
                at = norm_nhl_team((g.get("awayTeam") or {}).get("abbrev"))
                if not ht or not at:
                    continue
                st_g = str(g.get("gameState", "FUT")).upper()
                per_type = str((g.get("gameOutcome") or {}).get("lastPeriodType", "REG")).upper()
                went_ot = per_type in ("OT", "SO")
                salida.append({
                    "home_team": ht, "away_team": at, "state": st_g,
                    "terminado": st_g in ("FINAL", "OFF"),
                    "en_vivo": st_g in ("LIVE", "CRIT"),
                    "home_score": (g.get("homeTeam") or {}).get("score"),
                    "away_score": (g.get("awayTeam") or {}).get("score"),
                    "went_ot": went_ot,
                    "per_label": per_type if st_g in ("FINAL", "OFF") else st_g,
                })
            if salida:
                return salida, "NHL API (Oficial)", None
    except Exception as e:
        errores.append(f"NHL score: {e}")

    # Intento 2: ESPN NHL Scoreboard (respaldo sólido en nube)
    try:
        ymd = fecha_str.replace("-", "")
        data = http_get_json(
            "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/scoreboard",
            params={"dates": ymd},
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

            status_obj = ev.get("status") or {}
            st_type = (status_obj.get("type") or {})
            st_state = str(st_type.get("state", "pre")).lower()
            short_det = str(st_type.get("shortDetail", "")).upper()
            periodo = int(status_obj.get("period", 0) or 0)
            terminado = (st_state == "post")
            went_ot = terminado and (periodo > 3 or "OT" in short_det or "SO" in short_det)
            state_map = {"pre": "FUT", "in": "LIVE", "post": "FINAL"}
            per_lbl = "OT/SO" if went_ot else ("REG" if terminado else short_det)

            salida.append({
                "home_team": ht, "away_team": at, "state": state_map.get(st_state, "FUT"),
                "terminado": terminado, "en_vivo": (st_state == "in"),
                "home_score": hs, "away_score": as_,
                "went_ot": went_ot, "per_label": per_lbl,
            })
        if salida:
            return salida, "ESPN NHL (En vivo)", None
    except Exception as e:
        errores.append(f"ESPN: {e}")

    return [], "Sin datos", " | ".join(errores) if errores else None


def _extraer_entries_espn(nodo, salida):
    if isinstance(nodo, dict):
        if "standings" in nodo and isinstance(nodo["standings"], dict):
            salida.extend(nodo["standings"].get("entries", []))
        for ch in nodo.get("children", []):
            _extraer_entries_espn(ch, salida)


@st.cache_data(ttl=3600, show_spinner=False)
def obtener_standings_nhl(fecha_ref_str, es_hoy_o_futuro):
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
                "gf_pg": gf / gp, "ga_pg": ga / gp,
                "l10_gf_pg": l10_gf / l10_gp, "l10_ga_pg": l10_ga / l10_gp,
                "racha": f"L10: {l10_w}-{l10_l}-{l10_o}",
            }
        if equipos:
            return equipos
    except Exception:
        pass

    # Respaldo ESPN Standings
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
                "gf_pg": gf / gp, "ga_pg": ga / gp,
                "l10_gf_pg": gf / gp, "l10_ga_pg": ga / gp,
                "racha": f"Rec: {w}-{l_}-{ot}",
            }
        return equipos
    except Exception:
        return {}


@st.cache_data(ttl=1200, show_spinner=False)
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


# --- 2. GENERADOR PRINCIPAL DE PICKS DRAFTEA NHL ---
@st.cache_data(ttl=1200, show_spinner="Calculando los 8 mercados Draftea NHL...")
def generar_modelo_nhl_draftea(fecha_str, perfil_lineas):
    es_normal = (perfil_lineas == "Normal de Casa (Estándar)")
    hoy_dt = (datetime.utcnow() - timedelta(hours=6)).date()
    fecha_dt = datetime.strptime(fecha_str, "%Y-%m-%d").date()
    fecha_ayer_str = (fecha_dt - timedelta(days=1)).strftime("%Y-%m-%d")
    es_hoy_o_futuro = (fecha_dt >= hoy_dt)

    juegos_dia, fuente_cal, diag_err = obtener_partidos_nhl(fecha_str)
    if not juegos_dia:
        return pd.DataFrame(), [], {}, 0, fuente_cal, diag_err

    # Detectar Back-to-Back (jugaron ayer)
    juegos_ayer, _, _ = obtener_partidos_nhl(fecha_ayer_str)
    b2b_set = set()
    for ga in juegos_ayer:
        b2b_set.add(ga["home_team"])
        b2b_set.add(ga["away_team"])

    standings = obtener_standings_nhl(fecha_ayer_str, es_hoy_o_futuro)
    espn_odds = obtener_momios_espn_nhl(fecha_str) if es_hoy_o_futuro else {}
    liga_gf = float(np.mean([v["gf_pg"] for v in standings.values()])) if standings else 3.05

    picks_all = []
    vistas_partido = {}
    espn_cnt = 0

    for j in juegos_dia:
        ht, at = j["home_team"], j["away_team"]
        h_b2b = ht in b2b_set
        a_b2b = at in b2b_set
        j["home_b2b"] = h_b2b
        j["away_b2b"] = a_b2b

        if j["terminado"] and j["home_score"] is not None and j["away_score"] is not None:
            suf_ot = " (TE/SO)" if j["went_ot"] else ""
            etiq = f"{at} @ {ht} [{int(j['away_score'])}-{int(j['home_score'])} Final{suf_ot}]"
        elif j["en_vivo"] and j["home_score"] is not None and j["away_score"] is not None:
            etiq = f"EN VIVO · {at} @ {ht} [{int(j['away_score'])}-{int(j['home_score'])}]"
        else:
            etiq = f"{at} @ {ht}"
        j["partido_filtro"] = etiq
        gkey = "-".join(sorted([ht, at]))

        st_h = standings.get(ht, {"gf_pg": 3.0, "ga_pg": 3.0, "l10_gf_pg": 3.0, "l10_ga_pg": 3.0, "racha": "-"})
        st_a = standings.get(at, {"gf_pg": 3.0, "ga_pg": 3.0, "l10_gf_pg": 3.0, "l10_ga_pg": 3.0, "racha": "-"})

        h_att = 0.60 * st_h["gf_pg"] + 0.40 * st_h["l10_gf_pg"]
        h_def = 0.60 * st_h["ga_pg"] + 0.40 * st_h["l10_ga_pg"]
        a_att = 0.60 * st_a["gf_pg"] + 0.40 * st_a["l10_gf_pg"]
        a_def = 0.60 * st_a["ga_pg"] + 0.40 * st_a["l10_ga_pg"]

        # Tasas esperadas en 60 minutos reglamentarios (factor 0.962 descuenta el gol extra de OT/SO)
        lam_h = (h_att * a_def) / max(2.2, liga_gf) * 1.04 * 0.962
        lam_a = (a_att * h_def) / max(2.2, liga_gf) * 0.965 * 0.962

        if h_b2b and not a_b2b:
            lam_h *= 0.95
            lam_a *= 1.05
        elif a_b2b and not h_b2b:
            lam_a *= 0.94
            lam_h *= 1.05

        eo = espn_odds.get((at, ht))
        fuente_ln = "Modelo IA NHL"
        if eo:
            espn_cnt += 1
            fuente_ln = f"En vivo ({eo['fuente']})"
            if eo.get("over_under"):
                ou_reg_obj = max(4.2, float(eo["over_under"]) - 0.22)
                tot_raw = lam_h + lam_a
                if tot_raw > 0:
                    fac = (0.72 * tot_raw + 0.28 * ou_reg_obj) / tot_raw
                    lam_h *= fac
                    lam_a *= fac

        lam_h = float(np.clip(lam_h, 1.4, 4.6))
        lam_a = float(np.clip(lam_a, 1.4, 4.6))
        mat = construir_matriz_nhl(lam_h, lam_a)
        fatiga_txt = f"{at}: {'B2B' if a_b2b else 'OK'} / {ht}: {'B2B' if h_b2b else 'OK'}"

        # Guardar matriz completa para la "Vista Espejo de Draftea"
        vistas_partido[etiq] = {
            "home": ht, "away": at, "lam_h": lam_h, "lam_a": lam_a,
            "mat": mat, "fatiga": fatiga_txt, "st_h": st_h, "st_a": st_a,
            "eo": eo, "juego": j,
        }

        def agregar_pick(mercado, sel_txt, linea_num, prob_val, momio_ref, ref_txt, dist_tipo,
                         es_home=True, direccion="", step_edit=1.0, bono=0.0, eq_obj="", opcion_eval=""):
            p_pct = round(float(np.clip(prob_val * 100.0, 4.0, 95.0)), 1)
            picks_all.append({
                "Mercado": mercado,
                "Seleccion": sel_txt,
                "Partido": f"{at} @ {ht}",
                "Partido_Filtro": etiq,
                "Terminado": j["terminado"],
                "Prob_IA_%": p_pct,
                "Momio_Ref_Dec": round(float(momio_ref), 2),
                "Fuente_Ref": fuente_ln if mercado in ("Money Line", "Goles totales") else "Modelo IA NHL",
                "Referencia": ref_txt,
                "Fatiga": fatiga_txt,
                "Score_IA": round(p_pct + bono, 1),
                "_lam_h": lam_h, "_lam_a": lam_a, "_dist_tipo": dist_tipo,
                "_es_home": es_home, "_dir": direccion, "_linea_num": float(linea_num),
                "_step_edit": float(step_edit), "_game_key": gkey,
                "_home": ht, "_away": at, "_eq_obj": eq_obj, "_opcion_eval": opcion_eval,
                "_hs": j["home_score"], "_as": j["away_score"], "_went_ot": j["went_ot"],
            })

        # 1. MONEY LINE (Tiempo completo)
        if mat["p_ml_home"] >= mat["p_ml_away"]:
            ml_dec = americano_a_dec(eo.get("home_ml") if eo else None) or estimar_momio_draftea(mat["p_ml_home"] * 100)
            if mat["p_ml_home"] * 100 >= (54.0 if es_normal else 58.0):
                agregar_pick(
                    "Money Line", f"{ht} ML (Gana partido)", 0.0, mat["p_ml_home"], ml_dec,
                    f"{ht} {st_h['racha']} · Proy: {mat['exp_h_fin']:.1f}-{mat['exp_a_fin']:.1f}",
                    "ml", es_home=True, bono=3.0, eq_obj=ht
                )
        else:
            ml_dec = americano_a_dec(eo.get("away_ml") if eo else None) or estimar_momio_draftea(mat["p_ml_away"] * 100)
            if mat["p_ml_away"] * 100 >= (54.0 if es_normal else 58.0):
                agregar_pick(
                    "Money Line", f"{at} ML (Gana partido)", 0.0, mat["p_ml_away"], ml_dec,
                    f"{at} {st_a['racha']} · Proy: {mat['exp_a_fin']:.1f}-{mat['exp_h_fin']:.1f}",
                    "ml", es_home=False, bono=3.0, eq_obj=at
                )

        # 2. 1x2 (No incluye TE ni penales)
        if mat["p_reg_home"] >= mat["p_reg_away"]:
            p_1x2, eq_1x2, op_1x2 = mat["p_reg_home"], ht, "HOME"
        else:
            p_1x2, eq_1x2, op_1x2 = mat["p_reg_away"], at, "AWAY"
        if p_1x2 * 100 >= (45.0 if es_normal else 52.0):
            agregar_pick(
                "1x2 (Sin TE)", f"{eq_1x2} gana en 60 min", 0.0, p_1x2, estimar_momio_draftea(p_1x2 * 100),
                f"Empate 60m: {mat['p_reg_tie']*100:.1f}% · Proy reg: {lam_a:.1f}-{lam_h:.1f}",
                "1x2", es_home=(op_1x2 == "HOME"), bono=1.0, eq_obj=eq_1x2, opcion_eval=op_1x2
            )

        # 3. SPREAD (Líneas exactas de Draftea: ±1.5 y ±2.5)
        if es_normal:
            cands_sp = [
                (ht, True, -1.5, prob_spread(mat, True, -1.5)),
                (ht, True, +1.5, prob_spread(mat, True, +1.5)),
                (at, False, -1.5, prob_spread(mat, False, -1.5)),
                (at, False, +1.5, prob_spread(mat, False, +1.5)),
            ]
            # Balancea no irse siempre al +1.5 súper bajo si el -1.5 tiene buena prob
            eq_sp, es_h_sp, ln_sp, p_sp = max(cands_sp, key=lambda x: x[3] - (0.06 if x[2] > 0 else 0.0))
        else:
            cands_sp = [
                (ht, True, +1.5, prob_spread(mat, True, +1.5)),
                (at, False, +1.5, prob_spread(mat, False, +1.5)),
                (ht, True, +2.5, prob_spread(mat, True, +2.5)),
                (at, False, +2.5, prob_spread(mat, False, +2.5)),
            ]
            eq_sp, es_h_sp, ln_sp, p_sp = max(cands_sp, key=lambda x: x[3] - (0.09 if x[2] == 2.5 else 0.0))

        if p_sp * 100 >= (54.0 if es_normal else 68.0):
            agregar_pick(
                "Spread", f"{eq_sp} {fmt_signed(ln_sp)}", ln_sp, p_sp, estimar_momio_draftea(p_sp * 100),
                f"Proy final: {at} {mat['exp_a_fin']:.1f} - {mat['exp_h_fin']:.1f} {ht}",
                "spread", es_home=es_h_sp, step_edit=1.0, bono=2.0, eq_obj=eq_sp
            )

        # 4. GOLES TOTALES ↑/↓ (Líneas exactas Draftea: 5.5, 6.5, 7.5)
        if es_normal:
            ln_tot = 6.5 if mat["exp_tot_fin"] >= 6.1 else 5.5
            p_ov = prob_over_dist(mat["dist_tot"], "Over", ln_tot)
            p_un = prob_over_dist(mat["dist_tot"], "Under", ln_tot)
            dir_t, p_tot = ("Over", p_ov) if p_ov >= p_un else ("Under", p_un)
        else:
            p_o55 = prob_over_dist(mat["dist_tot"], "Over", 5.5)
            p_u75 = prob_over_dist(mat["dist_tot"], "Under", 7.5)
            dir_t, ln_tot, p_tot = ("Over", 5.5, p_o55) if p_o55 >= p_u75 else ("Under", 7.5, p_u75)

        if p_tot * 100 >= (54.0 if es_normal else 64.0):
            flecha = "↑" if dir_t == "Over" else "↓"
            agregar_pick(
                "Goles totales", f"{flecha} {ln_tot} goles ({dir_t})", ln_tot, p_tot,
                estimar_momio_draftea(p_tot * 100),
                f"Total proyectado: {mat['exp_tot_fin']:.2f} goles",
                "total", direccion=dir_t, step_edit=1.0, bono=1.5
            )

        # 5. AMBOS EQUIPOS ANOTAN (No incluye TE ni penales)
        # En Normal se filtra si paga demasiado bajo (ej. 1.05x); en Ratonero entra como base segura
        if mat["p_btts_si"] * 100 >= 84.0:
            bono_btts = -8.0 if es_normal else 1.5  # En modo Normal prioriza mejores pagos
            agregar_pick(
                "Ambos anotan (Sin TE)", "Ambos anotan: SÍ (60 min)", 0.0, mat["p_btts_si"],
                estimar_momio_draftea(mat["p_btts_si"] * 100, margen=1.04),
                f"Proy reg: {at} {lam_a:.2f} / {ht} {lam_h:.2f}",
                "btts", bono=bono_btts, opcion_eval="SI"
            )

        # 6 y 7. TOTAL DE GOLES POR EQUIPO (1.5, 2.5, 3.5, 4.5)
        for eq_t, es_h_t, dist_t, exp_t in [
            (ht, True, mat["dist_h_fin"], mat["exp_h_fin"]),
            (at, False, mat["dist_a_fin"], mat["exp_a_fin"]),
        ]:
            if es_normal:
                ln_eq = 3.5 if exp_t >= 3.25 else 2.5
                p_ov_e = prob_over_dist(dist_t, "Over", ln_eq)
                p_un_e = prob_over_dist(dist_t, "Under", ln_eq)
                dir_e, p_eq = ("Over", p_ov_e) if p_ov_e >= p_un_e else ("Under", p_un_e)
            else:
                # Ratonero: Over 1.5 / 2.5 en ataques fuertes o Under 3.5 / 4.5 en ataques flojos
                cands_e = [
                    ("Over", 1.5, prob_over_dist(dist_t, "Over", 1.5)),
                    ("Over", 2.5, prob_over_dist(dist_t, "Over", 2.5)),
                    ("Under", 3.5, prob_over_dist(dist_t, "Under", 3.5)),
                    ("Under", 4.5, prob_over_dist(dist_t, "Under", 4.5)),
                ]
                # Preferir rangos reales entre 64% y 83% (ni muy volátil ni momio 1.05x)
                dir_e, ln_eq, p_eq = max(cands_e, key=lambda x: x[2] - (0.14 if x[2] > 0.85 else 0.0))

            if p_eq * 100 >= (55.0 if es_normal else 65.0):
                fl = "↑" if dir_e == "Over" else "↓"
                agregar_pick(
                    "Total goles equipo", f"{eq_t} {fl} {ln_eq} goles ({dir_e})", ln_eq, p_eq,
                    estimar_momio_draftea(p_eq * 100),
                    f"{eq_t} proyecta {exp_t:.2f} goles",
                    "team_total", es_home=es_h_t, direccion=dir_e, step_edit=1.0, bono=2.0, eq_obj=eq_t
                )

        # 8. ¿HABRÁ TIEMPO EXTRA? (SÍ / NO)
        p_no_ot = mat["p_ot_no"]
        if p_no_ot * 100 >= 73.0:
            bono_ot = 0.5 if es_normal else 2.5
            agregar_pick(
                "¿Habrá tiempo extra?", "Tiempo Extra: NO", 0.0, p_no_ot,
                estimar_momio_draftea(p_no_ot * 100, margen=1.04),
                f"Prob. de ir a TE: {mat['p_ot_si']*100:.1f}%",
                "ot", bono=bono_ot, opcion_eval="NO"
            )

    df_out = pd.DataFrame(picks_all)
    if not df_out.empty:
        # Calificación automática exacta (distinguiendo 60 min vs Tiempo Completo)
        reales, estados = [], []
        for _, r in df_out.iterrows():
            if not r["Terminado"] or r["_hs"] is None or r["_as"] is None:
                reales.append("-")
                estados.append("⏳ Pendiente")
                continue

            hs, as_ = int(r["_hs"]), int(r["_as"])
            went_ot = bool(r["_went_ot"])
            ht, at = r["_home"], r["_away"]
            reg_h = min(hs, as_) if went_ot else hs
            reg_a = min(hs, as_) if went_ot else as_
            suf = " (OT/SO)" if went_ot else ""
            marc_txt = f"{at} {as_} - {hs} {ht}{suf}"

            m = r["Mercado"]
            if m == "Money Line":
                reales.append(marc_txt)
                gan = ht if hs > as_ else at
                estados.append("✅ GANADA" if gan == r["_eq_obj"] else "❌ PERDIDA")
            elif m == "1x2 (Sin TE)":
                reales.append(f"60m: {at} {reg_a}-{reg_h} {ht}")
                res_60 = "HOME" if reg_h > reg_a else ("AWAY" if reg_a > reg_h else "TIE")
                estados.append("✅ GANADA" if res_60 == r["_opcion_eval"] else "❌ PERDIDA")
            elif m == "Spread":
                diff_eq = (hs - as_) if r["_es_home"] else (as_ - hs)
                reales.append(f"{marc_txt} ({r['_eq_obj']} {diff_eq:+d})")
                estados.append("✅ GANADA" if (diff_eq + float(r["_linea_num"])) > 0 else "❌ PERDIDA")
            elif m == "Goles totales":
                tot = hs + as_
                reales.append(f"{tot} goles ({marc_txt})")
                ok = (tot > r["_linea_num"]) if r["_dir"] == "Over" else (tot < r["_linea_num"])
                estados.append("✅ GANADA" if ok else "❌ PERDIDA")
            elif m == "Ambos anotan (Sin TE)":
                reales.append(f"60m: {at} {reg_a}-{reg_h} {ht}")
                btts_real = (reg_h >= 1 and reg_a >= 1)
                ok = btts_real if r["_opcion_eval"] == "SI" else (not btts_real)
                estados.append("✅ GANADA" if ok else "❌ PERDIDA")
            elif m == "Total goles equipo":
                g_eq = hs if r["_es_home"] else as_
                reales.append(f"{r['_eq_obj']} anotó {g_eq} ({marc_txt})")
                ok = (g_eq > r["_linea_num"]) if r["_dir"] == "Over" else (g_eq < r["_linea_num"])
                estados.append("✅ GANADA" if ok else "❌ PERDIDA")
            elif m == "¿Habrá tiempo extra?":
                reales.append("Sí hubo TE/SO" if went_ot else f"Terminó en 60m ({marc_txt})")
                ok = went_ot if r["_opcion_eval"] == "SI" else (not went_ot)
                estados.append("✅ GANADA" if ok else "❌ PERDIDA")
            else:
                reales.append(marc_txt)
                estados.append("⏳ Pendiente")

        df_out["Dato_Real"] = reales
        df_out["Resultado"] = estados
        df_out = df_out.sort_values(["Score_IA", "Prob_IA_%"], ascending=[False, False]).reset_index(drop=True)

    return df_out, juegos_dia, vistas_partido, espn_cnt, fuente_cal, diag_err


def armar_parlay_draftea(df, num_patas, evitar_mismo_partido, diversificar):
    if df.empty:
        return pd.DataFrame()
    pool = df.sort_values(["Score_IA", "Prob_IA_%"], ascending=[False, False]).copy()

    elegidas = []
    juegos_usados = set()
    mercados_cnt = {}
    usados_en_juego = {}  # game_key -> set de mercados

    for pasadas in (1, 2):
        for _, row in pool.iterrows():
            if len(elegidas) == num_patas:
                break
            gk = row["_game_key"]
            mk = row["Mercado"]
            if evitar_mismo_partido and gk in juegos_usados:
                continue
            # Evitar repetir mercado o contradicciones dentro del mismo partido
            us_g = usados_en_juego.get(gk, set())
            if mk in us_g:
                continue
            if mk in ("Money Line", "1x2 (Sin TE)", "Spread") and any(x in us_g for x in ("Money Line", "1x2 (Sin TE)", "Spread")):
                continue
            if pasadas == 1 and diversificar and mercados_cnt.get(mk, 0) >= 1:
                continue

            elegidas.append(row)
            juegos_usados.add(gk)
            usados_en_juego.setdefault(gk, set()).add(mk)
            mercados_cnt[mk] = mercados_cnt.get(mk, 0) + 1

    return pd.DataFrame(elegidas)


# --- INTERFAZ WEB ---
st.title("IA NHL · Mercados Exactos de Draftea")

hoy_mx = (datetime.utcnow() - timedelta(hours=6)).date()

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
        "Estilo de líneas",
        ["Normal de Casa (Estándar)", "Ratonero Realista (Más seguro)"],
        index=0,
    )

df_raw, juegos_dia, vistas_partido, espn_cnt, fuente_cal, diag_err = generar_modelo_nhl_draftea(fecha_str, perfil_lineas)

if not juegos_dia:
    st.warning(f"No hay partidos de NHL programados para el **{fecha_str}**.")
    if diag_err:
        st.caption(f"Diagnóstico: `{diag_err}`")
    if st.button("Reintentar conexión"):
        st.cache_data.clear()
        st.rerun()
    st.stop()

hay_pendientes = (not df_raw.empty) and bool((~df_raw["Terminado"]).any())

with st.sidebar:
    st.divider()
    st.header("Seleccionar Partido")
    ocultar_fin = st.checkbox("Ocultar juegos ya finalizados", value=(not es_fecha_pasada) and hay_pendientes)
    df_menu = df_raw[~df_raw["Terminado"]] if (not df_raw.empty and ocultar_fin) else df_raw
    if df_menu.empty:
        df_menu = df_raw

    lista_p = sorted(df_menu["Partido_Filtro"].unique().tolist()) if not df_menu.empty else []
    partido_sel = st.selectbox("Enfoque de análisis", ["Todos los partidos del día"] + lista_p, index=0)
    es_un_partido = (partido_sel != "Todos los partidos del día")

    st.divider()
    st.header("Mercados Draftea (7 grupos)")
    mercados_sel = st.multiselect("Incluir en el Parlay IA:", MERCADOS_DRAFTEA, default=MERCADOS_DRAFTEA)

    st.divider()
    st.header("Configurar Parlay IA")
    num_patas = st.slider("Número de patas", 2, 6, 3)
    diversificar = st.checkbox("Variar mercados en el parlay", value=True)
    evitar_mismo_juego = False if es_un_partido else st.checkbox("Evitar repetir partido (ideal Draftea)", value=True)

    st.divider()
    st.header("Calculadora Draftea")
    formato_momio = st.radio("Formato de momios", ["Decimal (x)", "Americano (+/-)"], index=0)
    monto_apuesta = st.number_input("Monto a jugar ($ MXN)", min_value=10, value=100, step=50)

    st.divider()
    if st.button("Refrescar Marcadores y Momios"):
        st.cache_data.clear()
        st.rerun()

df_trabajo = df_raw[~df_raw["Terminado"]].copy() if ocultar_fin else df_raw.copy()
if df_trabajo.empty:
    df_trabajo = df_raw.copy()
if es_un_partido:
    df_trabajo = df_trabajo[df_trabajo["Partido_Filtro"] == partido_sel].copy()
df_picks = df_trabajo[df_trabajo["Mercado"].isin(mercados_sel)].copy()

badge_espn = f" · Momios ESPN en vivo: {espn_cnt} juego(s)" if espn_cnt > 0 else ""
st.caption(f"Fecha: **{fecha_str}** · Partidos NHL: **{len(juegos_dia)}** · Fuente: **{fuente_cal}**{badge_espn}")

if df_picks.empty:
    st.warning("No quedaron picks con los mercados seleccionados.")
    st.stop()

# --- SECCIÓN 1: PARLAY AUTOMÁTICO DRAFTEA ---
hay_pend_p = bool((df_picks["Resultado"] == "⏳ Pendiente").any())
st.subheader(
    f"Parlay Recomendado por la IA · Draftea NHL ({fecha_str})"
    if hay_pend_p else f"Auditoría del Parlay IA · NHL ({fecha_str})"
)
if hay_pend_p:
    st.caption("Si en **Draftea** ves otra línea (ej. 6.5 en vez de 5.5) u otro multiplicador (`x`), cámbialo en las cajitas y la IA recalcula tu probabilidad real y +EV al instante.")

parlay_ia = armar_parlay_draftea(df_picks, num_patas, evitar_mismo_juego, diversificar)

prob_conjunta = 1.0
cuota_parlay = 1.0
ganadas_p, perdidas_p, pendientes_p = 0, 0, 0

for idx, (_, r) in enumerate(parlay_ia.iterrows()):
    res_pata = r["Resultado"]
    es_pend = res_pata.startswith("⏳")
    dec_default = float(r["Momio_Ref_Dec"])

    c1, c2, c3, c4 = st.columns([3.0, 1.5, 1.5, 1.8])

    with c2:
        if es_pend and r["_dist_tipo"] in ("spread", "total", "team_total"):
            lbl_ln = (
                f"Spread ({r['_eq_obj']})" if r["_dist_tipo"] == "spread"
                else (f"{r['_dir']} Goles" if r["_dist_tipo"] == "total" else f"{r['_eq_obj']} {r['_dir']}")
            )
            ln_edit = st.number_input(
                lbl_ln, value=float(r["_linea_num"]), step=float(r["_step_edit"]),
                format="%.1f", key=f"dr_ln_{fecha_str}_{perfil_lineas}_{idx}_{r['Partido']}_{r['Mercado']}"
            )
            prob_actual = recalcular_prob_draftea(r, ln_edit)
            if r["_dist_tipo"] == "spread":
                sel_mostrar = f"{r['_eq_obj']} {fmt_signed(ln_edit)}"
            elif r["_dist_tipo"] == "total":
                fl = "↑" if r["_dir"] == "Over" else "↓"
                sel_mostrar = f"{fl} {ln_edit:.1f} goles ({r['_dir']})"
            else:
                fl = "↑" if r["_dir"] == "Over" else "↓"
                sel_mostrar = f"{r['_eq_obj']} {fl} {ln_edit:.1f} goles ({r['_dir']})"
        else:
            prob_actual = float(r["Prob_IA_%"])
            sel_mostrar = r["Seleccion"]
        st.metric("Prob. IA", f"{prob_actual:.1f}%")

    with c1:
        st.markdown(f"**{idx + 1}. `{r['Mercado']}` · {sel_mostrar}**")
        st.caption(f"{r['Partido']} · {r['Referencia']} · {r['Fatiga']} · Fuente: {r['Fuente_Ref']}")

    with c3:
        if formato_momio == "Decimal (x)":
            cuota_dec = st.number_input(
                "Momio Draftea (x)", min_value=1.01, max_value=25.0, value=dec_default,
                step=0.01, format="%.2f",
                key=f"dr_dec_{fecha_str}_{perfil_lineas}_{idx}_{r['Partido']}_{r['Mercado']}"
            )
        else:
            m_us = st.number_input(
                "Momio casa", value=int(dec_a_americano(dec_default)), step=10,
                key=f"dr_us_{fecha_str}_{perfil_lineas}_{idx}_{r['Partido']}_{r['Mercado']}"
            )
            cuota_dec = americano_a_dec(m_us) or dec_default

    with c4:
        prob_ia = prob_actual / 100.0
        if es_pend:
            ev_ind = ((prob_ia * cuota_dec) - 1) * 100
            st.metric("Valor (+EV)", f"{ev_ind:+.1f}%", delta="BUEN VALOR" if ev_ind >= 0 else "CARA", delta_color="normal" if ev_ind >= 0 else "inverse")
        else:
            col_d = "normal" if "GANADA" in res_pata else "inverse"
            st.metric("Resultado Real", r["Dato_Real"], delta=res_pata, delta_color=col_d)

    prob_conjunta *= prob_ia
    cuota_parlay *= cuota_dec
    if "GANADA" in res_pata:
        ganadas_p += 1
    elif "PERDIDA" in res_pata:
        perdidas_p += 1
    else:
        pendientes_p += 1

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
    m3.metric("Cobro Real Simulado", f"${cobro_est:,.2f} MXN", delta=f"+${cobro_est - monto_apuesta:,.2f} MXN", delta_color="normal")
    m4.metric("Estado Ticket", "✅ PARLAY GANADO", delta=f"{ganadas_p}/{len(parlay_ia)} acertadas", delta_color="normal")
else:
    m3.metric("Cobro Estimado", f"${cobro_est:,.2f} MXN", delta=f"Ganancia: +${cobro_est - monto_apuesta:,.2f}", delta_color="off")
    if ganadas_p > 0:
        m4.metric("Estado Ticket", "⏳ VIVO", delta=f"{ganadas_p} ganada(s), {pendientes_p} pendiente(s)", delta_color="off")
    else:
        umbral = 0.25 if perfil_lineas.startswith("Normal") else 0.38
        m4.metric("Veredicto IA", "JUGAR" if (prob_conjunta >= umbral and ev_total >= -3.0) else "REVISAR MOMIOS", delta=f"EV: {ev_total:+.1f}%")

# --- SECCIÓN 2: VISTA ESPEJO DE DRAFTEA POR PARTIDO ---
st.divider()
st.subheader("Vista Completa de Draftea por Partido (8 Mercados)")

juegos_disponibles_vista = list(vistas_partido.keys())
idx_v = juegos_disponibles_vista.index(partido_sel) if partido_sel in juegos_disponibles_vista else 0
juego_vista_sel = st.selectbox("Elige un partido para ver todos sus momios justos de Draftea:", juegos_disponibles_vista, index=idx_v)

if juego_vista_sel in vistas_partido:
    vp = vistas_partido[juego_vista_sel]
    ht, at, mat = vp["home"], vp["away"], vp["mat"]
    st.caption(
        f"**{NHL_TEAMS_FULL.get(at, at)} ({at}) @ {NHL_TEAMS_FULL.get(ht, ht)} ({ht})** · "
        f"Proyección final IA: **{at} {mat['exp_a_fin']:.2f} - {mat['exp_h_fin']:.2f} {ht}** "
        f"(Total: **{mat['exp_tot_fin']:.2f}**) · Fatiga: **{vp['fatiga']}**"
    )

    def fila_dr(seccion, opcion, prob):
        p = round(prob * 100.0, 1)
        cuota_justa = round(100.0 / max(1.0, p), 2)
        return {"Sección Draftea": seccion, "Opción": opcion, "Prob. IA (%)": p, "Momio Mínimo +EV (x)": f"{cuota_justa:.2f}x"}

    filas_espejo = [
        fila_dr("1. Money Line (T. Completo)", f"{at} ML", mat["p_ml_away"]),
        fila_dr("1. Money Line (T. Completo)", f"{ht} ML", mat["p_ml_home"]),
        fila_dr("2. 1x2 (Sin TE ni penales)", f"{at} (60 min)", mat["p_reg_away"]),
        fila_dr("2. 1x2 (Sin TE ni penales)", "Empate (60 min)", mat["p_reg_tie"]),
        fila_dr("2. 1x2 (Sin TE ni penales)", f"{ht} (60 min)", mat["p_reg_home"]),
        fila_dr("3. Spread", f"{at} +1.5  /  {ht} -1.5", prob_spread(mat, False, +1.5)),
        fila_dr("3. Spread", f"{ht} +1.5  /  {at} -1.5", prob_spread(mat, True, +1.5)),
        fila_dr("3. Spread", f"{at} +2.5", prob_spread(mat, False, +2.5)),
        fila_dr("3. Spread", f"{ht} +2.5", prob_spread(mat, True, +2.5)),
        fila_dr("4. Goles totales ↑/↓", "↑ 5.5  /  ↓ 5.5", prob_over_dist(mat["dist_tot"], "Over", 5.5)),
        fila_dr("4. Goles totales ↑/↓", "↑ 6.5  /  ↓ 6.5", prob_over_dist(mat["dist_tot"], "Over", 6.5)),
        fila_dr("4. Goles totales ↑/↓", "↓ 7.5 (Under)", prob_over_dist(mat["dist_tot"], "Under", 7.5)),
        fila_dr("5. Ambos equipos anotan (Sin TE)", "SÍ", mat["p_btts_si"]),
        fila_dr("5. Ambos equipos anotan (Sin TE)", "NO", mat["p_btts_no"]),
        fila_dr(f"6. Total goles {ht} ↑/↓", f"{ht} ↑ 2.5", prob_over_dist(mat["dist_h_fin"], "Over", 2.5)),
        fila_dr(f"6. Total goles {ht} ↑/↓", f"{ht} ↑ 3.5", prob_over_dist(mat["dist_h_fin"], "Over", 3.5)),
        fila_dr(f"7. Total goles {at} ↑/↓", f"{at} ↑ 2.5", prob_over_dist(mat["dist_a_fin"], "Over", 2.5)),
        fila_dr(f"7. Total goles {at} ↑/↓", f"{at} ↑ 3.5", prob_over_dist(mat["dist_a_fin"], "Over", 3.5)),
        fila_dr("8. ¿Habrá tiempo extra?", "SÍ (Va a TE)", mat["p_ot_si"]),
        fila_dr("8. ¿Habrá tiempo extra?", "NO (Termina en 60m)", mat["p_ot_no"]),
    ]
    st.dataframe(pd.DataFrame(filas_espejo), use_container_width=True, hide_index=True)
    st.caption("*Tip rápido:* Si en Draftea ves un multiplicador **mayor** al de la columna `Momio Mínimo +EV (x)`, esa jugada tiene ventaja matemática a tu favor.")

# --- SECCIÓN 3: AUDITORÍA Y TABLAS ---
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

st.divider()
with st.expander(f"Ver todos los picks generados hoy ({len(df_picks)})"):
    cols_v = ["Mercado", "Seleccion", "Partido", "Prob_IA_%", "Momio_Ref_Dec", "Dato_Real", "Resultado", "Referencia", "Fatiga"]
    st.dataframe(df_picks[cols_v], use_container_width=True, hide_index=True)
