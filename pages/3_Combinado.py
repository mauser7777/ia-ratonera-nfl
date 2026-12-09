import warnings
warnings.filterwarnings("ignore")

from datetime import datetime, timedelta
import requests
import streamlit as st
import pandas as pd
import numpy as np
import nflreadpy as nfl
import lightgbm as lgb
from scipy.stats import poisson, norm

st.set_page_config(page_title="Parlay Combinado · NHL + NFL", layout="wide")

BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://www.nhl.com/",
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


def norm_nfl_team(abbr):
    a = str(abbr or "").upper().strip()
    mapa = {"LAR": "LA", "WSH": "WAS", "JAC": "JAX", "OAK": "LV", "STL": "LA", "SD": "LAC"}
    return mapa.get(a, a)


def http_get_json(url, params=None, timeout=12):
    r = requests.get(url, params=params, headers=BROWSER_HEADERS, timeout=timeout)
    r.raise_for_status()
    return r.json()


def americano_a_dec(us):
    if us is None or pd.isna(us) or us == 0:
        return None
    us = float(us)
    return (100.0 / abs(us)) + 1.0 if us < 0 else (us / 100.0) + 1.0


def dec_a_americano(dec):
    if dec <= 1.01:
        return -10000
    return int(round((dec - 1) * 100)) if dec >= 2.0 else int(round(-100 / (dec - 1)))


def estimar_momio(prob_pct, margen=1.05):
    prob_vig = min(0.95, max(0.08, (prob_pct / 100.0) * margen))
    return max(1.04, round(1.0 / prob_vig, 2))


def fmt_signed(val):
    return f"{val:+.1f}"


# ==========================================================
# MOTOR NHL (HOY + MAÑANA · 8 MERCADOS DRAFTEA)
# ==========================================================
def construir_matriz_nhl(lam_h_reg, lam_a_reg):
    max_g = 12
    g = np.arange(max_g + 1)
    mat_reg = np.outer(poisson.pmf(g, max(0.6, lam_h_reg)), poisson.pmf(g, max(0.6, lam_a_reg)))
    for k in range(max_g + 1):
        mat_reg[k, k] *= 1.46
    mat_reg = mat_reg / mat_reg.sum()

    p_reg_home = float(np.sum(np.tril(mat_reg, k=-1)))
    p_reg_away = float(np.sum(np.triu(mat_reg, k=1)))
    p_reg_tie = float(np.trace(mat_reg))
    p_btts_si = float(np.sum(mat_reg[1:, 1:]))

    p_ot_home = float(np.clip(0.515 + 0.04 * (lam_h_reg - lam_a_reg), 0.44, 0.59))
    p_ml_home = p_reg_home + p_reg_tie * p_ot_home

    dist_diff_h, dist_tot, dist_h, dist_a = {}, {}, {}, {}
    for h in range(max_g + 1):
        for a in range(max_g + 1):
            p = float(mat_reg[h, a])
            if h != a:
                dist_diff_h[h - a] = dist_diff_h.get(h - a, 0.0) + p
                dist_tot[h + a] = dist_tot.get(h + a, 0.0) + p
                dist_h[h] = dist_h.get(h, 0.0) + p
                dist_a[a] = dist_a.get(a, 0.0) + p
            else:
                ph_ot, pa_ot = p * p_ot_home, p * (1.0 - p_ot_home)
                dist_diff_h[1] = dist_diff_h.get(1, 0.0) + ph_ot
                dist_diff_h[-1] = dist_diff_h.get(-1, 0.0) + pa_ot
                dist_tot[h + a + 1] = dist_tot.get(h + a + 1, 0.0) + p
                dist_h[h + 1] = dist_h.get(h + 1, 0.0) + ph_ot
                dist_h[h] = dist_h.get(h, 0.0) + pa_ot
                dist_a[a] = dist_a.get(a, 0.0) + ph_ot
                dist_a[a + 1] = dist_a.get(a + 1, 0.0) + pa_ot

    return {
        "p_ml_home": p_ml_home, "p_ml_away": 1.0 - p_ml_home,
        "p_reg_home": p_reg_home, "p_reg_away": p_reg_away, "p_reg_tie": p_reg_tie,
        "p_btts_si": p_btts_si, "p_ot_no": 1.0 - p_reg_tie,
        "dist_diff_h": dist_diff_h, "dist_tot": dist_tot,
        "dist_h": dist_h, "dist_a": dist_a,
        "exp_h": sum(k * v for k, v in dist_h.items()),
        "exp_a": sum(k * v for k, v in dist_a.items()),
        "exp_tot": sum(k * v for k, v in dist_tot.items()),
    }


def prob_spread_nhl(mat, es_home, linea):
    p = sum(prob for d, prob in mat["dist_diff_h"].items() if ((d if es_home else -d) + float(linea)) > 0)
    return float(np.clip(p, 0.03, 0.96))


def prob_ou_dict(d, direccion, linea):
    p = sum(prob for g, prob in d.items() if (g > linea if direccion == "Over" else g < linea))
    return float(np.clip(p, 0.03, 0.96))


@st.cache_data(ttl=900, show_spinner=False)
def _partidos_nhl_fecha(fecha_str):
    try:
        data = http_get_json(f"https://api-web.nhle.com/v1/score/{fecha_str}")
        salida = []
        for g in data.get("games", []):
            ht = norm_nhl_team((g.get("homeTeam") or {}).get("abbrev"))
            at = norm_nhl_team((g.get("awayTeam") or {}).get("abbrev"))
            if not ht or not at:
                continue
            st_g = str(g.get("gameState", "FUT")).upper()
            salida.append({
                "home": ht, "away": at, "fecha": fecha_str,
                "disponible": st_g in ("FUT", "PRE"),
                "state": st_g,
            })
        if salida:
            return salida
    except Exception:
        pass

    try:
        data = http_get_json(
            "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/scoreboard",
            params={"dates": fecha_str.replace("-", "")},
        )
        salida = []
        for ev in data.get("events", []):
            comp = (ev.get("competitions") or [{}])[0]
            ht, at = "", ""
            for c in comp.get("competitors") or []:
                ab = norm_nhl_team((c.get("team") or {}).get("abbreviation", ""))
                if c.get("homeAway") == "home": ht = ab
                elif c.get("homeAway") == "away": at = ab
            if not ht or not at:
                continue
            st_espn = str(((ev.get("status") or {}).get("type") or {}).get("state", "pre")).lower()
            salida.append({
                "home": ht, "away": at, "fecha": fecha_str,
                "disponible": (st_espn == "pre"),
                "state": "FUT" if st_espn == "pre" else st_espn.upper(),
            })
        return salida
    except Exception:
        return []


def _extraer_entries_espn(nodo, salida):
    if isinstance(nodo, dict):
        if "standings" in nodo and isinstance(nodo["standings"], dict):
            salida.extend(nodo["standings"].get("entries", []))
        for ch in nodo.get("children", []):
            _extraer_entries_espn(ch, salida)


@st.cache_data(ttl=3600, show_spinner=False)
def _standings_nhl_now():
    try:
        data = http_get_json("https://api-web.nhle.com/v1/standings/now").get("standings", [])
        eqs = {}
        for row in data:
            ab = norm_nhl_team(row.get("teamAbbrev"))
            if not ab:
                continue
            gp = max(1, int(row.get("gamesPlayed", 1) or 1))
            gf, ga = float(row.get("goalFor", 0) or 0), float(row.get("goalAgainst", 0) or 0)
            l10_gp = max(1, int(row.get("l10Wins", 5) or 0) + int(row.get("l10Losses", 5) or 0) + int(row.get("l10OtLosses", 0) or 0))
            eqs[ab] = {
                "gf_pg": gf / gp, "ga_pg": ga / gp,
                "l10_gf_pg": float(row.get("l10GoalsFor", gf / gp * l10_gp) or 0) / l10_gp,
                "l10_ga_pg": float(row.get("l10GoalsAgainst", ga / gp * l10_gp) or 0) / l10_gp,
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
            eqs[ab] = {"gf_pg": gf / gp, "ga_pg": ga / gp, "l10_gf_pg": gf / gp, "l10_ga_pg": ga / gp}
        return eqs
    except Exception:
        return {}


@st.cache_data(ttl=1200, show_spinner=False)
def _espn_odds_nhl(fecha_str):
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
            odds_list = comp.get("odds") or []
            if not ht or not at or not odds_list:
                continue
            od = odds_list[0] or {}
            momios[(at, ht)] = {
                "home_ml": (od.get("homeTeamOdds") or {}).get("moneyLine"),
                "away_ml": (od.get("awayTeamOdds") or {}).get("moneyLine"),
                "over_under": float(od["overUnder"]) if od.get("overUnder") is not None else None,
            }
    except Exception:
        pass
    return momios


@st.cache_data(ttl=1200, show_spinner="Cargando cartelera NHL (Hoy + Mañana)...")
def generar_picks_nhl_multidia(perfil_lineas, solo_por_empezar=True):
    es_normal = (perfil_lineas == "Normal de Casa (Estándar)")
    hoy_dt = (datetime.utcnow() - timedelta(hours=6)).date()
    ayer_str = (hoy_dt - timedelta(days=1)).strftime("%Y-%m-%d")
    hoy_str = hoy_dt.strftime("%Y-%m-%d")
    manana_str = (hoy_dt + timedelta(days=1)).strftime("%Y-%m-%d")

    j_ayer = _partidos_nhl_fecha(ayer_str)
    j_hoy = _partidos_nhl_fecha(hoy_str)
    j_manana = _partidos_nhl_fecha(manana_str)

    b2b_hoy = {x["home"] for x in j_ayer} | {x["away"] for x in j_ayer}
    b2b_manana = {x["home"] for x in j_hoy} | {x["away"] for x in j_hoy}

    standings = _standings_nhl_now()
    liga_gf = float(np.mean([v["gf_pg"] for v in standings.values()])) if standings else 3.05

    odds_map = {hoy_str: _espn_odds_nhl(hoy_str), manana_str: _espn_odds_nhl(manana_str)}
    filas = []

    for dia_lbl, lista_j, b2b_set in [("HOY", j_hoy, b2b_hoy), ("MAÑANA", j_manana, b2b_manana)]:
        for j in lista_j:
            if solo_por_empezar and not j["disponible"]:
                continue
            ht, at = j["home"], j["away"]
            st_h = standings.get(ht, {"gf_pg": 3.0, "ga_pg": 3.0, "l10_gf_pg": 3.0, "l10_ga_pg": 3.0})
            st_a = standings.get(at, {"gf_pg": 3.0, "ga_pg": 3.0, "l10_gf_pg": 3.0, "l10_ga_pg": 3.0})

            h_att = 0.60 * st_h["gf_pg"] + 0.40 * st_h["l10_gf_pg"]
            h_def = 0.60 * st_h["ga_pg"] + 0.40 * st_h["l10_ga_pg"]
            a_att = 0.60 * st_a["gf_pg"] + 0.40 * st_a["l10_gf_pg"]
            a_def = 0.60 * st_a["ga_pg"] + 0.40 * st_a["l10_ga_pg"]

            lam_h = (h_att * a_def) / max(2.2, liga_gf) * 1.04 * 0.962
            lam_a = (a_att * h_def) / max(2.2, liga_gf) * 0.965 * 0.962

            h_b2b, a_b2b = ht in b2b_set, at in b2b_set
            if h_b2b and not a_b2b:
                lam_h *= 0.95; lam_a *= 1.05
            elif a_b2b and not h_b2b:
                lam_a *= 0.94; lam_h *= 1.05

            eo = odds_map.get(j["fecha"], {}).get((at, ht))
            if eo and eo.get("over_under"):
                ou_reg = max(4.2, float(eo["over_under"]) - 0.22)
                tot_r = lam_h + lam_a
                if tot_r > 0:
                    fac = (0.72 * tot_r + 0.28 * ou_reg) / tot_r
                    lam_h *= fac; lam_a *= fac

            lam_h = float(np.clip(lam_h, 1.4, 4.6))
            lam_a = float(np.clip(lam_a, 1.4, 4.6))
            mat = construir_matriz_nhl(lam_h, lam_a)
            gkey = f"NHL_{j['fecha']}_{at}_{ht}"
            partido_txt = f"{at} @ {ht}"

            def add_nhl(mercado, sel, prob, momio, ref, bono=0.0):
                p_pct = round(float(np.clip(prob * 100.0, 5.0, 95.0)), 1)
                filas.append({
                    "Liga": "NHL", "Dia": dia_lbl, "Partido": partido_txt,
                    "Mercado": mercado, "Seleccion": sel,
                    "Prob_IA_%": p_pct, "Momio_Ref_Dec": round(float(momio), 2),
                    "Referencia": ref, "Score_IA": round(p_pct + bono, 1),
                    "_game_key": gkey,
                })

            # 1. Money Line
            if mat["p_ml_home"] >= mat["p_ml_away"]:
                m_dec = americano_a_dec(eo.get("home_ml") if eo else None) or estimar_momio(mat["p_ml_home"] * 100)
                if mat["p_ml_home"] * 100 >= (54.0 if es_normal else 58.0):
                    add_nhl("Money Line", f"{ht} ML", mat["p_ml_home"], m_dec, f"Proy: {at} {mat['exp_a']:.1f}-{mat['exp_h']:.1f} {ht}", 3.0)
            else:
                m_dec = americano_a_dec(eo.get("away_ml") if eo else None) or estimar_momio(mat["p_ml_away"] * 100)
                if mat["p_ml_away"] * 100 >= (54.0 if es_normal else 58.0):
                    add_nhl("Money Line", f"{at} ML", mat["p_ml_away"], m_dec, f"Proy: {at} {mat['exp_a']:.1f}-{mat['exp_h']:.1f} {ht}", 3.0)

            # 2. Spread (±1.5 / ±2.5)
            if es_normal:
                cands = [
                    (ht, True, -1.5, prob_spread_nhl(mat, True, -1.5)),
                    (ht, True, +1.5, prob_spread_nhl(mat, True, +1.5)),
                    (at, False, -1.5, prob_spread_nhl(mat, False, -1.5)),
                    (at, False, +1.5, prob_spread_nhl(mat, False, +1.5)),
                ]
                eq_s, _, ln_s, p_s = max(cands, key=lambda x: x[3] - (0.06 if x[2] > 0 else 0.0))
            else:
                cands = [
                    (ht, True, +1.5, prob_spread_nhl(mat, True, +1.5)),
                    (at, False, +1.5, prob_spread_nhl(mat, False, +1.5)),
                    (ht, True, +2.5, prob_spread_nhl(mat, True, +2.5)),
                    (at, False, +2.5, prob_spread_nhl(mat, False, +2.5)),
                ]
                eq_s, _, ln_s, p_s = max(cands, key=lambda x: x[3] - (0.09 if x[2] == 2.5 else 0.0))
            if p_s * 100 >= (54.0 if es_normal else 68.0):
                add_nhl("Spread", f"{eq_s} {fmt_signed(ln_s)}", p_s, estimar_momio(p_s * 100), f"Proy: {at} {mat['exp_a']:.1f}-{mat['exp_h']:.1f} {ht}", 2.0)

            # 3. Goles totales
            if es_normal:
                ln_t = 6.5 if mat["exp_tot"] >= 6.1 else 5.5
                po, pu = prob_ou_dict(mat["dist_tot"], "Over", ln_t), prob_ou_dict(mat["dist_tot"], "Under", ln_t)
                dt, pt = ("Over", po) if po >= pu else ("Under", pu)
            else:
                po5, pu7 = prob_ou_dict(mat["dist_tot"], "Over", 5.5), prob_ou_dict(mat["dist_tot"], "Under", 7.5)
                dt, ln_t, pt = ("Over", 5.5, po5) if po5 >= pu7 else ("Under", 7.5, pu7)
            if pt * 100 >= (55.0 if es_normal else 65.0):
                fl = "↑" if dt == "Over" else "↓"
                add_nhl("Goles totales", f"{fl} {ln_t} goles ({dt})", pt, estimar_momio(pt * 100), f"Total proy: {mat['exp_tot']:.2f}", 1.5)

            # 4. Total goles por equipo
            for eq_t, dist_t, exp_t in [(ht, mat["dist_h"], mat["exp_h"]), (at, mat["dist_a"], mat["exp_a"])]:
                if es_normal:
                    ln_e = 3.5 if exp_t >= 3.25 else 2.5
                    poe, pue = prob_ou_dict(dist_t, "Over", ln_e), prob_ou_dict(dist_t, "Under", ln_e)
                    de, pe = ("Over", poe) if poe >= pue else ("Under", pue)
                else:
                    ce = [
                        ("Over", 1.5, prob_ou_dict(dist_t, "Over", 1.5)),
                        ("Over", 2.5, prob_ou_dict(dist_t, "Over", 2.5)),
                        ("Under", 3.5, prob_ou_dict(dist_t, "Under", 3.5)),
                        ("Under", 4.5, prob_ou_dict(dist_t, "Under", 4.5)),
                    ]
                    de, ln_e, pe = max(ce, key=lambda x: x[2] - (0.14 if x[2] > 0.85 else 0.0))
                if pe * 100 >= (56.0 if es_normal else 66.0):
                    fl = "↑" if de == "Over" else "↓"
                    add_nhl("Total goles equipo", f"{eq_t} {fl} {ln_e} goles ({de})", pe, estimar_momio(pe * 100), f"{eq_t} proy: {exp_t:.2f}", 2.0)

            # 5. ¿Habrá tiempo extra? (NO)
            if mat["p_ot_no"] * 100 >= 73.0:
                add_nhl("¿Habrá tiempo extra?", "Tiempo Extra: NO", mat["p_ot_no"], estimar_momio(mat["p_ot_no"] * 100, 1.04), f"Prob TE: {mat['p_reg_tie']*100:.1f}%", 0.5 if es_normal else 2.0)

            # 6. Ambos anotan (Sin TE)
            if mat["p_btts_si"] * 100 >= 84.0:
                add_nhl("Ambos anotan (Sin TE)", "Ambos anotan: SÍ (60m)", mat["p_btts_si"], estimar_momio(mat["p_btts_si"] * 100, 1.04), f"Reg: {at} {lam_a:.1f} / {ht} {lam_h:.1f}", -6.0 if es_normal else 1.5)

    return pd.DataFrame(filas)


# ==========================================================
# MOTOR NFL (PRÓXIMOS PARTIDOS · ML, SPREAD Y TOTAL PUNTOS)
# ==========================================================
@st.cache_data(ttl=7200, show_spinner="Cargando próxima jornada NFL...")
def generar_picks_nfl_combinado(perfil_lineas):
    es_normal = (perfil_lineas == "Normal de Casa (Estándar)")
    try:
        temp_act = nfl.get_current_season()
        sched = nfl.load_schedules([temp_act - 2, temp_act - 1, temp_act]).to_pandas()
    except Exception:
        return pd.DataFrame()

    if "game_type" in sched.columns:
        sched = sched[sched["game_type"] == "REG"].copy()
    sched["home_team"] = sched["home_team"].apply(norm_nfl_team)
    sched["away_team"] = sched["away_team"].apply(norm_nfl_team)

    hoy_str = (datetime.utcnow() - timedelta(hours=6)).strftime("%Y-%m-%d")
    sched["gameday_str"] = sched["gameday"].fillna("").astype(str).str.slice(0, 10) if "gameday" in sched.columns else ""
    sched["pendiente"] = sched["result"].isna() & ((sched["gameday_str"] == "") | (sched["gameday_str"] >= hoy_str))

    s_act = sched[(sched["season"] == temp_act) & sched["pendiente"]]
    if s_act.empty:
        return pd.DataFrame()
    sem_obj = int(s_act["week"].min())

    # Stats móviles de equipos (solo juegos ya terminados)
    s_fin = sched[sched["home_score"].notna() & sched["away_score"].notna()].copy()
    eq_h = pd.DataFrame({
        "season": s_fin["season"], "week": s_fin["week"], "team": s_fin["home_team"],
        "pf": s_fin["home_score"], "pa": s_fin["away_score"],
        "win": (s_fin["home_score"] > s_fin["away_score"]).astype(float),
    })
    eq_a = pd.DataFrame({
        "season": s_fin["season"], "week": s_fin["week"], "team": s_fin["away_team"],
        "pf": s_fin["away_score"], "pa": s_fin["home_score"],
        "win": (s_fin["away_score"] > s_fin["home_score"]).astype(float),
    })
    eq_logs = pd.concat([eq_h, eq_a], ignore_index=True).sort_values(["team", "season", "week"])
    eq_logs["diff"] = eq_logs["pf"] - eq_logs["pa"]

    geq = eq_logs.groupby("team")
    eq_logs["pf_L5"] = geq["pf"].transform(lambda x: x.shift(1).rolling(5, min_periods=2).mean())
    eq_logs["pa_L5"] = geq["pa"].transform(lambda x: x.shift(1).rolling(5, min_periods=2).mean())
    eq_logs["diff_L5"] = geq["diff"].transform(lambda x: x.shift(1).rolling(5, min_periods=2).mean())
    eq_logs["win_L5"] = geq["win"].transform(lambda x: x.shift(1).rolling(5, min_periods=2).mean())

    eq_snap = eq_logs.groupby("team").tail(5).groupby("team", as_index=False).agg(
        pf_L5=("pf", "mean"), pa_L5=("pa", "mean"), diff_L5=("diff", "mean"), win_L5=("win", "mean")
    )

    s = sched.copy()
    s["spread_line"] = s["spread_line"].fillna(0.0)
    s["total_line"] = s["total_line"].fillna(44.5)
    s["es_domo"] = s["roof"].isin(["dome", "closed"]).astype(int) if "roof" in s.columns else 0

    cols_r = ["season", "week", "team", "pf_L5", "pa_L5", "diff_L5", "win_L5"]
    g_train = s[s["result"].notna()].merge(
        eq_logs[cols_r].rename(columns={"team": "home_team", "pf_L5": "h_pf", "pa_L5": "h_pa", "diff_L5": "h_diff", "win_L5": "h_win"}),
        on=["season", "week", "home_team"], how="left"
    ).merge(
        eq_logs[cols_r].rename(columns={"team": "away_team", "pf_L5": "a_pf", "pa_L5": "a_pa", "diff_L5": "a_diff", "win_L5": "a_win"}),
        on=["season", "week", "away_team"], how="left"
    )
    feats = ["spread_line", "total_line", "es_domo", "h_pf", "h_pa", "h_diff", "h_win", "a_pf", "a_pa", "a_diff", "a_win"]
    g_train = g_train.dropna(subset=feats + ["result"])
    if len(g_train) < 50:
        return pd.DataFrame()

    m_margin = lgb.LGBMRegressor(n_estimators=160, learning_rate=0.03, max_depth=3, min_child_samples=25, random_state=42, verbose=-1)
    m_margin.fit(g_train[feats], g_train["result"])
    resid_std = float(np.clip(np.std(g_train["result"] - m_margin.predict(g_train[feats])), 11.5, 14.5))

    s_obj = s[(s["season"] == temp_act) & (s["week"] == sem_obj) & s["pendiente"]].copy()
    s_obj = s_obj.merge(
        eq_snap.rename(columns={"team": "home_team", "pf_L5": "h_pf", "pa_L5": "h_pa", "diff_L5": "h_diff", "win_L5": "h_win"}),
        on="home_team", how="left"
    ).merge(
        eq_snap.rename(columns={"team": "away_team", "pf_L5": "a_pf", "pa_L5": "a_pa", "diff_L5": "a_diff", "win_L5": "a_win"}),
        on="away_team", how="left"
    )
    for c in feats:
        s_obj[c] = s_obj[c].fillna(g_train[c].median())

    pred_raw = m_margin.predict(s_obj[feats])
    s_obj["pred_margin"] = 0.65 * pred_raw + 0.35 * s_obj["spread_line"]

    filas = []
    for _, r in s_obj.iterrows():
        ht, at = r["home_team"], r["away_team"]
        margen = float(r["pred_margin"])
        vegas_sp = float(r["spread_line"])
        gkey = f"NFL_W{sem_obj}_{at}_{ht}"
        dia_lbl = f"SEM {sem_obj} ({r['gameday_str'][5:]})" if r["gameday_str"] else f"SEM {sem_obj}"
        partido_txt = f"{at} @ {ht}"

        # 1. Money Line NFL
        p_h = float(1.0 - norm.cdf(0.0, loc=margen, scale=resid_std))
        if p_h >= 0.5:
            gan, p_ml, ml_us = ht, p_h, r.get("home_moneyline")
        else:
            gan, p_ml, ml_us = at, 1.0 - p_h, r.get("away_moneyline")
        p_ml_pct = round(p_ml * 100.0, 1)
        if p_ml_pct >= (58.0 if es_normal else 63.0):
            m_dec = americano_a_dec(ml_us) or estimar_momio(p_ml_pct)
            filas.append({
                "Liga": "NFL", "Dia": dia_lbl, "Partido": partido_txt,
                "Mercado": "Money Line", "Seleccion": f"{gan} ML",
                "Prob_IA_%": p_ml_pct, "Momio_Ref_Dec": round(m_dec, 2),
                "Referencia": f"Margen IA: {abs(margen):.1f} pts", "Score_IA": round(p_ml_pct + 3.0, 1),
                "_game_key": gkey,
            })

        # 2. Spread NFL (estándar o +3.5 alternativo)
        colchon = 0.0 if es_normal else 3.5
        p_hc = float(1.0 - norm.cdf(vegas_sp - colchon, loc=margen, scale=resid_std))
        p_ac = float(norm.cdf(vegas_sp + colchon, loc=margen, scale=resid_std))
        if p_hc >= p_ac:
            eq_s, ln_s, p_s = ht, round((-vegas_sp + colchon) * 2) / 2.0, p_hc
        else:
            eq_s, ln_s, p_s = at, round((vegas_sp + colchon) * 2) / 2.0, p_ac
        p_s_pct = round(p_s * 100.0, 1)
        if p_s_pct >= (54.0 if es_normal else 64.0):
            m_dec = 1.91 if es_normal else estimar_momio(p_s_pct, 1.06)
            filas.append({
                "Liga": "NFL", "Dia": dia_lbl, "Partido": partido_txt,
                "Mercado": "Spread", "Seleccion": f"{eq_s} {fmt_signed(ln_s)}" + ("" if es_normal else " (Alt)"),
                "Prob_IA_%": p_s_pct, "Momio_Ref_Dec": round(m_dec, 2),
                "Referencia": f"Vegas: {ht} {-vegas_sp:+.1f} · IA: {ht} {-margen:+.1f}",
                "Score_IA": round(p_s_pct + 2.0, 1), "_game_key": gkey,
            })

    return pd.DataFrame(filas)


def armar_parlay_combinado(df, num_patas, diversificar_mercados, forzar_mezcla_ligas):
    if df.empty:
        return pd.DataFrame()
    pool = df.sort_values(["Score_IA", "Prob_IA_%"], ascending=[False, False]).copy()

    elegidas, juegos_usados = [], set()
    mercados_cnt, ligas_cnt = {}, {}

    # Si el usuario pidió mezclar ligas y hay al menos 2 disponibles, asegura mínimo 1 de cada liga
    ligas_disp = pool["Liga"].unique().tolist()
    if forzar_mezcla_ligas and len(ligas_disp) >= 2 and num_patas >= 2:
        for lg in ligas_disp:
            sub = pool[pool["Liga"] == lg]
            for _, row in sub.iterrows():
                if row["_game_key"] not in juegos_usados:
                    elegidas.append(row)
                    juegos_usados.add(row["_game_key"])
                    mercados_cnt[row["Mercado"]] = mercados_cnt.get(row["Mercado"], 0) + 1
                    ligas_cnt[lg] = ligas_cnt.get(lg, 0) + 1
                    break

    for pasada in (1, 2):
        for _, row in pool.iterrows():
            if len(elegidas) == num_patas:
                break
            if row["_game_key"] in juegos_usados:
                continue  # SIEMPRE partidos distintos en el parlay combinado
            if pasada == 1 and diversificar_mercados and mercados_cnt.get(row["Mercado"], 0) >= 1:
                continue
            elegidas.append(row)
            juegos_usados.add(row["_game_key"])
            mercados_cnt[row["Mercado"]] = mercados_cnt.get(row["Mercado"], 0) + 1
            ligas_cnt[row["Liga"]] = ligas_cnt.get(row["Liga"], 0) + 1

    return pd.DataFrame(elegidas)


# ==========================================================
# INTERFAZ WEB · PARLAY COMBINADO MULTI-PARTIDO Y MULTI-DEPORTE
# ==========================================================
st.title("Armador de Parlays Combinados (Multi-Partido)")

with st.sidebar:
    st.header("Ligas y Fechas")
    ligas_sel = st.multiselect(
        "¿Qué ligas combinar?",
        ["NHL (Hoy + Mañana)", "NFL (Próxima semana)"],
        default=["NHL (Hoy + Mañana)", "NFL (Próxima semana)"],
    )
    perfil_lineas = st.radio(
        "Estilo de líneas",
        ["Normal de Casa (Estándar)", "Ratonero Realista (Más seguro)"],
        index=0,
    )
    solo_pend = st.checkbox("Solo partidos que aún no empiezan", value=True)

    st.divider()
    st.header("Parlay Automático IA")
    num_patas = st.slider("Número de patas (partidos distintos)", 2, 8, 4)
    mezclar_ligas = st.checkbox("Mezclar NHL + NFL en el mismo ticket", value=True)
    diversificar = st.checkbox("Variar mercados en el parlay", value=True)

    st.divider()
    st.header("Calculadora Draftea")
    formato_momio = st.radio("Formato de momios", ["Decimal (x)", "Americano (+/-)"], index=0)
    monto_apuesta = st.number_input("Monto a jugar ($ MXN)", min_value=10, value=100, step=50)

    st.divider()
    if st.button("Actualizar carteleras"):
        st.cache_data.clear()
        st.rerun()

if not ligas_sel:
    st.warning("Selecciona al menos una liga en la barra lateral.")
    st.stop()

bloques = []
if "NHL (Hoy + Mañana)" in ligas_sel:
    df_nhl = generar_picks_nhl_multidia(perfil_lineas, solo_por_empezar=solo_pend)
    if not df_nhl.empty:
        bloques.append(df_nhl)
if "NFL (Próxima semana)" in ligas_sel:
    df_nfl = generar_picks_nfl_combinado(perfil_lineas)
    if not df_nfl.empty:
        bloques.append(df_nfl)

if not bloques:
    st.warning("No hay partidos disponibles por empezar ahorita con las opciones seleccionadas.")
    st.stop()

df_pool = pd.concat(bloques, ignore_index=True)

# Filtro opcional de mercados
mercados_disp = sorted(df_pool["Mercado"].unique().tolist())
with st.sidebar:
    mercados_act = st.multiselect("Filtrar mercados:", mercados_disp, default=mercados_disp)

df_pool = df_pool[df_pool["Mercado"].isin(mercados_act)].copy()
df_pool = df_pool.sort_values(["Score_IA", "Prob_IA_%"], ascending=[False, False]).reset_index(drop=True)

partidos_unicos = df_pool["_game_key"].nunique()
st.caption(
    f"Partidos disponibles para combinar: **{partidos_unicos}** · "
    f"Opciones analizadas: **{len(df_pool)}** · Estilo: **{perfil_lineas}**"
)

tab_auto, tab_manual = st.tabs(["Parlay Combinado Automático (IA)", "Armar Mi Propio Combinado (Manual)"])

# --- PESTAÑA 1: AUTOMÁTICO MULTI-PARTIDO ---
with tab_auto:
    parlay_auto = armar_parlay_combinado(df_pool, num_patas, diversificar, mezclar_ligas)
    if parlay_auto.empty:
        st.warning("No se encontraron suficientes partidos distintos para armar el parlay.")
    else:
        st.subheader(f"Ticket Combinado IA ({len(parlay_auto)} partidos distintos)")
        st.caption("Ajusta el multiplicador (`x`) que te muestra **Draftea** en cada pata para validar el cobro real y la ventaja (+EV):")

        prob_c, cuota_c = 1.0, 1.0
        for idx, (_, r) in enumerate(parlay_auto.iterrows()):
            c1, c2, c3, c4 = st.columns([3.5, 1.3, 1.5, 1.7])
            with c1:
                st.markdown(f"**{idx + 1}. `[{r['Liga']} · {r['Dia']}]` {r['Partido']} — {r['Mercado']}: {r['Seleccion']}**")
                st.caption(r["Referencia"])
            with c2:
                st.metric("Prob. IA", f"{r['Prob_IA_%']}%")
            with c3:
                if formato_momio == "Decimal (x)":
                    dec_val = st.number_input(
                        "Momio Draftea", min_value=1.01, max_value=25.0, value=float(r["Momio_Ref_Dec"]),
                        step=0.01, format="%.2f", key=f"auto_d_{perfil_lineas}_{idx}_{r['_game_key']}_{r['Mercado']}"
                    )
                else:
                    us_val = st.number_input(
                        "Momio casa", value=int(dec_a_americano(r["Momio_Ref_Dec"])), step=10,
                        key=f"auto_u_{perfil_lineas}_{idx}_{r['_game_key']}_{r['Mercado']}"
                    )
                    dec_val = americano_a_dec(us_val) or float(r["Momio_Ref_Dec"])
            with c4:
                p_ia = r["Prob_IA_%"] / 100.0
                ev_i = ((p_ia * dec_val) - 1) * 100
                st.metric("Valor (+EV)", f"{ev_i:+.1f}%", delta="BUEN VALOR" if ev_i >= 0 else "CARA", delta_color="normal" if ev_i >= 0 else "inverse")
            prob_c *= p_ia
            cuota_c *= dec_val

        ev_t = ((prob_c * cuota_c) - 1) * 100
        cobro = monto_apuesta * cuota_c
        st.divider()
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Multiplicador Total", f"{cuota_c:.2f}x", delta=f"US {dec_a_americano(cuota_c):+d}", delta_color="off")
        m2.metric("Prob. Real Conjunta", f"{prob_c * 100:.1f}%")
        m3.metric("Cobro Estimado", f"${cobro:,.2f} MXN", delta=f"Ganancia: +${cobro - monto_apuesta:,.2f}", delta_color="off")
        m4.metric("Veredicto IA", "JUGAR" if (prob_c >= 0.22 and ev_t >= -3.0) else "REVISAR MOMIOS", delta=f"EV: {ev_t:+.1f}%")

# --- PESTAÑA 2: ARMADOR MANUAL ESTILO CARRITO ---
with tab_manual:
    st.subheader("Selecciona tus patas de distintos partidos")
    df_pool["Etiqueta"] = (
        "[" + df_pool["Liga"] + " " + df_pool["Dia"] + "] " + df_pool["Partido"] +
        " | " + df_pool["Mercado"] + ": " + df_pool["Seleccion"] +
        " (" + df_pool["Prob_IA_%"].astype(str) + "%)"
    )

    elegidas_lbl = st.multiselect(
        "Agrega patas de cualquier partido disponible:",
        df_pool["Etiqueta"].tolist(),
        placeholder="Escribe un equipo (ej. DET, TOR, KC, SEA) o selecciona de la lista..."
    )

    if elegidas_lbl:
        sub_m = df_pool[df_pool["Etiqueta"].isin(elegidas_lbl)].copy()
        if sub_m["_game_key"].duplicated().any():
            st.warning("Nota: Seleccionaste más de una pata del mismo partido. En Draftea eso puede aplicar ajuste por correlación.")

        prob_m, cuota_m = 1.0, 1.0
        for idx, (_, r) in enumerate(sub_m.iterrows()):
            c1, c2, c3, c4 = st.columns([3.5, 1.3, 1.5, 1.7])
            with c1:
                st.markdown(f"**{idx + 1}. `[{r['Liga']} · {r['Dia']}]` {r['Partido']} — {r['Seleccion']}**")
                st.caption(f"{r['Mercado']} · {r['Referencia']}")
            with c2:
                st.metric("Prob. IA", f"{r['Prob_IA_%']}%")
            with c3:
                if formato_momio == "Decimal (x)":
                    dec_val = st.number_input(
                        "Momio Draftea", min_value=1.01, max_value=25.0, value=float(r["Momio_Ref_Dec"]),
                        step=0.01, format="%.2f", key=f"man_d_{idx}_{r['_game_key']}_{r['Mercado']}_{r['Seleccion']}"
                    )
                else:
                    us_val = st.number_input(
                        "Momio casa", value=int(dec_a_americano(r["Momio_Ref_Dec"])), step=10,
                        key=f"man_u_{idx}_{r['_game_key']}_{r['Mercado']}_{r['Seleccion']}"
                    )
                    dec_val = americano_a_dec(us_val) or float(r["Momio_Ref_Dec"])
            with c4:
                p_ia = r["Prob_IA_%"] / 100.0
                ev_i = ((p_ia * dec_val) - 1) * 100
                st.metric("Valor (+EV)", f"{ev_i:+.1f}%", delta="BUEN VALOR" if ev_i >= 0 else "CARA", delta_color="normal" if ev_i >= 0 else "inverse")
            prob_m *= p_ia
            cuota_m *= dec_val

        ev_tm = ((prob_m * cuota_m) - 1) * 100
        cobro_m = monto_apuesta * cuota_m
        st.divider()
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Multiplicador Ticket", f"{cuota_m:.2f}x", delta=f"US {dec_a_americano(cuota_m):+d}", delta_color="off")
        k2.metric("Prob. Real Conjunta", f"{prob_m * 100:.1f}%")
        k3.metric("Cobro Estimado", f"${cobro_m:,.2f} MXN", delta=f"Ganancia: +${cobro_m - monto_apuesta:,.2f}", delta_color="off")
        k4.metric("Veredicto IA", "JUGAR" if ev_tm >= -2.0 else "CARO (-EV)", delta=f"EV: {ev_tm:+.1f}%")
    else:
        st.info("Usa el buscador de arriba para armar tu propio combinado eligiendo patas de distintos partidos.")

st.divider()
with st.expander(f"Ver tabla completa de jugadas disponibles para combinar ({len(df_pool)})"):
    st.dataframe(
        df_pool[["Liga", "Dia", "Partido", "Mercado", "Seleccion", "Prob_IA_%", "Momio_Ref_Dec", "Referencia"]],
        use_container_width=True, hide_index=True
    )
