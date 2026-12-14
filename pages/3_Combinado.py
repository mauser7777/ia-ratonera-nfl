import warnings
warnings.filterwarnings("ignore")

from datetime import datetime, timedelta
import requests
import streamlit as st
import pandas as pd
import numpy as np
import nflreadpy as nfl
from scipy.stats import poisson, norm

st.set_page_config(page_title="Centro de Parlays IA · General y Por Partido", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&display=swap');
.stApp { background-color: #121417; color: #e8eaed; font-family: 'Inter', sans-serif; }

.sport-banner {
    background: linear-gradient(135deg, #16241d 0%, #1a1f28 100%);
    border: 1px solid #2e6644;
    border-radius: 14px;
    padding: 14px 18px;
    margin-bottom: 12px;
}
.sport-tag { font-size: 11px; font-weight: 700; color: #86efac; letter-spacing: 1px; text-transform: uppercase; }
.sport-title { font-size: 20px; font-weight: 800; color: #ffffff; margin: 2px 0; }

.sgp-card {
    background: #1a1d22;
    border: 1px solid #2b3038;
    border-radius: 14px;
    padding: 15px 18px;
    margin-bottom: 10px;
}
.sgp-hdr {
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1px solid #2a2f37;
    padding-bottom: 8px;
    margin-bottom: 10px;
}
.sgp-match { font-size: 17px; font-weight: 800; color: #ffffff; }
.sgp-proj { font-size: 12px; color: #9ee6b8; font-weight: 600; }
.sgp-leg { font-size: 13px; color: #e5e7eb; padding: 3px 0; }
.sgp-badge {
    display: inline-block;
    background: rgba(34, 197, 94, 0.16);
    border: 1px solid #22c55e;
    color: #86efac;
    font-size: 10px;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 999px;
    text-transform: uppercase;
    margin-right: 6px;
}
.sug-badge {
    display: inline-block;
    background: rgba(250, 204, 21, 0.14);
    border: 1px solid #ca8a04;
    color: #fde047;
    font-size: 10px;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 999px;
    text-transform: uppercase;
    margin-right: 6px;
}

.bar-wrap { padding: 4px 0 6px 0; }
.bar-title { font-size: 14px; font-weight: 600; color: #f1f3f4; }
.bar-fair { font-size: 11px; color: #9aa0a6; margin-left: 6px; }
.bar-sub { font-size: 11px; color: #9aa0a6; margin-top: 2px; }
.bar-track { width: 100%; height: 9px; background: #272c33; border-radius: 999px; overflow: hidden; margin-top: 5px; }
.bar-fill { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #1b6b3a 0%, #34d399 100%); }
.bar-fill-high { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #15803d 0%, #4ade80 100%); }
.pct-txt { font-size: 15px; font-weight: 700; color: #ffffff; text-align: right; padding-top: 6px; }
.ev-pos { font-size: 11px; font-weight: 700; color: #4ade80; text-align: right; }
.ev-neg { font-size: 11px; font-weight: 600; color: #f87171; text-align: right; }
</style>
""", unsafe_allow_html=True)

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/126.0.0.0", "Accept": "application/json"}


def http_json(url, params=None, timeout=12):
    r = requests.get(url, params=params, headers=HEADERS, timeout=timeout)
    r.raise_for_status()
    return r.json()


def clamp_cuota(val):
    try:
        v = float(val)
        if np.isnan(v) or np.isinf(v):
            return 1.90
        return round(float(np.clip(v, 1.01, 25.0)), 2)
    except Exception:
        return 1.90


def us_a_dec(us):
    if us is None or pd.isna(us) or us == 0:
        return None
    try:
        us = float(us)
        return clamp_cuota((100.0 / abs(us)) + 1.0 if us < 0 else (us / 100.0) + 1.0)
    except Exception:
        return None


def cuota_justa(prob_pct):
    return round(100.0 / max(2.0, float(prob_pct)), 2)


def momio_realista(prob_pct, tipo="main"):
    """Power-Vig calibrado a casas reales (Draftea / Caliente / Bet Builder SGP)."""
    p = float(np.clip(prob_pct / 100.0, 0.04, 0.94))
    gamma = {"main": 0.93, "prop": 0.89, "alt": 0.84, "sgp": 0.81}.get(tipo, 0.90)
    return clamp_cuota(1.0 / min(0.955, p ** gamma))


def kelly_pct(prob_pct, cuota):
    p, b = float(prob_pct) / 100.0, float(cuota) - 1.0
    if b <= 0.02:
        return 0.0
    f = (p * b - (1.0 - p)) / b
    return round(float(np.clip(f * 0.25 * 100.0, 1.0, 5.0)), 1) if f > 0 else 0.0


def fmt_s(v):
    return "PK" if v == 0 else f"{v:+.1f}"


def extraer_standings_espn(url):
    try:
        data = http_json(url)
    except Exception:
        return {}
    entries, eqs = [], {}

    def walk(n):
        if isinstance(n, dict):
            if "standings" in n and isinstance(n["standings"], dict):
                entries.extend(n["standings"].get("entries", []))
            for ch in n.get("children", []):
                walk(ch)

    walk(data)
    for ent in entries:
        t = ent.get("team") if isinstance(ent.get("team"), dict) else {}
        ab = str(t.get("abbreviation", "")).upper()
        tid = str(t.get("id", ""))
        smap = {s.get("name"): s.get("value") for s in ent.get("stats", []) if isinstance(s, dict) and s.get("name")}
        gp = max(1.0, float(smap.get("gamesPlayed") or (float(smap.get("wins") or 0) + float(smap.get("losses") or 0)) or 1.0))
        pf = float(smap.get("avgPointsFor") or 0.0)
        pa = float(smap.get("avgPointsAgainst") or 0.0)
        if pf <= 0:
            pf = float(smap.get("pointsFor") or smap.get("goalsFor") or 0.0) / gp
        if pa <= 0:
            pa = float(smap.get("pointsAgainst") or smap.get("goalsAgainst") or 0.0) / gp
        info = {"pf": pf, "pa": pa, "gp": gp, "pts": float(smap.get("points") or 0.0), "name": t.get("shortDisplayName") or ab}
        if ab:
            eqs[ab] = info
        if tid:
            eqs[f"ID_{tid}"] = info
    return eqs


def simular_bivariado(exp_h, exp_a, std_eq, rho, seed=42, n=6000):
    rng = np.random.default_rng(seed)
    cov = [[std_eq ** 2, rho * (std_eq ** 2)], [rho * (std_eq ** 2), std_eq ** 2]]
    draws = rng.multivariate_normal([exp_h, exp_a], cov, size=n)
    sh = np.maximum(0.0, draws[:, 0])
    sa = np.maximum(0.0, draws[:, 1])
    return sh, sa


# ==========================================================
# 1. NHL · PICKS GENERALES + PARLAY POR PARTIDO (MATRIZ EXACTA OT/SO)
# ==========================================================
@st.cache_data(ttl=1200, show_spinner=False)
def obtener_datos_nhl(es_alta_prob, patas_sgp):
    hoy = (datetime.utcnow() - timedelta(hours=6)).date()
    st_map = extraer_standings_espn("https://site.api.espn.com/apis/v2/sports/hockey/nhl/standings")
    liga_g = float(np.mean([v["pf"] for k, v in st_map.items() if not k.startswith("ID_") and v["pf"] > 1.5])) if st_map else 3.05

    partidos = []
    for d_off, dia_lbl in [(0, "HOY"), (1, "MAÑANA")]:
        f_str = (hoy + timedelta(days=d_off)).strftime("%Y-%m-%d")
        try:
            data = http_json("https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/scoreboard", params={"dates": f_str.replace("-", "")})
        except Exception:
            continue

        for ev in data.get("events", []):
            st_state = str(((ev.get("status") or {}).get("type") or {}).get("state", "pre")).lower()
            if st_state != "pre":
                continue
            comp = (ev.get("competitions") or [{}])[0]
            ht, at = "", ""
            for c in comp.get("competitors") or []:
                ab = str((c.get("team") or {}).get("abbreviation", "")).upper()
                if c.get("homeAway") == "home":
                    ht = ab
                elif c.get("homeAway") == "away":
                    at = ab
            if not ht or not at:
                continue

            odds_l = [x for x in (comp.get("odds") or []) if isinstance(x, dict)]
            od = odds_l[0] if odds_l else {}
            h_od = od.get("homeTeamOdds") if isinstance(od.get("homeTeamOdds"), dict) else {}
            a_od = od.get("awayTeamOdds") if isinstance(od.get("awayTeamOdds"), dict) else {}

            sh = st_map.get(ht, {"pf": liga_g, "pa": liga_g})
            sa = st_map.get(at, {"pf": liga_g, "pa": liga_g})
            lam_h = float(np.clip((sh["pf"] * sa["pa"]) / max(2.2, liga_g) * 1.04 * 0.962, 1.4, 4.5))
            lam_a = float(np.clip((sa["pf"] * sh["pa"]) / max(2.2, liga_g) * 0.965 * 0.962, 1.4, 4.5))

            if od.get("overUnder") is not None:
                try:
                    ou_t = max(4.2, float(od["overUnder"]) - 0.22)
                    fac = (0.72 * (lam_h + lam_a) + 0.28 * ou_t) / (lam_h + lam_a)
                    lam_h *= fac
                    lam_a *= fac
                except Exception:
                    pass

            # Distribución conjunta exacta incluyendo OT/SO
            g = np.arange(12)
            mat = np.outer(poisson.pmf(g, lam_h), poisson.pmf(g, lam_a))
            for k in range(12):
                mat[k, k] *= 1.46
            mat /= mat.sum()
            p_ot_h = float(np.clip(0.515 + 0.04 * (lam_h - lam_a), 0.44, 0.59))

            dist = []  # (hf, af, went_ot, prob)
            for h in range(12):
                for a in range(12):
                    p = float(mat[h, a])
                    if h != a:
                        dist.append((h, a, False, p))
                    else:
                        dist.append((h + 1, a, True, p * p_ot_h))
                        dist.append((h, a + 1, True, p * (1.0 - p_ot_h)))

            def p_evt(fn):
                return round(float(np.clip(sum(p for hf, af, ot, p in dist if fn(hf, af, ot)) * 100.0, 3.0, 95.0)), 1)

            exp_h = sum(hf * p for hf, af, ot, p in dist)
            exp_a = sum(af * p for hf, af, ot, p in dist)
            exp_tot = exp_h + exp_a

            p_ml_h = p_evt(lambda hf, af, ot: hf > af)
            p_ml_a = round(100.0 - p_ml_h, 1)
            fav_h = p_ml_h >= p_ml_a
            fav_c = ht if fav_h else at
            dog_c = at if fav_h else ht
            p_fav_ml = max(p_ml_h, p_ml_a)

            # Pick sugerido individual
            p_fav_p15 = p_evt(lambda hf, af, ot: ((hf - af) if fav_h else (af - hf)) + 1.5 > 0)
            p_no_ot = p_evt(lambda hf, af, ot: not ot)
            p_o45 = p_evt(lambda hf, af, ot: (hf + af) > 4.5)
            p_fav_g15 = p_evt(lambda hf, af, ot: (hf if fav_h else af) > 1.5)

            if es_alta_prob:
                cands = [
                    (f"{fav_c} +1.5 (Puck Line Alt)", p_fav_p15, momio_realista(p_fav_p15, "alt"), "Puck Line Alt"),
                    (f"{fav_c} ↑ 1.5 goles", p_fav_g15, momio_realista(p_fav_g15, "alt"), "Goles Equipo"),
                    ("Tiempo Extra: NO (60m)", p_no_ot, momio_realista(p_no_ot, "alt"), "Sin TE"),
                    ("Over 4.5 goles (Alt)", p_o45, momio_realista(p_o45, "alt"), "Total Alt"),
                ]
                sel, prob, cuota, merc = max(cands, key=lambda x: x[1] - (12.0 if x[1] > 85.0 else 0.0))
            else:
                ml_live = us_a_dec(h_od.get("moneyLine") if fav_h else a_od.get("moneyLine"))
                sel, prob, cuota, merc = f"{fav_c} gana (ML)", p_fav_ml, ml_live or momio_realista(p_fav_ml, "main"), "Money Line"

            # Parlay Armado del Partido (SGP coherente con probabilidad exacta)
            sgp_defs = []
            if es_alta_prob:
                sgp_defs.append((f"{fav_c} +1.5 (Puck Line Alt)", lambda hf, af, ot, fh=fav_h: ((hf - af) if fh else (af - hf)) + 1.5 > 0))
                if exp_tot >= 5.75:
                    sgp_defs.append(("Over 4.5 goles", lambda hf, af, ot: (hf + af) > 4.5))
                    sgp_defs.append((f"{fav_c} ↑ 1.5 goles", lambda hf, af, ot, fh=fav_h: (hf if fh else af) > 1.5))
                else:
                    sgp_defs.append(("Under 7.5 goles", lambda hf, af, ot: (hf + af) < 7.5))
                    sgp_defs.append(("Tiempo Extra: NO (60m)", lambda hf, af, ot: not ot))
            else:
                sgp_defs.append((f"{fav_c} gana (ML)", lambda hf, af, ot, fh=fav_h: (hf > af) if fh else (af > hf)))
                if exp_tot >= 6.0:
                    sgp_defs.append(("Over 5.5 goles", lambda hf, af, ot: (hf + af) > 5.5))
                    sgp_defs.append((f"{fav_c} ↑ 2.5 goles", lambda hf, af, ot, fh=fav_h: (hf if fh else af) > 2.5))
                else:
                    sgp_defs.append(("Under 6.5 goles", lambda hf, af, ot: (hf + af) < 6.5))
                    sgp_defs.append(("Tiempo Extra: NO (60m)", lambda hf, af, ot: not ot))

            sgp_use = sgp_defs[:patas_sgp]
            sgp_legs = [{"label": lbl, "prob": p_evt(fn)} for lbl, fn in sgp_use]
            sgp_prob = p_evt(lambda hf, af, ot, fns=[fn for _, fn in sgp_use]: all(f(hf, af, ot) for f in fns))
            sgp_cuota = momio_realista(sgp_prob, "sgp")

            partidos.append({
                "Liga": "NHL", "Dia": dia_lbl, "Partido": f"{at} @ {ht}", "gkey": f"NHL_{f_str}_{at}_{ht}",
                "Mercado": merc, "Seleccion": sel, "Prob": prob, "Cuota": cuota,
                "Ref": f"Proy: {at} {exp_a:.1f} - {exp_h:.1f} {ht} (Tot {exp_tot:.1f})",
                "Score": prob,
                "sgp_legs": sgp_legs, "sgp_prob": sgp_prob, "sgp_cuota": sgp_cuota,
            })

    partidos.sort(key=lambda x: x["Score"], reverse=True)
    return partidos


# ==========================================================
# 2. NBA · PICKS GENERALES + PARLAY POR PARTIDO (SIMULACIÓN CORRELACIONADA)
# ==========================================================
@st.cache_data(ttl=1200, show_spinner=False)
def obtener_datos_nba(es_alta_prob, patas_sgp):
    hoy = (datetime.utcnow() - timedelta(hours=6)).date()
    st_map = extraer_standings_espn("https://site.api.espn.com/apis/v2/sports/basketball/nba/standings")
    liga_p = float(np.mean([v["pf"] for k, v in st_map.items() if not k.startswith("ID_") and v["pf"] > 80])) if st_map else 113.5

    partidos = []
    for d_off, dia_lbl in [(0, "HOY"), (1, "MAÑANA")]:
        f_str = (hoy + timedelta(days=d_off)).strftime("%Y-%m-%d")
        try:
            data = http_json("https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard", params={"dates": f_str.replace("-", "")})
        except Exception:
            continue

        for ev in data.get("events", []):
            st_state = str(((ev.get("status") or {}).get("type") or {}).get("state", "pre")).lower()
            if st_state != "pre":
                continue
            comp = (ev.get("competitions") or [{}])[0]
            ht, at = "", ""
            for c in comp.get("competitors") or []:
                ab = str((c.get("team") or {}).get("abbreviation", "")).upper()
                if c.get("homeAway") == "home":
                    ht = ab
                elif c.get("homeAway") == "away":
                    at = ab
            if not ht or not at:
                continue

            odds_l = [x for x in (comp.get("odds") or []) if isinstance(x, dict)]
            od = odds_l[0] if odds_l else {}
            h_od = od.get("homeTeamOdds") if isinstance(od.get("homeTeamOdds"), dict) else {}
            a_od = od.get("awayTeamOdds") if isinstance(od.get("awayTeamOdds"), dict) else {}

            sh = st_map.get(ht, {"pf": liga_p, "pa": liga_p})
            sa = st_map.get(at, {"pf": liga_p, "pa": liga_p})
            ph_ia = (sh["pf"] + sa["pa"]) / 2.0 + 1.2
            pa_ia = (sa["pf"] + sh["pa"]) / 2.0 - 1.2
            m_ia, t_ia = ph_ia - pa_ia, ph_ia + pa_ia

            v_sp = None
            if od.get("spread") is not None:
                try:
                    sf = float(od["spread"])
                    v_sp = abs(sf) if h_od.get("favorite") else (-abs(sf) if a_od.get("favorite") else -sf)
                except Exception:
                    v_sp = None
            v_tot = float(od["overUnder"]) if od.get("overUnder") is not None else None

            margen = (0.60 * m_ia + 0.40 * v_sp) if v_sp is not None else m_ia
            total = (0.60 * t_ia + 0.40 * v_tot) if v_tot is not None else t_ia
            sp_ref = round((v_sp if v_sp is not None else m_ia) * 2.0) / 2.0
            tot_ref = round((v_tot if v_tot is not None else t_ia) * 2.0) / 2.0

            exp_h = (total + margen) / 2.0
            exp_a = (total - margen) / 2.0
            sim_h, sim_a = simular_bivariado(exp_h, exp_a, std_eq=9.45, rho=0.22, seed=abs(hash(f"{ht}{at}{f_str}")) % 10000)

            fav_h = margen >= 0
            fav_c, dog_c = (ht, at) if fav_h else (at, ht)
            sim_fav = sim_h if fav_h else sim_a
            sim_dog = sim_a if fav_h else sim_h
            sim_tot = sim_h + sim_a
            exp_fav = exp_h if fav_h else exp_a
            exp_dog = exp_a if fav_h else exp_h
            abs_sp = max(0.5, abs(sp_ref))

            p_fav_ml = round(float(np.mean(sim_fav > sim_dog)) * 100.0, 1)
            sp_alt = round((-abs_sp + 6.5) * 2.0) / 2.0
            tot_o_alt = round((tot_ref - 10.5) * 2.0) / 2.0
            tot_u_alt = round((tot_ref + 10.5) * 2.0) / 2.0

            if es_alta_prob:
                p_sp_alt = round(float(np.mean((sim_fav - sim_dog + sp_alt) > 0)) * 100.0, 1)
                p_o_alt = round(float(np.mean(sim_tot > tot_o_alt)) * 100.0, 1)
                cands = [
                    (f"{fav_c} {fmt_s(sp_alt)} (Spread Alt)", p_sp_alt, momio_realista(p_sp_alt, "alt"), "Spread Alt"),
                    (f"Over {tot_o_alt:.1f} pts (Alt)", p_o_alt, momio_realista(p_o_alt, "alt"), "Total Alt"),
                ]
                if p_fav_ml >= 72.0:
                    ml_l = us_a_dec(h_od.get("moneyLine") if fav_h else a_od.get("moneyLine"))
                    cands.append((f"{fav_c} gana (ML)", p_fav_ml, ml_l or momio_realista(p_fav_ml, "main"), "Money Line"))
                sel, prob, cuota, merc = max(cands, key=lambda x: x[1] - (10.0 if x[1] > 85.0 else 0.0))
            else:
                ml_l = us_a_dec(h_od.get("moneyLine") if fav_h else a_od.get("moneyLine"))
                if p_fav_ml >= 68.0:
                    p_sp = round(float(np.mean((sim_fav - sim_dog) > abs_sp)) * 100.0, 1)
                    sp_l = us_a_dec(h_od.get("spreadOdds") if fav_h else a_od.get("spreadOdds")) or 1.91
                    sel, prob, cuota, merc = f"{fav_c} {-abs_sp:+.1f}", p_sp, sp_l, "Spread"
                else:
                    sel, prob, cuota, merc = f"{fav_c} gana (ML)", p_fav_ml, ml_l or momio_realista(p_fav_ml, "main"), "Money Line"

            # SGP Coherente NBA
            va_over = (total >= tot_ref)
            sgp_defs = []
            if es_alta_prob:
                sgp_defs.append((f"{fav_c} {fmt_s(sp_alt)} (Spread Alt)", (sim_fav - sim_dog + sp_alt) > 0))
                if va_over:
                    ln_f = np.floor(exp_fav - 7.5) + 0.5
                    sgp_defs.append((f"Over {tot_o_alt:.1f} pts", sim_tot > tot_o_alt))
                    sgp_defs.append((f"{fav_c} ↑ {ln_f:.1f} pts", sim_fav > ln_f))
                else:
                    ln_d = np.floor(exp_dog + 7.5) + 0.5
                    sgp_defs.append((f"Under {tot_u_alt:.1f} pts", sim_tot < tot_u_alt))
                    sgp_defs.append((f"{dog_c} ↓ {ln_d:.1f} pts", sim_dog < ln_d))
            else:
                if p_fav_ml >= 70.0:
                    sgp_defs.append((f"{fav_c} {-abs_sp:+.1f}", (sim_fav - sim_dog) > abs_sp))
                else:
                    sgp_defs.append((f"{fav_c} gana (ML)", sim_fav > sim_dog))
                if va_over:
                    ln_f = np.floor(exp_fav - 2.5) + 0.5
                    sgp_defs.append((f"Over {tot_ref:.1f} pts", sim_tot > tot_ref))
                    sgp_defs.append((f"{fav_c} ↑ {ln_f:.1f} pts", sim_fav > ln_f))
                else:
                    ln_d = np.floor(exp_dog + 2.5) + 0.5
                    sgp_defs.append((f"Under {tot_ref:.1f} pts", sim_tot < tot_ref))
                    sgp_defs.append((f"{dog_c} ↓ {ln_d:.1f} pts", sim_dog < ln_d))

            sgp_use = sgp_defs[:patas_sgp]
            sgp_legs = [{"label": lbl, "prob": round(float(np.mean(mask)) * 100.0, 1)} for lbl, mask in sgp_use]
            mask_all = np.ones(len(sim_h), dtype=bool)
            for _, m in sgp_use:
                mask_all &= m
            sgp_prob = round(float(np.clip(np.mean(mask_all) * 100.0, 3.0, 92.0)), 1)
            sgp_cuota = momio_realista(sgp_prob, "sgp")

            partidos.append({
                "Liga": "NBA", "Dia": dia_lbl, "Partido": f"{at} @ {ht}", "gkey": f"NBA_{f_str}_{at}_{ht}",
                "Mercado": merc, "Seleccion": sel, "Prob": prob, "Cuota": cuota,
                "Ref": f"Proy: {ht} {exp_h:.0f} - {exp_a:.0f} {at} (Tot {total:.1f})",
                "Score": prob,
                "sgp_legs": sgp_legs, "sgp_prob": sgp_prob, "sgp_cuota": sgp_cuota,
            })

    partidos.sort(key=lambda x: x["Score"], reverse=True)
    return partidos


# ==========================================================
# 3. NFL · PICKS GENERALES + PARLAY POR PARTIDO (SIMULACIÓN CORRELACIONADA)
# ==========================================================
@st.cache_data(ttl=3600, show_spinner=False)
def obtener_datos_nfl(es_alta_prob, patas_sgp):
    try:
        temp_act = nfl.get_current_season()
        sched = nfl.load_schedules([temp_act]).to_pandas()
    except Exception:
        return []
    if "game_type" in sched.columns:
        sched = sched[sched["game_type"] == "REG"].copy()
    hoy_str = (datetime.utcnow() - timedelta(hours=6)).strftime("%Y-%m-%d")
    sched["gday"] = sched["gameday"].fillna("").astype(str).str.slice(0, 10) if "gameday" in sched.columns else ""
    pend = sched[sched["result"].isna() & ((sched["gday"] == "") | (sched["gday"] >= hoy_str))]
    if pend.empty:
        return []

    sem = int(pend["week"].min())
    s_obj = pend[pend["week"] == sem].copy()
    # Si solo queda el Monday Night, sumar la semana siguiente para que siempre haya parlay completo
    if len(s_obj) < 3 and (sem + 1) in pend["week"].values:
        s_obj = pend[pend["week"].isin([sem, sem + 1])].copy()

    fin = sched[sched["home_score"].notna() & sched["away_score"].notna()]
    pf_m, pa_m = {}, {}
    for _, r in fin.iterrows():
        for eq, pf, pa in [(r["home_team"], r["home_score"], r["away_score"]), (r["away_team"], r["away_score"], r["home_score"])]:
            pf_m.setdefault(eq, []).append(pf)
            pa_m.setdefault(eq, []).append(pa)

    espn_nfl = {}
    try:
        data = http_json("https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard")
        for ev in data.get("events", []):
            comp = (ev.get("competitions") or [{}])[0]
            ht, at = "", ""
            for c in comp.get("competitors") or []:
                ab = str((c.get("team") or {}).get("abbreviation", "")).upper()
                if c.get("homeAway") == "home":
                    ht = ab
                elif c.get("homeAway") == "away":
                    at = ab
            ol = [x for x in (comp.get("odds") or []) if isinstance(x, dict)]
            if ht and at and ol:
                espn_nfl[(at, ht)] = ol[0]
    except Exception:
        pass

    partidos = []
    for _, r in s_obj.iterrows():
        ht, at = str(r["home_team"]), str(r["away_team"])
        w_num = int(r["week"])
        h_pf = float(np.mean(pf_m.get(ht, [22.0])[-5:]))
        h_pa = float(np.mean(pa_m.get(ht, [22.0])[-5:]))
        a_pf = float(np.mean(pf_m.get(at, [22.0])[-5:]))
        a_pa = float(np.mean(pa_m.get(at, [22.0])[-5:]))

        m_ia = ((h_pf + a_pa) / 2.0 + 1.5) - ((a_pf + h_pa) / 2.0 - 1.5)
        t_ia = (h_pf + a_pa + a_pf + h_pa) / 2.0
        sp_v = float(r["spread_line"]) if pd.notna(r["spread_line"]) else m_ia
        tot_v = float(r["total_line"]) if pd.notna(r["total_line"]) else 44.5

        margen = 0.45 * m_ia + 0.55 * sp_v
        total = 0.45 * t_ia + 0.55 * tot_v
        exp_h = (total + margen) / 2.0
        exp_a = (total - margen) / 2.0

        sim_h, sim_a = simular_bivariado(exp_h, exp_a, std_eq=9.2, rho=0.05, seed=abs(hash(f"{ht}{at}{w_num}")) % 10000)
        fav_h = margen >= 0
        fav_c, dog_c = (ht, at) if fav_h else (at, ht)
        sim_fav = sim_h if fav_h else sim_a
        sim_dog = sim_a if fav_h else sim_h
        sim_tot = sim_h + sim_a
        exp_fav = exp_h if fav_h else exp_a
        exp_dog = exp_a if fav_h else exp_h
        abs_sp = max(0.5, abs(round(sp_v * 2.0) / 2.0))

        p_fav_ml = round(float(np.mean(sim_fav > sim_dog)) * 100.0, 1)
        sp_alt = round((-abs_sp + 6.5) * 2.0) / 2.0
        tot_o_alt = round((tot_v - 7.5) * 2.0) / 2.0
        tot_u_alt = round((tot_v + 7.5) * 2.0) / 2.0

        od = espn_nfl.get((at, ht), {})
        h_od = od.get("homeTeamOdds") if isinstance(od.get("homeTeamOdds"), dict) else {}
        a_od = od.get("awayTeamOdds") if isinstance(od.get("awayTeamOdds"), dict) else {}
        ml_live = us_a_dec(h_od.get("moneyLine") if fav_h else a_od.get("moneyLine")) or us_a_dec(r.get("home_moneyline") if fav_h else r.get("away_moneyline"))

        if es_alta_prob:
            p_sp_alt = round(float(np.mean((sim_fav - sim_dog + sp_alt) > 0)) * 100.0, 1)
            p_o_alt = round(float(np.mean(sim_tot > tot_o_alt)) * 100.0, 1)
            cands = [
                (f"{fav_c} {fmt_s(sp_alt)} (Spread Alt)", p_sp_alt, momio_realista(p_sp_alt, "alt"), "Spread Alt"),
                (f"Over {tot_o_alt:.1f} pts (Alt)", p_o_alt, momio_realista(p_o_alt, "alt"), "Total Alt"),
            ]
            if p_fav_ml >= 70.0:
                cands.append((f"{fav_c} gana (ML)", p_fav_ml, ml_live or momio_realista(p_fav_ml, "main"), "Money Line"))
            sel, prob, cuota, merc = max(cands, key=lambda x: x[1] - (10.0 if x[1] > 85.0 else 0.0))
        else:
            if p_fav_ml >= 66.0:
                p_sp = round(float(np.mean((sim_fav - sim_dog) > abs_sp)) * 100.0, 1)
                sp_l = us_a_dec(h_od.get("spreadOdds") if fav_h else a_od.get("spreadOdds")) or 1.91
                sel, prob, cuota, merc = f"{fav_c} {-abs_sp:+.1f}", p_sp, sp_l, "Spread"
            else:
                sel, prob, cuota, merc = f"{fav_c} gana (ML)", p_fav_ml, ml_live or momio_realista(p_fav_ml, "main"), "Money Line"

        # SGP Coherente NFL
        va_over = (total >= tot_v)
        sgp_defs = []
        if es_alta_prob:
            sgp_defs.append((f"{fav_c} {fmt_s(sp_alt)} (Spread Alt)", (sim_fav - sim_dog + sp_alt) > 0))
            if va_over:
                ln_f = max(13.5, np.floor(exp_fav - 4.5) + 0.5)
                sgp_defs.append((f"Over {tot_o_alt:.1f} pts", sim_tot > tot_o_alt))
                sgp_defs.append((f"{fav_c} ↑ {ln_f:.1f} pts", sim_fav > ln_f))
            else:
                ln_d = np.floor(exp_dog + 4.5) + 0.5
                sgp_defs.append((f"Under {tot_u_alt:.1f} pts", sim_tot < tot_u_alt))
                sgp_defs.append((f"{dog_c} ↓ {ln_d:.1f} pts", sim_dog < ln_d))
        else:
            if p_fav_ml >= 68.0:
                sgp_defs.append((f"{fav_c} {-abs_sp:+.1f}", (sim_fav - sim_dog) > abs_sp))
            else:
                sgp_defs.append((f"{fav_c} gana (ML)", sim_fav > sim_dog))
            if va_over:
                ln_f = max(16.5, np.floor(exp_fav - 1.5) + 0.5)
                sgp_defs.append((f"Over {tot_v:.1f} pts", sim_tot > tot_v))
                sgp_defs.append((f"{fav_c} ↑ {ln_f:.1f} pts", sim_fav > ln_f))
            else:
                ln_d = np.floor(exp_dog + 1.5) + 0.5
                sgp_defs.append((f"Under {tot_v:.1f} pts", sim_tot < tot_v))
                sgp_defs.append((f"{dog_c} ↓ {ln_d:.1f} pts", sim_dog < ln_d))

        sgp_use = sgp_defs[:patas_sgp]
        sgp_legs = [{"label": lbl, "prob": round(float(np.mean(mask)) * 100.0, 1)} for lbl, mask in sgp_use]
        mask_all = np.ones(len(sim_h), dtype=bool)
        for _, m in sgp_use:
            mask_all &= m
        sgp_prob = round(float(np.clip(np.mean(mask_all) * 100.0, 3.0, 92.0)), 1)
        sgp_cuota = momio_realista(sgp_prob, "sgp")

        dia_txt = f"HOY (SEM {w_num})" if r["gday"] == hoy_str else f"SEM {w_num} ({r['gday'][5:]})"
        partidos.append({
            "Liga": "NFL", "Dia": dia_txt, "Partido": f"{at} @ {ht}", "gkey": f"NFL_W{w_num}_{at}_{ht}",
            "Mercado": merc, "Seleccion": sel, "Prob": prob, "Cuota": cuota,
            "Ref": f"Proy: {ht} {exp_h:.1f} - {exp_a:.1f} {at} (Tot {total:.1f})",
            "Score": prob + (3.0 if r["gday"] == hoy_str else 0.0),
            "sgp_legs": sgp_legs, "sgp_prob": sgp_prob, "sgp_cuota": sgp_cuota,
        })

    partidos.sort(key=lambda x: x["Score"], reverse=True)
    return partidos


# ==========================================================
# 4. CHAMPIONS · PICKS GENERALES + PARLAY POR PARTIDO (DIXON-COLES EXACTO)
# ==========================================================
@st.cache_data(ttl=1800, show_spinner=False)
def obtener_datos_champions(es_alta_prob, patas_sgp):
    hoy = (datetime.utcnow() - timedelta(hours=6)).date()
    st_map = extraer_standings_espn("https://site.api.espn.com/apis/v2/sports/soccer/uefa.champions/standings")
    partidos = []

    for d_off in (0, 1, 2, 3):
        f_str = (hoy + timedelta(days=d_off)).strftime("%Y-%m-%d")
        try:
            data = http_json("https://site.api.espn.com/apis/site/v2/sports/soccer/uefa.champions/scoreboard", params={"dates": f_str.replace("-", "")})
        except Exception:
            continue
        for ev in data.get("events", []):
            st_state = str(((ev.get("status") or {}).get("type") or {}).get("state", "pre")).lower()
            if st_state != "pre":
                continue
            comp = (ev.get("competitions") or [{}])[0]
            h_id, a_id, hn, an = "", "", "", ""
            for c in comp.get("competitors") or []:
                t = c.get("team") if isinstance(c.get("team"), dict) else {}
                if c.get("homeAway") == "home":
                    h_id, hn = str(t.get("id", "")), t.get("shortDisplayName") or t.get("displayName") or ""
                elif c.get("homeAway") == "away":
                    a_id, an = str(t.get("id", "")), t.get("shortDisplayName") or t.get("displayName") or ""
            if not hn or not an:
                continue

            sh = st_map.get(f"ID_{h_id}", {"pf": 1.55, "pa": 1.55})
            sa = st_map.get(f"ID_{a_id}", {"pf": 1.55, "pa": 1.55})
            lam_h = float(np.clip((sh["pf"] * sa["pa"]) / 1.55 * 1.12, 0.5, 3.4))
            lam_a = float(np.clip((sa["pf"] * sh["pa"]) / 1.55 * 0.90, 0.4, 3.0))

            g = np.arange(9)
            mat = np.outer(poisson.pmf(g, lam_h), poisson.pmf(g, lam_a))
            rho = -0.07
            mat[0, 0] *= max(0.2, 1.0 - lam_h * lam_a * rho)
            mat[0, 1] *= max(0.2, 1.0 + lam_h * rho)
            mat[1, 0] *= max(0.2, 1.0 + lam_a * rho)
            mat[1, 1] *= max(0.2, 1.0 - rho)
            mat /= mat.sum()

            def p_m(fn):
                s_p = sum(float(mat[h, a]) for h in range(9) for a in range(9) if fn(h, a))
                return round(float(np.clip(s_p * 100.0, 2.0, 96.0)), 1)

            p_h = p_m(lambda h, a: h > a)
            p_a = p_m(lambda h, a: a > h)
            fav_h = p_h >= p_a
            fav_n, dog_n = (hn, an) if fav_h else (an, hn)
            lado = "1X" if fav_h else "X2"
            exp_tot = lam_h + lam_a

            p_1x = p_m(lambda h, a: h >= a)
            p_x2 = p_m(lambda h, a: a >= h)
            p_o15 = p_m(lambda h, a: (h + a) >= 2)

            if es_alta_prob:
                cands = [
                    (f"{hn} o Empate (1X)", p_1x, momio_realista(p_1x, "alt"), "Doble Oportunidad"),
                    (f"{an} o Empate (X2)", p_x2, momio_realista(p_x2, "alt"), "Doble Oportunidad"),
                    ("Over 1.5 goles", p_o15, momio_realista(p_o15, "alt"), "Goles Totales"),
                ]
                sel, prob, cuota, merc = max(cands, key=lambda x: x[1] - (10.0 if x[1] > 86.0 else 0.0))
            else:
                p_ml = max(p_h, p_a)
                sel, prob, cuota, merc = f"{fav_n} gana (90m)", p_ml, momio_realista(p_ml, "main"), "1x2"

            # SGP Coherente Champions (exacto sobre matriz 9x9)
            sgp_defs = []
            if es_alta_prob:
                sgp_defs.append((f"{fav_n} o Empate ({lado})", lambda h, a, fh=fav_h: (h >= a) if fh else (a >= h)))
                if exp_tot >= 2.35:
                    sgp_defs.append(("Over 1.5 goles", lambda h, a: (h + a) >= 2))
                    sgp_defs.append((f"{fav_n} ↑ 0.5 goles", lambda h, a, fh=fav_h: (h >= 1) if fh else (a >= 1)))
                else:
                    sgp_defs.append(("Under 3.5 goles", lambda h, a: (h + a) <= 3))
                    sgp_defs.append((f"{dog_n} ↓ 1.5 goles", lambda h, a, fh=fav_h: (a <= 1) if fh else (h <= 1)))
            else:
                if max(p_h, p_a) >= 48.0:
                    sgp_defs.append((f"{fav_n} gana (90m)", lambda h, a, fh=fav_h: (h > a) if fh else (a > h)))
                else:
                    sgp_defs.append((f"{fav_n} o Empate ({lado})", lambda h, a, fh=fav_h: (h >= a) if fh else (a >= h)))
                if exp_tot >= 2.65:
                    sgp_defs.append(("Over 2.5 goles", lambda h, a: (h + a) >= 3))
                    sgp_defs.append((f"{fav_n} ↑ 1.5 goles", lambda h, a, fh=fav_h: (h >= 2) if fh else (a >= 2)))
                else:
                    sgp_defs.append(("Under 3.5 goles", lambda h, a: (h + a) <= 3))
                    sgp_defs.append((f"{dog_n} ↓ 1.5 goles", lambda h, a, fh=fav_h: (a <= 1) if fh else (h <= 1)))

            sgp_use = sgp_defs[:patas_sgp]
            sgp_legs = [{"label": lbl, "prob": p_m(fn)} for lbl, fn in sgp_use]
            sgp_prob = p_m(lambda h, a, fns=[fn for _, fn in sgp_use]: all(f(h, a) for f in fns))
            sgp_cuota = momio_realista(sgp_prob, "sgp")

            partidos.append({
                "Liga": "Champions", "Dia": f_str[5:], "Partido": f"{hn} vs {an}", "gkey": f"UCL_{f_str}_{h_id}_{a_id}",
                "Mercado": merc, "Seleccion": sel, "Prob": prob, "Cuota": cuota,
                "Ref": f"Proy: {hn} {lam_h:.1f} - {lam_a:.1f} {an} (Tot {exp_tot:.1f})",
                "Score": prob,
                "sgp_legs": sgp_legs, "sgp_prob": sgp_prob, "sgp_cuota": sgp_cuota,
            })

    partidos.sort(key=lambda x: x["Score"], reverse=True)
    return partidos


# ==========================================================
# COMPONENTES VISUALES: PARLAY GENERAL + PARLAY POR PARTIDO
# ==========================================================
def render_parlay_general(titulo, subtitulo, legs, key_pref, bank_total):
    if not legs:
        st.info(f"No hay partidos próximos disponibles para **{titulo}** en este momento.")
        return

    st.markdown(
        f"<div class='sport-banner'>"
        f"<div class='sport-tag'>{subtitulo}</div>"
        f"<div class='sport-title'>{titulo} ({len(legs)} patas · partidos distintos)</div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    p_tot, c_tot = 1.0, 1.0
    cuotas_act = []
    for i, lg in enumerate(legs):
        justa = cuota_justa(lg["Prob"])
        c1, c2, c3 = st.columns([4.7, 1.15, 1.25])
        with c3:
            c_usr = st.number_input(
                "cuota", min_value=1.01, max_value=25.0, value=clamp_cuota(lg["Cuota"]),
                step=0.01, format="%.2f", key=f"{key_pref}_g_{i}_{lg['gkey']}", label_visibility="collapsed"
            )
        cuotas_act.append(c_usr)
        ev_i = ((lg["Prob"] / 100.0) * c_usr - 1.0) * 100.0
        fc = "bar-fill-high" if lg["Prob"] >= 74.0 else "bar-fill"
        with c1:
            st.markdown(
                f"<div class='bar-wrap'>"
                f"<div><span class='bar-title'>{i+1}. [{lg['Liga']} · {lg['Dia']}] {lg['Partido']} — {lg['Seleccion']}</span>"
                f"<span class='bar-fair'>justa {justa:.2f}</span></div>"
                f"<div class='bar-sub'>{lg['Mercado']} · {lg['Ref']}</div>"
                f"<div class='bar-track'><div class='{fc}' style='width:{min(100, lg['Prob']):.1f}%;'></div></div>"
                f"</div>",
                unsafe_allow_html=True,
            )
        with c2:
            eh = f"<div class='ev-pos'>+{ev_i:.1f}% EV</div>" if ev_i >= 0 else f"<div class='ev-neg'>{ev_i:.1f}%</div>"
            st.markdown(f"<div class='pct-txt'>{lg['Prob']:.1f}%</div>{eh}", unsafe_allow_html=True)
        p_tot *= (lg["Prob"] / 100.0)
        c_tot *= c_usr

    ev_t = ((p_tot * c_tot) - 1.0) * 100.0
    k_s = kelly_pct(p_tot * 100, c_tot)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Cuota Parlay Est.", f"{c_tot:.2f}x")
    m2.metric("Prob. Real Conjunta", f"{p_tot * 100:.1f}%")
    m3.metric("Valor (+EV)", f"{ev_t:+.1f}%")
    m4.metric("Stake Sugerido", f"{k_s:.1f}% (${bank_total * k_s / 100:,.0f})" if k_s > 0 else "Revisar cuota")

    if st.button(f"＋ Cargar este Parlay al Boleto", key=f"btn_{key_pref}_load", type="primary"):
        st.session_state["global_boleto"] = [
            {"titulo": f"[{lg['Liga']}] {lg['Partido']}", "pick": lg["Seleccion"], "prob": lg["Prob"], "cuota": cuotas_act[idx]}
            for idx, lg in enumerate(legs)
        ]
        st.toast("Parlay cargado a tu boleto lateral.")
        st.rerun()


def render_parlays_por_partido(partidos, key_pref, bank_total):
    if not partidos:
        return

    st.divider()
    st.subheader(f"🎯 Parlay Armado + Sugerencia por Cada Partido ({len(partidos)} juegos)")
    st.caption("Cada partido incluye su **Apuesta Sugerida derecha** y un **Same-Game Parlay (Crea tu Apuesta)** con probabilidad conjunta correlacionada real.")

    for i, p in enumerate(partidos):
        justa_sgp = cuota_justa(p["sgp_prob"])
        justa_sug = cuota_justa(p["Prob"])
        legs_html = "".join(
            f"<div class='sgp-leg'>• <b>{lg['label']}</b> <span style='color:#9aa0a6;'>({lg['prob']:.1f}%)</span></div>"
            for lg in p["sgp_legs"]
        )

        st.markdown(
            f"<div class='sgp-card'>"
            f"<div class='sgp-hdr'>"
            f"<div class='sgp-match'>[{p['Dia']}] {p['Partido']}</div>"
            f"<div class='sgp-proj'>{p['Ref']}</div>"
            f"</div>"
            f"<div style='margin-bottom:8px;font-size:13.5px;'>"
            f"<span class='sug-badge'>Sugerencia Derecha</span> "
            f"<b>{p['Seleccion']}</b> · <span style='color:#86efac;font-weight:700;'>{p['Prob']:.1f}%</span> "
            f"<span style='color:#9aa0a6;'>(justa {justa_sug:.2f} · est. casa {p['Cuota']:.2f}x)</span>"
            f"</div>"
            f"<div style='margin-top:6px;'><span class='sgp-badge'>Parlay del Partido ({len(p['sgp_legs'])} patas)</span> "
            f"<span style='font-size:12px;color:#9aa0a6;'>Prob. conjunta exacta: <b style='color:#fff;'>{p['sgp_prob']:.1f}%</b> · justa {justa_sgp:.2f}x</span></div>"
            f"{legs_html}"
            f"</div>",
            unsafe_allow_html=True,
        )

        c_bar, c_inp, c_ev, c_btn = st.columns([3.2, 1.3, 1.3, 1.3])
        with c_inp:
            c_sgp_u = st.number_input(
                "Cuota SGP casa", min_value=1.01, max_value=25.0, value=clamp_cuota(p["sgp_cuota"]),
                step=0.01, format="%.2f", key=f"sgp_c_{key_pref}_{i}_{p['gkey']}", label_visibility="collapsed"
            )
        ev_sgp = ((p["sgp_prob"] / 100.0) * c_sgp_u - 1.0) * 100.0
        k_sgp = kelly_pct(p["sgp_prob"], c_sgp_u)
        fc = "bar-fill-high" if p["sgp_prob"] >= 60.0 else "bar-fill"

        with c_bar:
            st.markdown(
                f"<div class='bar-wrap' style='padding-top:2px;'>"
                f"<div class='bar-sub'>Barra de probabilidad real del Same-Game Parlay</div>"
                f"<div class='bar-track'><div class='{fc}' style='width:{min(100, p['sgp_prob']):.1f}%;'></div></div>"
                f"</div>",
                unsafe_allow_html=True,
            )
        with c_ev:
            eh = f"<div class='ev-pos'>+{ev_sgp:.1f}% EV</div>" if ev_sgp >= 0 else f"<div class='ev-neg'>{ev_sgp:.1f}% EV</div>"
            st_lbl = f"<div style='font-size:11px;color:#fde047;text-align:right;'>Stake {k_sgp:.1f}% (${bank_total * k_sgp / 100:,.0f})</div>" if k_sgp > 0 else ""
            st.markdown(f"<div class='pct-txt' style='padding-top:0;'>{p['sgp_prob']:.1f}%</div>{eh}{st_lbl}", unsafe_allow_html=True)
        with c_btn:
            if st.button("＋ Boleto SGP", key=f"sgp_add_{key_pref}_{i}_{p['gkey']}", use_container_width=True):
                resumen_p = " + ".join(lg["label"] for lg in p["sgp_legs"])
                st.session_state["global_boleto"].append({
                    "titulo": f"SGP [{p['Liga']}] {p['Partido']}",
                    "pick": resumen_p, "prob": p["sgp_prob"], "cuota": c_sgp_u,
                })
                st.toast(f"SGP agregado: {p['Partido']}")
                st.rerun()


# ==========================================================
# INTERFAZ PRINCIPAL
# ==========================================================
if "global_boleto" not in st.session_state:
    st.session_state["global_boleto"] = []

st.title("🏆 Centro de Parlays IA · General + Por Partido")

with st.sidebar:
    st.header("Configuración de Parlays")
    modo = st.radio("Estilo de Picks", ["Alta Probabilidad (Más seguro)", "Normal de Casa (Estándar)"], index=0)
    es_alta = modo.startswith("Alta Probabilidad")
    patas_deporte = st.slider("Patas en Parlay del Deporte", 2, 5, 3)
    patas_sgp = st.radio("Patas en Parlay por Partido (SGP)", [2, 3], index=1, horizontal=True)
    patas_combo = st.slider("Patas en Super Combinado", 2, 6, 4)
    bank_total = st.number_input("Tu Bankroll ($ MXN)", min_value=100, value=1000, step=100)

    if st.button("Actualizar todas las ligas"):
        st.cache_data.clear()
        st.rerun()

    st.divider()
    st.subheader(f"🧾 Tu Boleto ({len(st.session_state['global_boleto'])})")
    if st.session_state["global_boleto"]:
        pt, ct = 1.0, 1.0
        for bi, b in enumerate(st.session_state["global_boleto"]):
            pt *= (b["prob"] / 100.0)
            ct *= b["cuota"]
            st.caption(f"**{bi+1}. {b['titulo']}**  \n{b['pick']} ({b['prob']:.1f}% @ `{b['cuota']:.2f}x`)")
        ev_b = ((pt * ct) - 1.0) * 100.0
        ks_b = kelly_pct(pt * 100, ct)
        st.metric("Cuota Total", f"{ct:.2f}x", delta=f"Prob real: {pt*100:.1f}%")
        st.metric("Valor (+EV)", f"{ev_b:+.1f}%", delta=f"Sugerido: ${bank_total * ks_b / 100:,.0f}" if ks_b > 0 else "Cuota justa/cara")
        if st.button("Limpiar boleto"):
            st.session_state["global_boleto"] = []
            st.rerun()
    else:
        st.caption("Usa `＋ Cargar este Parlay` o `＋ Boleto SGP` en cualquier partido.")

with st.spinner("Generando parlays generales y por partido (NFL, NHL, NBA, Champions)..."):
    d_nfl = obtener_datos_nfl(es_alta, patas_sgp)
    d_nhl = obtener_datos_nhl(es_alta, patas_sgp)
    d_nba = obtener_datos_nba(es_alta, patas_sgp)
    d_ucl = obtener_datos_champions(es_alta, patas_sgp)

t_combo, t_nfl, t_nhl, t_nba, t_ucl = st.tabs([
    "🔥 Super Combinado",
    f"🏈 NFL ({len(d_nfl)})",
    f"🏒 NHL ({len(d_nhl)})",
    f"🏀 NBA ({len(d_nba)})",
    f"⚽ Champions ({len(d_ucl)})",
])

with t_combo:
    elegidos_c, g_usados = [], set()
    for lista in (d_nfl, d_nhl, d_nba, d_ucl):
        if lista and len(elegidos_c) < patas_combo:
            elegidos_c.append(lista[0])
            g_usados.add(lista[0]["gkey"])
    todos_ord = sorted(d_nfl + d_nhl + d_nba + d_ucl, key=lambda x: x["Score"], reverse=True)
    for item in todos_ord:
        if len(elegidos_c) >= patas_combo:
            break
        if item["gkey"] not in g_usados:
            elegidos_c.append(item)
            g_usados.add(item["gkey"])

    render_parlay_general("Super Parlay Combinado IA", "MEJORES PICKS MULTI-DEPORTE", elegidos_c, f"combo_{es_alta}_{patas_sgp}", bank_total)

    # Top 1 Parlay por Partido de cada liga activa
    top_sgps = [lst[0] for lst in (d_nfl, d_nhl, d_nba, d_ucl) if lst]
    if top_sgps:
        render_parlays_por_partido(top_sgps, f"topsgp_{es_alta}_{patas_sgp}", bank_total)

with t_nfl:
    render_parlay_general("Parlay Oficial IA · NFL", "PRÓXIMOS PARTIDOS NFL", d_nfl[:patas_deporte], f"nfl_{es_alta}_{patas_sgp}", bank_total)
    render_parlays_por_partido(d_nfl, f"nfl_{es_alta}_{patas_sgp}", bank_total)

with t_nhl:
    render_parlay_general("Parlay Oficial IA · NHL", "CARTELERA NHL (HOY + MAÑANA)", d_nhl[:patas_deporte], f"nhl_{es_alta}_{patas_sgp}", bank_total)
    render_parlays_por_partido(d_nhl, f"nhl_{es_alta}_{patas_sgp}", bank_total)

with t_nba:
    render_parlay_general("Parlay Oficial IA · NBA", "CARTELERA NBA (HOY + MAÑANA)", d_nba[:patas_deporte], f"nba_{es_alta}_{patas_sgp}", bank_total)
    render_parlays_por_partido(d_nba, f"nba_{es_alta}_{patas_sgp}", bank_total)

with t_ucl:
    render_parlay_general("Parlay Oficial IA · Champions", "PRÓXIMA JORNADA CHAMPIONS", d_ucl[:patas_deporte], f"ucl_{es_alta}_{patas_sgp}", bank_total)
    render_parlays_por_partido(d_ucl, f"ucl_{es_alta}_{patas_sgp}", bank_total)
