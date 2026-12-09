import unicodedata
import warnings
warnings.filterwarnings("ignore")

from datetime import datetime, timedelta
import requests
import streamlit as st
import pandas as pd
import numpy as np
from scipy.stats import poisson

st.set_page_config(page_title="IA Champions League · Picks y Parlays", layout="wide")

BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "es-MX,es;q=0.9,en;q=0.8",
}

MERCADOS_UCL = [
    "1x2 (90 min)",
    "Doble Oportunidad",
    "Empate No Acción (DNB)",
    "Goles Totales",
    "Ambos Anotan (BTTS)",
    "Total Goles Equipo",
    "Hándicap (Spread)",
    "Combo (Doble Op. + Goles)",
]


def norm_txt(s):
    s = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode("ascii")
    return " ".join(s.lower().replace(".", "").replace("-", " ").split())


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


def dec_a_americano(dec):
    if dec <= 1.01:
        return -10000
    return int(round((dec - 1) * 100)) if dec >= 2.0 else int(round(-100 / (dec - 1)))


def estimar_momio_casa(prob_pct, margen=1.055):
    prob_vig = min(0.95, max(0.08, (prob_pct / 100.0) * margen))
    return max(1.04, round(1.0 / prob_vig, 2))


def iso_a_hora_cst(iso_str):
    if not iso_str:
        return "-"
    try:
        dt = datetime.fromisoformat(str(iso_str).replace("Z", "+00:00"))
        dt_mx = dt.replace(tzinfo=None) - timedelta(hours=6)
        return dt_mx.strftime("%H:%M CST")
    except Exception:
        return "-"


# --- MODELO POISSON BIVARIADO + DIXON-COLES (90 MIN FÚTBOL) ---
def construir_matriz_ucl(lam_h, lam_a, rho=-0.07):
    max_g = 9
    g = np.arange(max_g + 1)
    ph = poisson.pmf(g, max(0.25, lam_h))
    pa = poisson.pmf(g, max(0.25, lam_a))
    mat = np.outer(ph, pa)

    # Ajuste Dixon-Coles para marcadores bajos (calibrado a empates reales de Champions)
    mat[0, 0] *= max(0.2, 1.0 - lam_h * lam_a * rho)
    mat[0, 1] *= max(0.2, 1.0 + lam_h * rho)
    mat[1, 0] *= max(0.2, 1.0 + lam_a * rho)
    mat[1, 1] *= max(0.2, 1.0 - rho)
    mat = mat / mat.sum()

    p_home = float(np.sum(np.tril(mat, k=-1)))   # fila h > col a
    p_away = float(np.sum(np.triu(mat, k=1)))    # col a > fila h
    p_draw = float(np.trace(mat))                # h == a
    p_btts_si = float(np.sum(mat[1:, 1:]))

    dist_tot, dist_h, dist_a, dist_diff_h = {}, {}, {}, {}
    for h in range(max_g + 1):
        for a in range(max_g + 1):
            p = float(mat[h, a])
            dist_tot[h + a] = dist_tot.get(h + a, 0.0) + p
            dist_h[h] = dist_h.get(h, 0.0) + p
            dist_a[a] = dist_a.get(a, 0.0) + p
            dist_diff_h[h - a] = dist_diff_h.get(h - a, 0.0) + p

    return {
        "mat": mat,
        "p_home": p_home, "p_draw": p_draw, "p_away": p_away,
        "p_1x": p_home + p_draw,
        "p_x2": p_away + p_draw,
        "p_12": p_home + p_away,
        "p_dnb_home": p_home / max(0.05, p_home + p_away),
        "p_dnb_away": p_away / max(0.05, p_home + p_away),
        "p_btts_si": p_btts_si,
        "p_btts_no": 1.0 - p_btts_si,
        "dist_tot": dist_tot, "dist_h": dist_h, "dist_a": dist_a,
        "dist_diff_h": dist_diff_h,
        "exp_h": sum(k * v for k, v in dist_h.items()),
        "exp_a": sum(k * v for k, v in dist_a.items()),
        "exp_tot": sum(k * v for k, v in dist_tot.items()),
    }


def prob_ou(dist_d, direccion, linea):
    p = sum(prob for g, prob in dist_d.items() if (g > linea if direccion == "Over" else g < linea))
    return float(np.clip(p, 0.02, 0.97))


def prob_spread(mat_d, es_home, linea):
    p = sum(prob for d, prob in mat_d["dist_diff_h"].items() if ((d if es_home else -d) + float(linea)) > 0)
    return float(np.clip(p, 0.02, 0.97))


def prob_combo(mat_d, lado, dir_g, linea_g):
    """Calcula probabilidad exacta en la matriz conjunta (ej: 1X y Over 1.5)."""
    mat = mat_d["mat"]
    n = mat.shape[0]
    p = 0.0
    for h in range(n):
        for a in range(n):
            ok_lado = (h >= a) if lado == "1X" else ((a >= h) if lado == "X2" else True)
            ok_g = ((h + a) > linea_g) if dir_g == "Over" else ((h + a) < linea_g)
            if ok_lado and ok_g:
                p += float(mat[h, a])
    return float(np.clip(p, 0.02, 0.96))


def recalcular_prob_ucl(row, nueva_linea):
    mat = construir_matriz_ucl(float(row["_lam_h"]), float(row["_lam_a"]))
    dt = row["_dist_tipo"]
    if dt == "total":
        return round(prob_ou(mat["dist_tot"], row["_dir"], nueva_linea) * 100.0, 1)
    if dt == "team_total":
        d = mat["dist_h"] if row["_es_home"] else mat["dist_a"]
        return round(prob_ou(d, row["_dir"], nueva_linea) * 100.0, 1)
    if dt == "spread":
        return round(prob_spread(mat, bool(row["_es_home"]), nueva_linea) * 100.0, 1)
    if dt == "combo":
        return round(prob_combo(mat, row["_lado"], row["_dir"], nueva_linea) * 100.0, 1)
    return float(row["Prob_IA_%"])


# --- 1. APIS ESPN CHAMPIONS LEAGUE (GRATIS, SIN LLAVE) ---
@st.cache_data(ttl=900, show_spinner=False)
def obtener_partidos_ucl(fecha_str):
    ymd = fecha_str.replace("-", "")
    try:
        data = http_get_json(
            "https://site.api.espn.com/apis/site/v2/sports/soccer/uefa.champions/scoreboard",
            params={"dates": ymd},
        )
    except Exception:
        return []

    juegos = []
    for ev in data.get("events", []):
        comp = (ev.get("competitions") or [{}])[0]
        h_info, a_info = {}, {}
        for c in comp.get("competitors") or []:
            t = c.get("team") or {}
            sc_raw = c.get("score")
            sc_val = int(sc_raw) if (sc_raw is not None and str(sc_raw).isdigit()) else None
            obj = {
                "id": str(t.get("id", "")),
                "name": t.get("shortDisplayName") or t.get("displayName") or t.get("abbreviation") or "",
                "full": t.get("displayName") or "",
                "abbr": str(t.get("abbreviation") or "").upper(),
                "score": sc_val,
                "form": str(c.get("form") or ""),
            }
            if c.get("homeAway") == "home":
                h_info = obj
            elif c.get("homeAway") == "away":
                a_info = obj
        if not h_info.get("name") or not a_info.get("name"):
            continue

        st_type = ((ev.get("status") or {}).get("type") or {})
        st_state = str(st_type.get("state", "pre")).lower()
        terminado = (st_state == "post")
        en_vivo = (st_state == "in")
        hora_cst = iso_a_hora_cst(ev.get("date", ""))

        # Momios en vivo de ESPN (si están publicados)
        odds_list = [x for x in (comp.get("odds") or []) if isinstance(x, dict)]
        od = odds_list[0] if odds_list else {}
        h_od = od.get("homeTeamOdds") if isinstance(od.get("homeTeamOdds"), dict) else {}
        a_od = od.get("awayTeamOdds") if isinstance(od.get("awayTeamOdds"), dict) else {}
        d_od = od.get("drawOdds") if isinstance(od.get("drawOdds"), dict) else {}

        ou_val = None
        if od.get("overUnder") is not None:
            try:
                ou_val = float(od["overUnder"])
            except Exception:
                ou_val = None

        if terminado and h_info["score"] is not None and a_info["score"] is not None:
            etiq = f"{h_info['name']} {h_info['score']}-{a_info['score']} {a_info['name']} [Final]"
        elif en_vivo and h_info["score"] is not None and a_info["score"] is not None:
            etiq = f"EN VIVO · {h_info['name']} {h_info['score']}-{a_info['score']} {a_info['name']}"
        else:
            etiq = f"{hora_cst} · {h_info['name']} vs {a_info['name']}"

        juegos.append({
            "event_id": str(ev.get("id", "")),
            "home": h_info, "away": a_info,
            "hora_cst": hora_cst,
            "state": "FINAL" if terminado else ("LIVE" if en_vivo else "FUT"),
            "terminado": terminado, "en_vivo": en_vivo,
            "home_ml": h_od.get("moneyLine"),
            "away_ml": a_od.get("moneyLine"),
            "draw_ml": d_od.get("moneyLine"),
            "over_under": ou_val,
            "fuente_odds": (od.get("provider") or {}).get("name", "ESPN") if od else "",
            "partido_filtro": etiq,
            "game_key": f"UCL_{h_info['id']}_{a_info['id']}",
        })
    return juegos


def _extraer_entries(nodo, salida):
    if isinstance(nodo, dict):
        if "standings" in nodo and isinstance(nodo["standings"], dict):
            salida.extend(nodo["standings"].get("entries", []))
        for ch in nodo.get("children", []):
            _extraer_entries(ch, salida)


@st.cache_data(ttl=3600, show_spinner=False)
def obtener_standings_ucl():
    try:
        data = http_get_json("https://site.api.espn.com/apis/v2/sports/soccer/uefa.champions/standings")
    except Exception:
        return {}, {}
    entries = []
    _extraer_entries(data, entries)
    por_id, por_nom = {}, {}
    for ent in entries:
        t = ent.get("team") or {}
        tid = str(t.get("id", ""))
        smap = {s.get("name"): s.get("value") for s in ent.get("stats", []) if s.get("name")}
        gp = float(smap.get("gamesPlayed") or 0.0)
        gf = float(smap.get("pointsFor") or smap.get("goalsFor") or 0.0)
        ga = float(smap.get("pointsAgainst") or smap.get("goalsAgainst") or 0.0)
        pts = int(float(smap.get("points") or 0.0))
        w = int(float(smap.get("wins") or 0.0))
        d = int(float(smap.get("ties") or smap.get("draws") or 0.0))
        l_ = int(float(smap.get("losses") or 0.0))
        rank = int(float(smap.get("rank") or 18))

        info = {
            "gp": gp, "gf": gf, "ga": ga, "pts": pts,
            "rank": rank, "rec": f"{w}-{d}-{l_} ({pts} pts)",
        }
        if tid:
            por_id[tid] = info
        for k_n in (t.get("displayName"), t.get("shortDisplayName"), t.get("abbreviation")):
            if k_n:
                por_nom[norm_txt(k_n)] = info
    return por_id, por_nom


# --- THE ODDS API OPCIONAL PARA CHAMPIONS ---
@st.cache_data(ttl=1800, show_spinner="Consultando momios reales Champions (The Odds API)...")
def consultar_the_odds_api_ucl(api_key, picks_clave):
    base = "https://api.the-odds-api.com/v4/sports/soccer_uefa_champs_league/odds"
    try:
        r = requests.get(
            base,
            params={
                "apiKey": api_key,
                "regions": "us,eu",
                "markets": "h2h,totals,btts",
                "oddsFormat": "decimal",
            },
            timeout=15,
        )
        rest = r.headers.get("x-requests-remaining")
        if r.status_code != 200:
            return {}, rest, f"Error de The Odds API ({r.status_code}): revisa tu clave."
        eventos = r.json()
    except Exception as e:
        return {}, None, f"Error de conexión: {e}"

    resultados = {}
    for jug_h, jug_a, merc, opc, linea in picks_clave:
        nh, na = norm_txt(jug_h), norm_txt(jug_a)
        ev_match = None
        for ev in eventos:
            eh, ea = norm_txt(ev.get("home_team", "")), norm_txt(ev.get("away_team", ""))
            if (nh in eh or eh in nh) and (na in ea or ea in na):
                ev_match = ev
                break
        if not ev_match:
            continue

        mejor = None
        for bk in ev_match.get("bookmakers", []):
            bk_name = bk.get("title", "Libro")
            for mk in bk.get("markets", []):
                mkey = mk.get("key")
                if merc == "1x2 (90 min)" and mkey == "h2h":
                    for out in mk.get("outcomes", []):
                        on = norm_txt(out.get("name", ""))
                        if (opc == "HOME" and (nh in on or on in nh)) or \
                           (opc == "AWAY" and (na in on or on in na)) or \
                           (opc == "DRAW" and "draw" in on):
                            p = float(out.get("price", 0) or 0)
                            if p > 1.01 and (mejor is None or p > mejor[1]):
                                mejor = (0.0, p, None, bk_name)
                elif merc == "Goles Totales" and mkey == "totals":
                    for out in mk.get("outcomes", []):
                        if out.get("name") == opc and out.get("point") is not None:
                            diff = abs(float(out["point"]) - float(linea))
                            p = float(out.get("price", 0) or 0)
                            if p > 1.01 and (mejor is None or diff < mejor[0]):
                                mejor = (diff, p, float(out["point"]), bk_name)
                elif merc == "Ambos Anotan (BTTS)" and mkey == "btts":
                    obj_n = "Yes" if opc == "SI" else "No"
                    for out in mk.get("outcomes", []):
                        if out.get("name") == obj_n:
                            p = float(out.get("price", 0) or 0)
                            if p > 1.01 and (mejor is None or p > mejor[1]):
                                mejor = (0.0, p, None, bk_name)
        if mejor:
            resultados[(jug_h, jug_a, merc)] = {
                "decimal": round(mejor[1], 2), "linea": mejor[2], "fuente": mejor[3]
            }
    return resultados, rest, None


# --- 2. MOTOR PRINCIPAL IA CHAMPIONS LEAGUE ---
@st.cache_data(ttl=1200, show_spinner="Calculando modelo Dixon-Coles para Champions League...")
def generar_modelo_ucl(fecha_str, perfil_lineas):
    es_normal = (perfil_lineas == "Normal de Casa (Estándar)")
    hoy_dt = (datetime.utcnow() - timedelta(hours=6)).date()
    fecha_dt = datetime.strptime(fecha_str, "%Y-%m-%d").date()

    juegos = obtener_partidos_ucl(fecha_str)
    if not juegos:
        return pd.DataFrame(), [], {}, 0

    st_id, st_nom = obtener_standings_ucl()
    # Media real de goles por equipo en la Fase de Liga actual (~1.58 goles/equipo)
    if st_id:
        tot_gf = sum(v["gf"] for v in st_id.values())
        tot_gp = max(1.0, sum(v["gp"] for v in st_id.values()))
        liga_gf = float(np.clip(tot_gf / tot_gp, 1.30, 1.85))
    else:
        liga_gf = 1.56

    def buscar_st(info_eq):
        s = st_id.get(info_eq["id"]) or st_nom.get(norm_txt(info_eq["full"])) or st_nom.get(norm_txt(info_eq["name"]))
        if s:
            return dict(s)
        return {"gp": 0.0, "gf": 0.0, "ga": 0.0, "pts": 0, "rank": 18, "rec": "Sin tabla"}

    picks_all = []
    vistas_partido = {}
    espn_cnt = 0

    for j in juegos:
        h_eq, a_eq = j["home"], j["away"]
        hn, an = h_eq["name"], a_eq["name"]
        sh, sa = buscar_st(h_eq), buscar_st(a_eq)

        # Auditoría limpia: si es un juego reciente ya terminado, descontamos sus propios goles de la tabla
        if j["terminado"] and fecha_dt >= (hoy_dt - timedelta(days=3)) and h_eq["score"] is not None and a_eq["score"] is not None:
            if sh["gp"] >= 1:
                sh["gf"] = max(0.0, sh["gf"] - h_eq["score"])
                sh["ga"] = max(0.0, sh["ga"] - a_eq["score"])
                sh["gp"] = max(0.0, sh["gp"] - 1.0)
            if sa["gp"] >= 1:
                sa["gf"] = max(0.0, sa["gf"] - a_eq["score"])
                sa["ga"] = max(0.0, sa["ga"] - h_eq["score"])
                sa["gp"] = max(0.0, sa["gp"] - 1.0)

        # Suavizado Bayesiano (k=4.0 evita distorsiones cuando solo van 5 jornadas)
        k_prior = 4.0
        h_att = (sh["gf"] + k_prior * liga_gf) / (sh["gp"] + k_prior)
        h_def = (sh["ga"] + k_prior * liga_gf) / (sh["gp"] + k_prior)
        a_att = (sa["gf"] + k_prior * liga_gf) / (sa["gp"] + k_prior)
        a_def = (sa["ga"] + k_prior * liga_gf) / (sa["gp"] + k_prior)

        # Ventaja de localía en Champions (~1.12x local / ~0.90x visita)
        lam_h = (h_att * a_def) / liga_gf * 1.12
        lam_a = (a_att * h_def) / liga_gf * 0.90

        # Ajuste suave por calidad relativa en tabla (diferencia de puntos por partido)
        ppg_h = (sh["pts"] / max(1.0, sh["gp"])) if sh["gp"] > 0 else 1.4
        ppg_a = (sa["pts"] / max(1.0, sa["gp"])) if sa["gp"] > 0 else 1.4
        diff_ppg = float(np.clip((ppg_h - ppg_a) * 0.06, -0.14, 0.14))
        lam_h *= (1.0 + diff_ppg)
        lam_a *= (1.0 - diff_ppg)

        fuente_ln = "Modelo IA Champions"
        if j["home_ml"] is not None or j["over_under"] is not None:
            espn_cnt += 1
            fuente_ln = f"En vivo ({j['fuente_odds'] or 'ESPN'})"
            if j["over_under"] is not None:
                tot_ia = lam_h + lam_a
                if tot_ia > 0:
                    fac = (0.70 * tot_ia + 0.30 * float(j["over_under"])) / tot_ia
                    lam_h *= fac
                    lam_a *= fac

        lam_h = float(np.clip(lam_h, 0.45, 3.6))
        lam_a = float(np.clip(lam_a, 0.35, 3.2))
        mat = construir_matriz_ucl(lam_h, lam_a)
        partido_txt = f"{hn} vs {an}"

        vistas_partido[j["partido_filtro"]] = {
            "home": hn, "away": an, "lam_h": lam_h, "lam_a": lam_a,
            "mat": mat, "sh": sh, "sa": sa, "juego": j,
        }

        def agregar(mercado, sel, prob, momio_ref, ref_txt, dist_tipo,
                    es_home=True, direccion="", linea_num=0.0, step_edit=1.0,
                    lado="", opc_eval="", bono=0.0, push_pct=0.0):
            p_pct = round(float(np.clip(prob * 100.0, 4.0, 96.0)), 1)
            picks_all.append({
                "Mercado": mercado, "Seleccion": sel,
                "Partido": partido_txt, "Partido_Filtro": j["partido_filtro"],
                "Hora_CST": j["hora_cst"], "Terminado": j["terminado"],
                "Prob_IA_%": p_pct, "Momio_Ref_Dec": round(float(momio_ref), 2),
                "Fuente_Ref": fuente_ln if mercado in ("1x2 (90 min)", "Goles Totales") else "Modelo IA Champions",
                "Referencia": ref_txt, "Score_IA": round(p_pct + bono, 1),
                "_lam_h": lam_h, "_lam_a": lam_a, "_dist_tipo": dist_tipo,
                "_es_home": es_home, "_dir": direccion, "_linea_num": float(linea_num),
                "_step_edit": float(step_edit), "_lado": lado, "_opc_eval": opc_eval,
                "_push_pct": push_pct, "_game_key": j["game_key"],
                "_hn": hn, "_an": an, "_hs": h_eq["score"], "_as": a_eq["score"],
            })

        # 1. 1x2 (90 min)
        if mat["p_home"] >= mat["p_away"]:
            p_1x2, eq_1x2, opc_1x2, ml_us = mat["p_home"], hn, "HOME", j["home_ml"]
        else:
            p_1x2, eq_1x2, opc_1x2, ml_us = mat["p_away"], an, "AWAY", j["away_ml"]
        if p_1x2 * 100 >= (48.0 if es_normal else 56.0):
            m_dec = americano_a_dec(ml_us) or estimar_momio_casa(p_1x2 * 100)
            agregar(
                "1x2 (90 min)", f"{eq_1x2} gana (90m)", p_1x2, m_dec,
                f"Proy: {hn} {mat['exp_h']:.2f} - {mat['exp_a']:.2f} {an} · Empate: {mat['p_draw']*100:.0f}%",
                "1x2", es_home=(opc_1x2 == "HOME"), opc_eval=opc_1x2, bono=2.5
            )

        # 2. DOBLE OPORTUNIDAD (1X / X2)
        if mat["p_1x"] >= mat["p_x2"]:
            p_do, sel_do, opc_do = mat["p_1x"], f"{hn} o Empate (1X)", "1X"
        else:
            p_do, sel_do, opc_do = mat["p_x2"], f"{an} o Empate (X2)", "X2"
        if p_do * 100 >= (68.0 if es_normal else 73.0):
            agregar(
                "Doble Oportunidad", sel_do, p_do, estimar_momio_casa(p_do * 100, 1.045),
                f"Tabla: {hn} #{sh['rank']} vs {an} #{sa['rank']} · Proy: {mat['exp_h']:.1f}-{mat['exp_a']:.1f}",
                "doble_op", opc_eval=opc_do, bono=1.5 if es_normal else 4.0
            )

        # 3. EMPATE NO ACCIÓN (DNB)
        if mat["p_dnb_home"] >= mat["p_dnb_away"]:
            p_dnb, eq_dnb, opc_dnb = mat["p_dnb_home"], hn, "HOME"
        else:
            p_dnb, eq_dnb, opc_dnb = mat["p_dnb_away"], an, "AWAY"
        if p_dnb * 100 >= (62.0 if es_normal else 68.0):
            agregar(
                "Empate No Acción (DNB)", f"{eq_dnb} (Empate anula)", p_dnb,
                estimar_momio_casa(p_dnb * 100, 1.05),
                f"Prob. sin empate: {p_dnb*100:.1f}% · Empate (anula): {mat['p_draw']*100:.1f}%",
                "dnb", es_home=(opc_dnb == "HOME"), opc_eval=opc_dnb,
                bono=2.5, push_pct=round(mat["p_draw"] * 100, 1)
            )

        # 4. GOLES TOTALES (↑/↓)
        if es_normal:
            ln_tot = 2.5
            po, pu = prob_ou(mat["dist_tot"], "Over", ln_tot), prob_ou(mat["dist_tot"], "Under", ln_tot)
            dir_t, p_tot = ("Over", po) if po >= pu else ("Under", pu)
        else:
            po15 = prob_ou(mat["dist_tot"], "Over", 1.5)
            pu35 = prob_ou(mat["dist_tot"], "Under", 3.5)
            pu45 = prob_ou(mat["dist_tot"], "Under", 4.5)
            # Evita líneas exageradas (>88% que pagan ~1.08x) si hay una mejor en rango 72%-85%
            cands_t = [("Over", 1.5, po15), ("Under", 3.5, pu35), ("Under", 4.5, pu45)]
            dir_t, ln_tot, p_tot = max(cands_t, key=lambda x: x[2] - (0.12 if x[2] > 0.87 else 0.0))
        if p_tot * 100 >= (55.0 if es_normal else 70.0):
            fl = "↑" if dir_t == "Over" else "↓"
            agregar(
                "Goles Totales", f"{fl} {ln_tot:.1f} goles ({dir_t})", p_tot,
                estimar_momio_casa(p_tot * 100),
                f"Total proyectado: {mat['exp_tot']:.2f} goles",
                "total", direccion=dir_t, linea_num=ln_tot, step_edit=1.0, opc_eval=dir_t, bono=2.0
            )

        # 5. AMBOS EQUIPOS ANOTAN (BTTS)
        if mat["p_btts_si"] >= mat["p_btts_no"]:
            p_bt, sel_bt, opc_bt = mat["p_btts_si"], "Ambos anotan: SÍ", "SI"
        else:
            p_bt, sel_bt, opc_bt = mat["p_btts_no"], "Ambos anotan: NO", "NO"
        if p_bt * 100 >= (55.0 if es_normal else 63.0):
            agregar(
                "Ambos Anotan (BTTS)", sel_bt, p_bt, estimar_momio_casa(p_bt * 100),
                f"Proy: {hn} {mat['exp_h']:.2f} / {an} {mat['exp_a']:.2f}",
                "btts", opc_eval=opc_bt, bono=1.5
            )

        # 6. TOTAL DE GOLES POR EQUIPO
        for eq_n, es_h_e, dist_e, exp_e in [(hn, True, mat["dist_h"], mat["exp_h"]), (an, False, mat["dist_a"], mat["exp_a"])]:
            if es_normal:
                ln_e = 1.5
                poe, pue = prob_ou(dist_e, "Over", ln_e), prob_ou(dist_e, "Under", ln_e)
                dir_e, p_e = ("Over", poe) if poe >= pue else ("Under", pue)
            else:
                ce = [
                    ("Over", 0.5, prob_ou(dist_e, "Over", 0.5)),
                    ("Over", 1.5, prob_ou(dist_e, "Over", 1.5)),
                    ("Under", 2.5, prob_ou(dist_e, "Under", 2.5)),
                ]
                dir_e, ln_e, p_e = max(ce, key=lambda x: x[2] - (0.12 if x[2] > 0.87 else 0.0))
            if p_e * 100 >= (57.0 if es_normal else 70.0):
                fl = "↑" if dir_e == "Over" else "↓"
                agregar(
                    "Total Goles Equipo", f"{eq_n} {fl} {ln_e:.1f} goles ({dir_e})", p_e,
                    estimar_momio_casa(p_e * 100),
                    f"{eq_n} proyecta {exp_e:.2f} goles",
                    "team_total", es_home=es_h_e, direccion=dir_e, linea_num=ln_e, step_edit=1.0,
                    opc_eval=dir_e, bono=1.5
                )

        # 7. HÁNDICAP (SPREAD ±1.5)
        cands_sp = [
            (hn, True, -1.5, prob_spread(mat, True, -1.5)),
            (hn, True, +1.5, prob_spread(mat, True, +1.5)),
            (an, False, -1.5, prob_spread(mat, False, -1.5)),
            (an, False, +1.5, prob_spread(mat, False, +1.5)),
        ]
        if es_normal:
            eq_s, es_hs, ln_s, p_s = max(cands_sp, key=lambda x: x[3] - (0.12 if x[2] > 0 else 0.0))
        else:
            eq_s, es_hs, ln_s, p_s = max([c for c in cands_sp if c[2] > 0], key=lambda x: x[3])
        if p_s * 100 >= (54.0 if es_normal else 74.0):
            agregar(
                "Hándicap (Spread)", f"{eq_s} {ln_s:+.1f}", p_s, estimar_momio_casa(p_s * 100),
                f"Proy: {hn} {mat['exp_h']:.2f} - {mat['exp_a']:.2f} {an}",
                "spread", es_home=es_hs, linea_num=ln_s, step_edit=1.0, bono=1.0
            )

        # 8. COMBO SEGURO (Doble Oportunidad + Goles en matriz conjunta)
        lado_fav = "1X" if mat["p_1x"] >= mat["p_x2"] else "X2"
        eq_fav = hn if lado_fav == "1X" else an
        if es_normal:
            p_c1 = prob_combo(mat, lado_fav, "Over", 1.5)
            p_c2 = prob_combo(mat, lado_fav, "Under", 3.5)
            dir_c, ln_c, p_c = ("Over", 1.5, p_c1) if p_c1 >= p_c2 else ("Under", 3.5, p_c2)
        else:
            p_c1 = prob_combo(mat, lado_fav, "Over", 1.5)
            p_c2 = prob_combo(mat, lado_fav, "Under", 4.5)
            dir_c, ln_c, p_c = ("Over", 1.5, p_c1) if p_c1 >= p_c2 else ("Under", 4.5, p_c2)
        if p_c * 100 >= (55.0 if es_normal else 65.0):
            fl = "↑" if dir_c == "Over" else "↓"
            agregar(
                "Combo (Doble Op. + Goles)", f"{eq_fav} ({lado_fav}) y {fl} {ln_c:.1f} goles", p_c,
                estimar_momio_casa(p_c * 100, 1.06),
                f"Correlación exacta · Proy: {mat['exp_h']:.1f}-{mat['exp_a']:.1f}",
                "combo", lado=lado_fav, direccion=dir_c, linea_num=ln_c, step_edit=1.0, bono=2.5
            )

    df_out = pd.DataFrame(picks_all)
    if not df_out.empty:
        reales, estados = [], []
        for _, r in df_out.iterrows():
            if not r["Terminado"] or r["_hs"] is None or r["_as"] is None:
                reales.append("-")
                estados.append("⏳ Pendiente")
                continue

            hs, as_ = int(r["_hs"]), int(r["_as"])
            marc = f"{r['_hn']} {hs} - {as_} {r['_an']}"
            m = r["Mercado"]

            if m == "1x2 (90 min)":
                reales.append(marc)
                res = "HOME" if hs > as_ else ("AWAY" if as_ > hs else "DRAW")
                estados.append("✅ GANADA" if res == r["_opc_eval"] else "❌ PERDIDA")
            elif m == "Doble Oportunidad":
                reales.append(marc)
                ok = (hs >= as_) if r["_opc_eval"] == "1X" else (as_ >= hs)
                estados.append("✅ GANADA" if ok else "❌ PERDIDA")
            elif m == "Empate No Acción (DNB)":
                reales.append(marc)
                if hs == as_:
                    estados.append("⚪ PUSH (Anulada)")
                else:
                    ok = (hs > as_) if r["_opc_eval"] == "HOME" else (as_ > hs)
                    estados.append("✅ GANADA" if ok else "❌ PERDIDA")
            elif m == "Goles Totales":
                tot = hs + as_
                reales.append(f"{tot} goles ({marc})")
                ok = (tot > r["_linea_num"]) if r["_dir"] == "Over" else (tot < r["_linea_num"])
                estados.append("✅ GANADA" if ok else "❌ PERDIDA")
            elif m == "Ambos Anotan (BTTS)":
                reales.append(marc)
                btts = (hs >= 1 and as_ >= 1)
                ok = btts if r["_opc_eval"] == "SI" else (not btts)
                estados.append("✅ GANADA" if ok else "❌ PERDIDA")
            elif m == "Total Goles Equipo":
                g_e = hs if r["_es_home"] else as_
                reales.append(f"Anotó {g_e} ({marc})")
                ok = (g_e > r["_linea_num"]) if r["_dir"] == "Over" else (g_e < r["_linea_num"])
                estados.append("✅ GANADA" if ok else "❌ PERDIDA")
            elif m == "Hándicap (Spread)":
                diff_e = (hs - as_) if r["_es_home"] else (as_ - hs)
                reales.append(f"{marc} ({diff_e:+d})")
                estados.append("✅ GANADA" if (diff_e + float(r["_linea_num"])) > 0 else "❌ PERDIDA")
            elif m == "Combo (Doble Op. + Goles)":
                tot = hs + as_
                reales.append(f"{marc} ({tot} goles)")
                ok_l = (hs >= as_) if r["_lado"] == "1X" else (as_ >= hs)
                ok_g = (tot > r["_linea_num"]) if r["_dir"] == "Over" else (tot < r["_linea_num"])
                estados.append("✅ GANADA" if (ok_l and ok_g) else "❌ PERDIDA")
            else:
                reales.append(marc)
                estados.append("⏳ Pendiente")

        df_out["Dato_Real"] = reales
        df_out["Resultado"] = estados
        df_out = df_out.sort_values(["Score_IA", "Prob_IA_%"], ascending=[False, False]).reset_index(drop=True)

    return df_out, juegos, vistas_partido, espn_cnt


def armar_parlay_ucl(df, num_patas, evitar_mismo_partido, diversificar):
    if df.empty:
        return pd.DataFrame()
    pool = df.sort_values(["Score_IA", "Prob_IA_%"], ascending=[False, False]).copy()

    elegidas, juegos_usados = [], set()
    mercados_cnt, usados_juego = {}, {}
    grupo_res = {"1x2 (90 min)", "Doble Oportunidad", "Empate No Acción (DNB)", "Hándicap (Spread)", "Combo (Doble Op. + Goles)"}

    for pasada in (1, 2):
        for _, row in pool.iterrows():
            if len(elegidas) == num_patas:
                break
            gk, mk = row["_game_key"], row["Mercado"]
            if evitar_mismo_partido and gk in juegos_usados:
                continue
            us_g = usados_juego.get(gk, set())
            if mk in us_g:
                continue
            if mk in grupo_res and any(x in grupo_res for x in us_g):
                continue
            if pasada == 1 and diversificar and mercados_cnt.get(mk, 0) >= 1:
                continue

            elegidas.append(row)
            juegos_usados.add(gk)
            usados_juego.setdefault(gk, set()).add(mk)
            mercados_cnt[mk] = mercados_cnt.get(mk, 0) + 1

    return pd.DataFrame(elegidas)


# --- INTERFAZ WEB CHAMPIONS LEAGUE ---
st.title("IA UEFA Champions League · Parlays y Auditoría")

hoy_mx = (datetime.utcnow() - timedelta(hours=6)).date()

# Si hoy no hubiera jornada de Champions, busca automáticamente la más cercana (hoy, mañana o ayer)
fecha_default = hoy_mx
aviso_fecha = None
if not obtener_partidos_ucl(hoy_mx.strftime("%Y-%m-%d")):
    for off in (1, -1, 2, -2, 7, 14):
        cand = hoy_mx + timedelta(days=off)
        if obtener_partidos_ucl(cand.strftime("%Y-%m-%d")):
            fecha_default = cand
            aviso_fecha = f"Hoy ({hoy_mx.strftime('%Y-%m-%d')}) no hay partidos de Champions; se cargó la jornada más cercana ({cand.strftime('%Y-%m-%d')})."
            break

try:
    api_key_secret = st.secrets.get("ODDS_API_KEY", "")
except Exception:
    api_key_secret = ""

if "ucl_odds_cache" not in st.session_state:
    st.session_state["ucl_odds_cache"] = {}
if "ucl_odds_ver" not in st.session_state:
    st.session_state["ucl_odds_ver"] = 0

with st.sidebar:
    st.header("Jornada y Estilo")
    fecha_sel = st.date_input(
        "Fecha de Champions (Hoy o Ayer para auditar)",
        value=fecha_default,
        min_value=hoy_mx - timedelta(days=90),
        max_value=hoy_mx + timedelta(days=60),
    )
    fecha_str = fecha_sel.strftime("%Y-%m-%d")
    es_pasada = (fecha_sel < hoy_mx)

    perfil_lineas = st.radio(
        "Estilo de líneas",
        ["Normal de Casa (Estándar)", "Ratonero Realista (Más seguro)"],
        index=0,
    )

if aviso_fecha and fecha_sel == fecha_default:
    st.info(aviso_fecha)

df_raw, juegos_dia, vistas_partido, espn_cnt = generar_modelo_ucl(fecha_str, perfil_lineas)

if not juegos_dia:
    st.warning(f"No hay partidos de Champions League programados el **{fecha_str}**. Prueba cambiar la fecha en la barra lateral (ej. martes o miércoles de jornada).")
    st.stop()

hay_pendientes = (not df_raw.empty) and bool((~df_raw["Terminado"]).any())

with st.sidebar:
    st.divider()
    st.header("Seleccionar Partido")
    ocultar_fin = st.checkbox("Ocultar juegos finalizados", value=(not es_pasada) and hay_pendientes)
    df_menu = df_raw[~df_raw["Terminado"]] if (not df_raw.empty and ocultar_fin) else df_raw
    if df_menu.empty:
        df_menu = df_raw

    lista_p = list(dict.fromkeys(df_menu["Partido_Filtro"].tolist())) if not df_menu.empty else []
    partido_sel = st.selectbox("Enfoque de análisis", ["Todos los partidos del día"] + lista_p, index=0)
    es_un_partido = (partido_sel != "Todos los partidos del día")

    st.divider()
    st.header("Mercados Champions (8)")
    mercados_sel = st.multiselect("Incluir en el Parlay IA:", MERCADOS_UCL, default=MERCADOS_UCL)

    st.divider()
    st.header("Configurar Parlay IA")
    num_patas = st.slider("Número de patas", 2, 6, 3)
    diversificar = st.checkbox("Variar mercados en el parlay", value=True)
    evitar_mismo_juego = False if es_un_partido else st.checkbox("Evitar repetir partido (1 pata por juego)", value=True)

    st.divider()
    st.header("Calculadora y Momios")
    formato_momio = st.radio("Formato de momios", ["Decimal (x)", "Americano (+/-)"], index=0)
    monto_apuesta = st.number_input("Monto a jugar ($ MXN)", min_value=10, value=100, step=50)
    odds_api_key = st.text_input(
        "The Odds API Key (Opcional)",
        value=api_key_secret,
        type="password",
        help="Sin clave ya tienes ESPN en vivo + editor manual. Con clave gratis jala 1x2, Totales y BTTS en vivo."
    )

    st.divider()
    if st.button("Refrescar Datos Champions"):
        st.cache_data.clear()
        st.rerun()

df_trabajo = df_raw[~df_raw["Terminado"]].copy() if ocultar_fin else df_raw.copy()
if df_trabajo.empty:
    df_trabajo = df_raw.copy()
if es_un_partido:
    df_trabajo = df_trabajo[df_trabajo["Partido_Filtro"] == partido_sel].copy()
df_picks = df_trabajo[df_trabajo["Mercado"].isin(mercados_sel)].copy()

badge_espn = f" · Momios ESPN en vivo: {espn_cnt} juego(s)" if espn_cnt > 0 else ""
st.caption(f"Fecha: **{fecha_str}** · Partidos Champions: **{len(juegos_dia)}** · Estilo: **{perfil_lineas}**{badge_espn}")

if df_picks.empty:
    st.warning("No quedaron picks con los mercados seleccionados.")
    st.stop()

# --- SECCIÓN 1: PARLAY AUTOMÁTICO CHAMPIONS ---
hay_pend_p = bool((df_picks["Resultado"] == "⏳ Pendiente").any())
st.subheader(
    f"Parlay Recomendado por la IA · Champions ({fecha_str})"
    if hay_pend_p else f"Auditoría del Parlay IA · Champions ({fecha_str})"
)

parlay_ia = armar_parlay_ucl(df_picks, num_patas, evitar_mismo_juego, diversificar)

if hay_pend_p:
    if odds_api_key:
        if st.button("Jalar momios reales Champions (The Odds API)"):
            picks_clv = tuple(
                (r["_hn"], r["_an"], r["Mercado"], r["_opc_eval"], float(r["_linea_num"]))
                for _, r in parlay_ia.iterrows()
                if r["Resultado"] == "⏳ Pendiente"
            )
            res_v, rest, err_a = consultar_the_odds_api_ucl(odds_api_key, picks_clv)
            if err_a:
                st.error(err_a)
            else:
                st.session_state["ucl_odds_cache"] = res_v
                st.session_state["ucl_odds_ver"] += 1
                msg_r = f" (Créditos restantes: {rest})" if rest is not None else ""
                st.success(f"Se cargaron {len(res_v)} momio(s) reales{msg_r}.")
    else:
        st.caption("Ajusta cualquier línea o multiplicador (`x`) que veas en **Draftea o Caliente** y la IA recalcula al instante la probabilidad real y ventaja (+EV).")

odds_cache = st.session_state.get("ucl_odds_cache", {})
ver = st.session_state.get("ucl_odds_ver", 0)

prob_conjunta, cuota_parlay, cuota_efectiva = 1.0, 1.0, 1.0
ganadas_p, perdidas_p, anuladas_p, pendientes_p = 0, 0, 0, 0

for idx, (_, r) in enumerate(parlay_ia.iterrows()):
    res_pata = r["Resultado"]
    es_pend = res_pata.startswith("⏳")

    info_api = odds_cache.get((r["_hn"], r["_an"], r["Mercado"])) if es_pend else None
    dec_default = float(info_api["decimal"]) if info_api else float(r["Momio_Ref_Dec"])
    fuente_lbl = f"En vivo ({info_api['fuente']})" if info_api else r["Fuente_Ref"]
    ln_default = float(info_api["linea"]) if (info_api and info_api["linea"] is not None) else float(r["_linea_num"])

    c1, c2, c3, c4 = st.columns([3.1, 1.4, 1.5, 1.8])

    with c2:
        if es_pend and r["_dist_tipo"] in ("total", "team_total", "spread", "combo"):
            lbl_ln = (
                "Hándicap" if r["_dist_tipo"] == "spread"
                else (f"Goles ({r['_dir']})" if r["_dist_tipo"] in ("total", "team_total", "combo") else "Línea")
            )
            ln_edit = st.number_input(
                lbl_ln, value=float(ln_default), step=float(r["_step_edit"]),
                format="%.1f", key=f"ucl_ln_v{ver}_{fecha_str}_{perfil_lineas}_{idx}_{r['Partido']}_{r['Mercado']}"
            )
            prob_actual = recalcular_prob_ucl(r, ln_edit)
            if r["_dist_tipo"] == "spread":
                eq_s = r["_hn"] if r["_es_home"] else r["_an"]
                sel_mostrar = f"{eq_s} {ln_edit:+.1f}"
            elif r["_dist_tipo"] == "total":
                fl = "↑" if r["_dir"] == "Over" else "↓"
                sel_mostrar = f"{fl} {ln_edit:.1f} goles ({r['_dir']})"
            elif r["_dist_tipo"] == "team_total":
                eq_e = r["_hn"] if r["_es_home"] else r["_an"]
                fl = "↑" if r["_dir"] == "Over" else "↓"
                sel_mostrar = f"{eq_e} {fl} {ln_edit:.1f} goles ({r['_dir']})"
            else:
                eq_f = r["_hn"] if r["_lado"] == "1X" else r["_an"]
                fl = "↑" if r["_dir"] == "Over" else "↓"
                sel_mostrar = f"{eq_f} ({r['_lado']}) y {fl} {ln_edit:.1f} goles"
        else:
            prob_actual = float(r["Prob_IA_%"])
            sel_mostrar = r["Seleccion"]
        st.metric("Prob. IA", f"{prob_actual:.1f}%")

    with c1:
        st.markdown(f"**{idx + 1}. `{r['Mercado']}` · {sel_mostrar}**")
        st.caption(f"{r['Partido']} ({r['Hora_CST']}) · {r['Referencia']} · Fuente: {fuente_lbl}")

    with c3:
        if formato_momio == "Decimal (x)":
            cuota_dec = st.number_input(
                "Momio casa (x)", min_value=1.01, max_value=25.0, value=dec_default,
                step=0.01, format="%.2f",
                key=f"ucl_dec_v{ver}_{fecha_str}_{perfil_lineas}_{idx}_{r['Partido']}_{r['Mercado']}"
            )
        else:
            m_us = st.number_input(
                "Momio casa", value=int(dec_a_americano(dec_default)), step=10,
                key=f"ucl_us_v{ver}_{fecha_str}_{perfil_lineas}_{idx}_{r['Partido']}_{r['Mercado']}"
            )
            cuota_dec = americano_a_dec(m_us) or dec_default

    with c4:
        prob_ia = prob_actual / 100.0
        if es_pend:
            ev_ind = ((prob_ia * cuota_dec) - 1) * 100
            st.metric("Valor (+EV)", f"{ev_ind:+.1f}%", delta="BUEN VALOR" if ev_ind >= 0 else "CARA", delta_color="normal" if ev_ind >= 0 else "inverse")
        else:
            col_d = "normal" if "GANADA" in res_pata else ("inverse" if "PERDIDA" in res_pata else "off")
            st.metric("Resultado Real", r["Dato_Real"], delta=res_pata, delta_color=col_d)

    prob_conjunta *= prob_ia
    cuota_parlay *= cuota_dec
    if "GANADA" in res_pata:
        ganadas_p += 1
        cuota_efectiva *= cuota_dec
    elif "PERDIDA" in res_pata:
        perdidas_p += 1
    elif "PUSH" in res_pata:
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
    nota_v = f" ({anuladas_p} anulada)" if anuladas_p > 0 else ""
    m3.metric("Cobro Real Simulado", f"${cobro_r:,.2f} MXN", delta=f"+${cobro_r - monto_apuesta:,.2f} MXN{nota_v}", delta_color="normal")
    m4.metric("Estado Ticket", "✅ PARLAY GANADO", delta=f"{ganadas_p}/{len(parlay_ia) - anuladas_p} acertadas", delta_color="normal")
else:
    m3.metric("Cobro Estimado", f"${cobro_est:,.2f} MXN", delta=f"Ganancia: +${cobro_est - monto_apuesta:,.2f}", delta_color="off")
    if ganadas_p > 0:
        m4.metric("Estado Ticket", "⏳ VIVO", delta=f"{ganadas_p} ganada(s), {pendientes_p} pendiente(s)", delta_color="off")
    else:
        umbral = 0.25 if perfil_lineas.startswith("Normal") else 0.40
        m4.metric("Veredicto IA", "JUGAR" if (prob_conjunta >= umbral and ev_total >= -3.0) else "REVISAR MOMIOS", delta=f"EV: {ev_total:+.1f}%")

# --- SECCIÓN 2: VISTA ESPEJO COMPLETA POR PARTIDO ---
st.divider()
st.subheader("Vista Completa de Mercados por Partido (Champions)")

juegos_vista = list(vistas_partido.keys())
idx_v = juegos_vista.index(partido_sel) if partido_sel in juegos_vista else 0
jv_sel = st.selectbox("Elige un partido para ver sus probabilidades y momios mínimos +EV:", juegos_vista, index=idx_v)

if jv_sel in vistas_partido:
    vp = vistas_partido[jv_sel]
    hn, an, mat = vp["home"], vp["away"], vp["mat"]
    st.caption(
        f"**{hn} vs {an}** · Tabla Champions: **{hn} (#{vp['sh']['rank']}, {vp['sh']['rec']})** vs "
        f"**{an} (#{vp['sa']['rank']}, {vp['sa']['rec']})** · "
        f"Goles proyectados: **{hn} {mat['exp_h']:.2f} - {mat['exp_a']:.2f} {an}** (Total: **{mat['exp_tot']:.2f}**)"
    )

    def fila_ucl(sec, opc, prob):
        p = round(prob * 100.0, 1)
        return {"Mercado": sec, "Opción": opc, "Prob. IA (%)": p, "Momio Mínimo +EV (x)": f"{round(100.0 / max(1.0, p), 2):.2f}x"}

    filas_esp = [
        fila_ucl("1. 1x2 (90 min)", f"{hn} (Local)", mat["p_home"]),
        fila_ucl("1. 1x2 (90 min)", "Empate", mat["p_draw"]),
        fila_ucl("1. 1x2 (90 min)", f"{an} (Visita)", mat["p_away"]),
        fila_ucl("2. Doble Oportunidad", f"{hn} o Empate (1X)", mat["p_1x"]),
        fila_ucl("2. Doble Oportunidad", f"{an} o Empate (X2)", mat["p_x2"]),
        fila_ucl("3. Empate No Acción (DNB)", f"{hn} DNB (sin empate)", mat["p_dnb_home"]),
        fila_ucl("3. Empate No Acción (DNB)", f"{an} DNB (sin empate)", mat["p_dnb_away"]),
        fila_ucl("4. Goles Totales", "↑ 1.5 goles (Over)", prob_ou(mat["dist_tot"], "Over", 1.5)),
        fila_ucl("4. Goles Totales", "↑ 2.5 goles (Over)", prob_ou(mat["dist_tot"], "Over", 2.5)),
        fila_ucl("4. Goles Totales", "↓ 3.5 goles (Under)", prob_ou(mat["dist_tot"], "Under", 3.5)),
        fila_ucl("5. Ambos Anotan (BTTS)", "SÍ", mat["p_btts_si"]),
        fila_ucl("5. Ambos Anotan (BTTS)", "NO", mat["p_btts_no"]),
        fila_ucl(f"6. Goles {hn}", f"{hn} ↑ 0.5 / ↑ 1.5", prob_ou(mat["dist_h"], "Over", 1.5)),
        fila_ucl(f"6. Goles {an}", f"{an} ↑ 0.5 / ↑ 1.5", prob_ou(mat["dist_a"], "Over", 1.5)),
        fila_ucl("7. Combo Seguro", f"{hn} (1X) y ↑ 1.5 goles", prob_combo(mat, "1X", "Over", 1.5)),
        fila_ucl("7. Combo Seguro", f"{an} (X2) y ↑ 1.5 goles", prob_combo(mat, "X2", "Over", 1.5)),
    ]
    st.dataframe(pd.DataFrame(filas_esp), use_container_width=True, hide_index=True)

# --- SECCIÓN 3: AUDITORÍA Y TABLA GENERAL ---
df_cal = df_picks[df_picks["Resultado"].isin(["✅ GANADA", "❌ PERDIDA"])].copy()
if not df_cal.empty:
    st.divider()
    st.subheader(f"Efectividad Real de la IA · Champions ({fecha_str})")
    df_cal["_ok"] = (df_cal["Resultado"] == "✅ GANADA").astype(int)
    aciertos, tot_eval = int(df_cal["_ok"].sum()), len(df_cal)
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
with st.expander(f"Ver todos los picks generados de la jornada ({len(df_picks)})"):
    cols_v = ["Hora_CST", "Mercado", "Seleccion", "Partido", "Prob_IA_%", "Momio_Ref_Dec", "Dato_Real", "Resultado", "Referencia"]
    st.dataframe(df_picks[cols_v], use_container_width=True, hide_index=True)
