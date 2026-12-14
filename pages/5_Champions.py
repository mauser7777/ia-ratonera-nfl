import unicodedata
import warnings
warnings.filterwarnings("ignore")

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
import requests
import streamlit as st
import pandas as pd
import numpy as np
from scipy.stats import poisson

st.set_page_config(page_title="IA Champions · Parlay, Tarjeta y Libreta L10", layout="wide")

# --- ESTILOS DARK + BARRAS VERDES + LIBRETA RAYADA ---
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
.team-code { font-size: 24px; font-weight: 800; color: #ffffff; letter-spacing: 0.3px; line-height: 1.15; }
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
.pct-txt { font-size: 15px; font-weight: 700; color: #ffffff; text-align: right; padding-top: 6px; }
.ev-pos { font-size: 11px; font-weight: 700; color: #4ade80; text-align: right; }
.ev-neg { font-size: 11px; font-weight: 600; color: #f87171; text-align: right; }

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

.sgp-box {
    background: #1a1d22;
    border: 1px solid #354152;
    border-radius: 14px;
    padding: 14px 18px;
    margin-top: 12px;
}
.sgp-badge {
    display: inline-block;
    background: rgba(56, 189, 248, 0.14);
    border: 1px solid #38bdf8;
    color: #bae6fd;
    font-size: 10px;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 999px;
    text-transform: uppercase;
    margin-right: 6px;
}
.sgp-leg { font-size: 13.5px; color: #e5e7eb; padding: 3px 0; }

.chips-row { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 12px; }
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
    background: #c4b5fd; color: #1e1b2e; font-weight: 800; font-size: 14px;
    width: 48px; height: 48px; border-radius: 10px; display: flex; align-items: center; justify-content: center;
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
.badge-e { background: #ca8a04; color: #fff; font-weight: 700; padding: 1px 7px; border-radius: 5px; font-size: 11px; }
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


def norm_txt(s):
    s = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode("ascii")
    return " ".join(s.lower().replace(".", "").replace("-", " ").split())


def http_get_json(url, params=None, timeout=12):
    r = requests.get(url, params=params, headers=BROWSER_HEADERS, timeout=timeout)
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


def momio_realista_casa(prob_pct, tipo="main"):
    """Curva Power-Vig calibrada a márgenes reales de Draftea / Caliente / Bet Builder."""
    p = float(np.clip(prob_pct / 100.0, 0.04, 0.95))
    gamma = {"main": 0.93, "alt": 0.85, "sgp": 0.81}.get(tipo, 0.90)
    return clamp_cuota(1.0 / min(0.955, p ** gamma))


def kelly_pct_bank(prob_pct, cuota_dec):
    p = float(prob_pct) / 100.0
    b = float(cuota_dec) - 1.0
    if b <= 0.02:
        return 0.0
    f = (p * b - (1.0 - p)) / b
    return round(float(np.clip(f * 0.25 * 100.0, 1.0, 5.0)), 1) if f > 0 else 0.0


def iso_a_fecha_cst(iso_str):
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
        return (dt.replace(tzinfo=None) - timedelta(hours=6)).strftime("%H:%M CST")
    except Exception:
        return "-"


# --- 1. APIS ESPN CHAMPIONS (BLINDADAS CONTRA NULOS + DETECTOR DE JORNADAS) ---
@st.cache_data(ttl=3600, show_spinner=False)
def detectar_fechas_champions(hoy_str):
    hoy_dt = datetime.strptime(hoy_str, "%Y-%m-%d").date()
    ini = (hoy_dt - timedelta(days=35)).strftime("%Y%m%d")
    fin = (hoy_dt + timedelta(days=60)).strftime("%Y%m%d")
    try:
        data = http_get_json(
            "https://site.api.espn.com/apis/site/v2/sports/soccer/uefa.champions/scoreboard",
            params={"dates": f"{ini}-{fin}"},
            timeout=15,
        )
        fechas = sorted({iso_a_fecha_cst(ev.get("date", "")) for ev in data.get("events", []) if ev.get("date")})
        return [f for f in fechas if f]
    except Exception:
        return []


@st.cache_data(ttl=900, show_spinner=False)
def obtener_partidos_ucl(fecha_str):
    try:
        data = http_get_json(
            "https://site.api.espn.com/apis/site/v2/sports/soccer/uefa.champions/scoreboard",
            params={"dates": fecha_str.replace("-", "")},
        )
    except Exception:
        return []

    juegos = []
    for ev in data.get("events", []):
        comp = (ev.get("competitions") or [{}])[0]
        if not isinstance(comp, dict):
            continue
        h_info, a_info = {}, {}
        for c in comp.get("competitors") or []:
            t = c.get("team") if isinstance(c.get("team"), dict) else {}
            sc_raw = c.get("score")
            sc_val = int(sc_raw) if (sc_raw is not None and str(sc_raw).isdigit()) else None
            obj = {
                "id": str(t.get("id", "")),
                "name": t.get("shortDisplayName") or t.get("displayName") or t.get("abbreviation") or "",
                "full": t.get("displayName") or "",
                "abbr": str(t.get("abbreviation") or "").upper()[:4],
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

        # Blindaje completo contra odds nulos en partidos finalizados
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

        prov = od.get("provider") if isinstance(od.get("provider"), dict) else {}

        juegos.append({
            "event_id": str(ev.get("id", "")),
            "home": h_info, "away": a_info,
            "hora_cst": hora_cst,
            "terminado": terminado, "en_vivo": en_vivo,
            "home_ml": americano_a_dec(h_od.get("moneyLine")),
            "away_ml": americano_a_dec(a_od.get("moneyLine")),
            "draw_ml": americano_a_dec(d_od.get("moneyLine")),
            "over_under": ou_val,
            "fuente_odds": prov.get("name", "ESPN") if od else "",
            "game_key": f"UCL_{fecha_str}_{h_info['id']}_{a_info['id']}",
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
        t = ent.get("team") if isinstance(ent.get("team"), dict) else {}
        tid = str(t.get("id", ""))
        smap = {s.get("name"): s.get("value") for s in ent.get("stats", []) if isinstance(s, dict) and s.get("name")}
        gp = float(smap.get("gamesPlayed") or 0.0)
        gf = float(smap.get("pointsFor") or smap.get("goalsFor") or 0.0)
        ga = float(smap.get("pointsAgainst") or smap.get("goalsAgainst") or 0.0)
        pts = int(float(smap.get("points") or 0.0))
        w = int(float(smap.get("wins") or 0.0))
        d = int(float(smap.get("ties") or smap.get("draws") or 0.0))
        l_ = int(float(smap.get("losses") or 0.0))
        rank = int(float(smap.get("rank") or 18))

        info = {"gp": gp, "gf": gf, "ga": ga, "pts": pts, "rank": rank, "rec": f"{w}-{d}-{l_} ({pts} pts)"}
        if tid:
            por_id[tid] = info
        for k_n in (t.get("displayName"), t.get("shortDisplayName"), t.get("abbreviation")):
            if k_n:
                por_nom[norm_txt(k_n)] = info
    return por_id, por_nom


def _fetch_l10_club(team_id, fecha_limite):
    """Trae hasta 10 partidos reales recientes del club (todas las competencias) ANTES de fecha_limite."""
    if not team_id:
        return team_id, []
    urls = [
        f"https://site.api.espn.com/apis/site/v2/sports/soccer/all/teams/{team_id}/schedule",
        f"https://site.api.espn.com/apis/site/v2/sports/soccer/uefa.champions/teams/{team_id}/schedule",
    ]
    for url in urls:
        try:
            data = http_get_json(url, timeout=10)
            juegos = []
            for ev in data.get("events", []):
                comp = (ev.get("competitions") or [{}])[0]
                if not isinstance(comp, dict):
                    continue
                st_type = (comp.get("status") or {}).get("type") or {}
                if not st_type.get("completed"):
                    continue
                gdate = iso_a_fecha_cst(ev.get("date", ""))
                if not gdate or gdate >= fecha_limite:
                    continue

                ht_id, at_id, hn, an, hs, as_ = "", "", "", "", None, None
                for c in comp.get("competitors") or []:
                    t = c.get("team") if isinstance(c.get("team"), dict) else {}
                    sc = c.get("score")
                    sc_v = sc.get("value") if isinstance(sc, dict) else sc
                    if sc_v is None:
                        continue
                    try:
                        sc_i = int(float(sc_v))
                    except Exception:
                        continue
                    nm = t.get("abbreviation") or t.get("shortDisplayName") or ""
                    if c.get("homeAway") == "home":
                        ht_id, hn, hs = str(t.get("id", "")), str(nm), sc_i
                    elif c.get("homeAway") == "away":
                        at_id, an, as_ = str(t.get("id", "")), str(nm), sc_i
                if hs is None or as_ is None:
                    continue

                es_home = (ht_id == str(team_id))
                gf = hs if es_home else as_
                ga = as_ if es_home else hs
                rival = an if es_home else hn
                res = "G" if gf > ga else ("E" if gf == ga else "P")
                juegos.append({
                    "date": gdate,
                    "es_home": es_home,
                    "rival_txt": f"vs {rival}" if es_home else f"@ {rival}",
                    "gf": gf, "ga": ga,
                    "dif": gf - ga, "tot": gf + ga,
                    "res": res,
                    "btts": (gf >= 1 and ga >= 1),
                })
            juegos.sort(key=lambda x: x["date"], reverse=True)
            if juegos:
                return team_id, juegos[:10]
        except Exception:
            continue
    return team_id, []


@st.cache_data(ttl=1800, show_spinner="Descargando últimos 10 partidos reales de cada club...")
def cargar_l10_clubes(ids_tuple, fecha_str):
    res = {}
    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(_fetch_l10_club, tid, fecha_str) for tid in ids_tuple]
        for f in as_completed(futs):
            tid, logs = f.result()
            res[tid] = logs
    return res


# --- 2. MODELO POISSON BIVARIADO + DIXON-COLES (MATRIZ 9x9 EXACTA) ---
def construir_matriz_ucl(lam_h, lam_a, rho=-0.07):
    max_g = 9
    g = np.arange(max_g + 1)
    mat = np.outer(poisson.pmf(g, max(0.25, lam_h)), poisson.pmf(g, max(0.25, lam_a)))
    mat[0, 0] *= max(0.2, 1.0 - lam_h * lam_a * rho)
    mat[0, 1] *= max(0.2, 1.0 + lam_h * rho)
    mat[1, 0] *= max(0.2, 1.0 + lam_a * rho)
    mat[1, 1] *= max(0.2, 1.0 - rho)
    mat /= mat.sum()

    def p_cond(fn):
        s_p = sum(float(mat[h, a]) for h in range(max_g + 1) for a in range(max_g + 1) if fn(h, a))
        return round(float(np.clip(s_p * 100.0, 2.0, 96.0)), 1)

    p_h = p_cond(lambda h, a: h > a)
    p_d = p_cond(lambda h, a: h == a)
    p_a = round(max(2.0, 100.0 - p_h - p_d), 1)
    p_dnb_h = round(float(np.clip((p_h / max(1.0, p_h + p_a)) * 100.0, 5.0, 95.0)), 1)
    p_dnb_a = round(100.0 - p_dnb_h, 1)

    exp_h = sum(h * float(mat[h, :].sum()) for h in range(max_g + 1))
    exp_a = sum(a * float(mat[:, a].sum()) for a in range(max_g + 1))

    return {
        "mat": mat, "p_cond": p_cond,
        "p_h": p_h, "p_d": p_d, "p_a": p_a,
        "p_1x": round(min(96.0, p_h + p_d), 1),
        "p_x2": round(min(96.0, p_a + p_d), 1),
        "p_dnb_h": p_dnb_h, "p_dnb_a": p_dnb_a,
        "p_btts_si": p_cond(lambda h, a: h >= 1 and a >= 1),
        "p_btts_no": p_cond(lambda h, a: h == 0 or a == 0),
        "exp_h": exp_h, "exp_a": exp_a, "exp_tot": exp_h + exp_a,
    }


# --- 3. LIBRETA L10 FÚTBOL ---
def analizar_libreta_ucl(logs, linea_tot=2.5):
    if not logs:
        return None
    n = len(logs)
    wins = sum(1 for x in logs if x["res"] == "G")
    draws = sum(1 for x in logs if x["res"] == "E")
    losses = n - wins - draws

    # Racha actual (victorias, invicto o derrotas)
    racha_g, racha_inv, racha_p = 0, 0, 0
    for x in logs:
        if x["res"] == "G":
            racha_g += 1
        else:
            break
    for x in logs:
        if x["res"] in ("G", "E"):
            racha_inv += 1
        else:
            break
    for x in logs:
        if x["res"] == "P":
            racha_p += 1
        else:
            break

    hg = [x for x in logs if x["es_home"]]
    ag = [x for x in logs if not x["es_home"]]
    gf_sum = sum(x["gf"] for x in logs)
    ga_sum = sum(x["ga"] for x in logs)
    return {
        "n": n, "wins": wins, "draws": draws, "losses": losses,
        "racha_g": racha_g, "racha_inv": racha_inv, "racha_p": racha_p,
        "home_w": sum(1 for x in hg if x["res"] == "G"), "home_inv": sum(1 for x in hg if x["res"] != "P"), "home_n": len(hg),
        "away_w": sum(1 for x in ag if x["res"] == "G"), "away_inv": sum(1 for x in ag if x["res"] != "P"), "away_n": len(ag),
        "over_cnt": sum(1 for x in logs if x["tot"] > linea_tot),
        "over15_cnt": sum(1 for x in logs if x["tot"] >= 2),
        "btts_cnt": sum(1 for x in logs if x["btts"]),
        "anoto_2m": sum(1 for x in logs if x["gf"] >= 2),
        "arco_0": sum(1 for x in logs if x["ga"] == 0),
        "gf_sum": gf_sum, "ga_sum": ga_sum, "dif_sum": gf_sum - ga_sum, "tot_sum": gf_sum + ga_sum,
        "gf_avg": gf_sum / n, "ga_avg": ga_sum / n, "dif_avg": (gf_sum - ga_sum) / n,
        "tot_avg": (gf_sum + ga_sum) / n,
        "gf_l3": sum(x["gf"] for x in logs[:3]) / min(3, n),
    }


def render_libreta_ucl_html(h_info, a_info, logs_eq, eq_info, es_h_sel, linea_tot, patrones):
    st_eq = analizar_libreta_ucl(logs_eq, linea_tot)
    if not st_eq:
        return "<div class='libreta-card'>Sin historial reciente disponible en ESPN para este club.</div>"
    n = st_eq["n"]
    pat_html = "".join(f"<div style='margin:2px 0;'>{p}</div>" for p in patrones) if patrones else "<div style='color:#c7bfb3;'>Partido parejo sin tendencia extrema dominante.</div>"

    bullets = []
    if st_eq["racha_g"] >= 2:
        bullets.append(f"Viene de <span class='hl-green'>{st_eq['racha_g']} victorias seguidas</span>.")
    elif st_eq["racha_inv"] >= 4:
        bullets.append(f"Suma <span class='hl-green'>{st_eq['racha_inv']} partidos seguidos sin perder</span>.")
    elif st_eq["racha_p"] >= 2:
        bullets.append(f"Viene de <span class='hl-pink'>{st_eq['racha_p']} derrotas seguidas</span>.")

    rec_str = f"{st_eq['wins']}G-{st_eq['draws']}E-{st_eq['losses']}P"
    if st_eq["wins"] >= 6:
        rec_html = f"<span class='hl-green'>{rec_str}</span>"
    elif st_eq["losses"] >= 5:
        rec_html = f"<span class='hl-pink'>{rec_str}</span>"
    else:
        rec_html = f"<b>{rec_str}</b>"
    bullets.append(f"Récord en los últimos {n} oficiales: {rec_html}.")

    if st_eq["home_n"] > 0:
        if st_eq["home_inv"] / st_eq["home_n"] >= 0.8:
            bullets.append(f"En casa: <span class='hl-yellow'>{st_eq['home_w']} ganados ({st_eq['home_inv']}/{st_eq['home_n']} sin perder)</span>.")
        else:
            bullets.append(f"En casa: {st_eq['home_w']} de {st_eq['home_n']} ganados.")
    if st_eq["away_n"] > 0:
        if st_eq["away_inv"] / st_eq["away_n"] >= 0.75:
            bullets.append(f"De visita: <span class='hl-yellow'>{st_eq['away_w']} ganados ({st_eq['away_inv']}/{st_eq['away_n']} sin perder)</span>.")
        else:
            bullets.append(f"De visita: {st_eq['away_w']} de {st_eq['away_n']} ganados.")

    bullets.append(f"{st_eq['over_cnt']} de {n} pasaron de {linea_tot:.1f} goles ({st_eq['over15_cnt']}/{n} con 2+ goles).")
    if st_eq["btts_cnt"] >= 6:
        bullets.append(f"<span class='hl-yellow'>Ambos anotaron en {st_eq['btts_cnt']} de {n}</span> partidos.")
    if st_eq["anoto_2m"] >= 6:
        bullets.append(f"<span class='hl-green'>Anotó 2 o más goles en {st_eq['anoto_2m']} de {n}</span>.")
    if st_eq["arco_0"] >= 4:
        bullets.append(f"<span class='hl-green'>Dejó su portería en cero en {st_eq['arco_0']} de {n}</span>.")

    dl3 = st_eq["gf_l3"] - st_eq["gf_avg"]
    if dl3 >= 0.5:
        bullets.append(f"Ofensiva <span class='hl-yellow'>en alza</span>: {st_eq['gf_l3']:.1f} goles en los últimos 3 contra {st_eq['gf_avg']:.1f} de promedio.")
    elif dl3 <= -0.5:
        bullets.append(f"Ofensiva <span class='hl-pink'>a la baja</span>: {st_eq['gf_l3']:.1f} goles en los últimos 3 contra {st_eq['gf_avg']:.1f} de promedio.")
    bullets.append(f"Promedio: anota <b>{st_eq['gf_avg']:.2f}</b> y permite <b>{st_eq['ga_avg']:.2f}</b> goles.")

    rows_html = []
    for i, g in enumerate(logs_eq):
        jl = "Último" if i == 0 else f"Hace {i + 1}"
        rb = "<span class='badge-g'>G</span>" if g["res"] == "G" else ("<span class='badge-e'>E</span>" if g["res"] == "E" else "<span class='badge-p'>P</span>")
        dc = f"<span class='badge-y'>{g['dif']:+d}</span>" if abs(g["dif"]) <= 1 else f"{g['dif']:+d}"
        tc = f"<span class='badge-y'>{g['tot']}</span>" if g["tot"] > linea_tot else f"{g['tot']}"
        rows_html.append(f"<tr><td>{jl}</td><td>{g['rival_txt']}</td><td>{rb}</td><td>{g['gf']}-{g['ga']}</td><td>{dc}</td><td>{tc}</td></tr>")

    rol_txt = "Local" if es_h_sel else "Visita"
    bullets_html = "".join(f"<div class='lib-bullet'>✎ {b}</div>" for b in bullets)
    tabla_html = "".join(rows_html)

    return (
        f"<div class='libreta-card'>"
        f"<div class='lib-title'>📒 Libreta · {h_info['name']} vs {a_info['name']}</div>"
        f"<div class='lib-sub'>Últimos {n} partidos oficiales reales de cada club. Línea total usada: {linea_tot:.1f} goles.</div>"
        f"<div class='lib-repeat'><div class='lib-repeat-hdr'>Lo que se repite en este partido</div>{pat_html}</div>"
        f"<div class='lib-team-hdr'><div class='lib-avatar'>{eq_info['abbr'] or eq_info['name'][:3].upper()}</div>"
        f"<div><div class='lib-team-name'>{eq_info['full'] or eq_info['name']}</div>"
        f"<div class='lib-sub' style='margin:0;'>{rol_txt} · últimos {n} partidos oficiales</div></div></div>"
        f"{bullets_html}"
        f"<div class='lib-legend'><span class='hl-yellow'>amarillo</span> = patrón / pasa {linea_tot:.1f} goles / partido cerrado (≤1 gol) &nbsp; "
        f"<span class='hl-green'>verde</span> = racha positiva &nbsp; <span class='hl-pink'>rosa</span> = racha negativa</div>"
        f"<table class='lib-table'><thead><tr><th>Juego</th><th>Rival</th><th>Res.</th><th>Marcador</th><th>Dif.</th><th>Total</th></tr></thead>"
        f"<tbody>{tabla_html}"
        f"<tr class='lib-foot-row'><td colspan='3'>SUMA {n} juegos</td><td>{st_eq['gf_sum']}-{st_eq['ga_sum']}</td><td>{st_eq['dif_sum']:+d}</td><td>{st_eq['tot_sum']}</td></tr>"
        f"<tr><td colspan='3' style='color:#c7bfb3;'>Promedio por juego</td><td>{st_eq['gf_avg']:.2f}-{st_eq['ga_avg']:.2f}</td><td>{st_eq['dif_avg']:+.2f}</td><td>{st_eq['tot_avg']:.2f}</td></tr>"
        f"</tbody></table><div class='lib-note'>Resultados reales oficiales anteriores a la fecha seleccionada. Son tendencias, no garantías: úsalas junto con alineaciones y cuota justa.</div></div>"
    )


def evaluar_pick_ucl(m, j):
    if not j["terminado"] or j["home"]["score"] is None or j["away"]["score"] is None:
        return None, None
    hs, as_ = int(j["home"]["score"]), int(j["away"]["score"])
    marc = f"{j['home']['name']} {hs}-{as_} {j['away']['name']}"
    k, v = m.get("eval_key", ""), m.get("eval_val", 0.0)

    if k == "1": ok = hs > as_
    elif k == "X": ok = hs == as_
    elif k == "2": ok = as_ > hs
    elif k == "1X": ok = hs >= as_
    elif k == "X2": ok = as_ >= hs
    elif k == "dnb_h":
        return ("⚪ PUSH" if hs == as_ else ("✅ GANADA" if hs > as_ else "❌ PERDIDA")), marc
    elif k == "dnb_a":
        return ("⚪ PUSH" if hs == as_ else ("✅ GANADA" if as_ > hs else "❌ PERDIDA")), marc
    elif k == "over_tot": ok = (hs + as_) > float(v)
    elif k == "under_tot": ok = (hs + as_) < float(v)
    elif k == "btts_si": ok = (hs >= 1 and as_ >= 1)
    elif k == "btts_no": ok = (hs == 0 or as_ == 0)
    elif k == "h_over": ok = hs > float(v)
    elif k == "h_under": ok = hs < float(v)
    elif k == "a_over": ok = as_ > float(v)
    elif k == "a_under": ok = as_ < float(v)
    elif k == "sp_h": ok = (hs - as_ + float(v)) > 0
    elif k == "sp_a": ok = (as_ - hs + float(v)) > 0
    elif k == "combo":
        lado, dir_g, ln_g = v
        ok_l = (hs >= as_) if lado == "1X" else (as_ >= hs)
        ok_g = ((hs + as_) > ln_g) if dir_g == "Over" else ((hs + as_) < ln_g)
        ok = ok_l and ok_g
    else:
        return None, marc
    return ("✅ GANADA" if ok else "❌ PERDIDA"), marc


def evaluar_sgp_ucl(sgp_legs, j):
    if not j["terminado"] or j["home"]["score"] is None or j["away"]["score"] is None:
        return None
    hs, as_ = int(j["home"]["score"]), int(j["away"]["score"])
    ok_all = all(lg["fn"](hs, as_) for lg in sgp_legs)
    return "✅ SGP GANADO" if ok_all else "❌ SGP PERDIDO"


# --- ESTADO DEL BOLETO CHAMPIONS ---
if "ucl_boleto" not in st.session_state:
    st.session_state["ucl_boleto"] = []

hoy_mx = (datetime.utcnow() - timedelta(hours=6)).date()
hoy_str = hoy_mx.strftime("%Y-%m-%d")
fechas_ucl = detectar_fechas_champions(hoy_str)

# Elegir fecha default inteligente: próxima jornada si existe pronto, si no la más reciente para auditar
fecha_default = hoy_str
if fechas_ucl:
    futuras = [f for f in fechas_ucl if f >= hoy_str]
    pasadas = [f for f in fechas_ucl if f < hoy_str]
    if futuras and (datetime.strptime(futuras[0], "%Y-%m-%d").date() - hoy_mx).days <= 14:
        fecha_default = futuras[0]
    elif pasadas:
        fecha_default = pasadas[-1]
    elif futuras:
        fecha_default = futuras[0]

with st.sidebar:
    st.header("Configuración Champions")
    if fechas_ucl:
        idx_f = fechas_ucl.index(fecha_default) if fecha_default in fechas_ucl else len(fechas_ucl) - 1
        fecha_str = st.selectbox(
            "Jornada de Champions",
            fechas_ucl,
            index=idx_f,
            format_func=lambda f: f"{f} (HOY)" if f == hoy_str else (f"{f} (Pasada - Auditar)" if f < hoy_str else f"{f} (Próxima)")
        )
    else:
        fecha_sel = st.date_input("Fecha de Champions", value=hoy_mx)
        fecha_str = fecha_sel.strftime("%Y-%m-%d")

    es_pasada = (fecha_str < hoy_str)
    modo_pick = st.radio(
        "Estrategia IA",
        ["Alta Probabilidad (72%–84% real)", "Normal de Casa (50%–70%)"],
        index=0,
    )
    es_alta_prob = modo_pick.startswith("Alta Probabilidad")
    num_patas_auto = st.slider("Patas en Parlay Automático", 2, 5, 3)
    patas_sgp = st.radio("Patas en Parlay por Partido (SGP)", [2, 3], index=1, horizontal=True)
    bank_total = st.number_input("Tu Bankroll ($ MXN)", min_value=100, value=1000, step=100)

    if st.button("Actualizar datos Champions"):
        st.cache_data.clear()
        st.rerun()

    st.divider()
    st.subheader(f"🧾 Tu Boleto Champions ({len(st.session_state['ucl_boleto'])})")
    if st.session_state["ucl_boleto"]:
        pt, ct = 1.0, 1.0
        for bi, b in enumerate(st.session_state["ucl_boleto"]):
            pt *= (b["prob"] / 100.0)
            ct *= b["cuota"]
            st.caption(f"**{bi+1}. {b['partido']}**  \n{b['pick']} ({b['prob']:.1f}% @ `{b['cuota']:.2f}x`)")
        ev_b = ((pt * ct) - 1.0) * 100.0
        ks_b = kelly_pct_bank(pt * 100, ct)
        st.metric("Cuota Parlay", f"{ct:.2f}x", delta=f"Prob real: {pt*100:.1f}%")
        st.metric("Valor (+EV)", f"{ev_b:+.1f}%", delta=f"Sugerido: ${bank_total * ks_b / 100:,.0f} MXN" if ks_b > 0 else "Cuota justa/cara")
        if st.button("Limpiar boleto Champions"):
            st.session_state["ucl_boleto"] = []
            st.rerun()
    else:
        st.caption("Usa `＋`, `＋ Boleto SGP` o `Pasar Parlay al Boleto` para armar tu ticket.")

# --- CARGA DE JORNADA, STANDINGS Y L10 REAL ---
juegos_dia = obtener_partidos_ucl(fecha_str)
if not juegos_dia:
    st.warning(f"No hay partidos de UEFA Champions League para el **{fecha_str}**. Elige otra jornada en la barra lateral.")
    st.stop()

st_id, st_nom = obtener_standings_ucl()
if st_id:
    tot_gf = sum(v["gf"] for v in st_id.values())
    tot_gp = max(1.0, sum(v["gp"] for v in st_id.values()))
    liga_gf = float(np.clip(tot_gf / tot_gp, 1.30, 1.85))
else:
    liga_gf = 1.56

ids_unicos = tuple(sorted({j["home"]["id"] for j in juegos_dia if j["home"]["id"]} | {j["away"]["id"] for j in juegos_dia if j["away"]["id"]}))
l10_map = cargar_l10_clubes(ids_unicos, fecha_str)


def buscar_st(info_eq):
    s = st_id.get(info_eq["id"]) or st_nom.get(norm_txt(info_eq["full"])) or st_nom.get(norm_txt(info_eq["name"]))
    return dict(s) if s else {"gp": 0.0, "gf": 0.0, "ga": 0.0, "pts": 0, "rank": 18, "rec": "Sin tabla"}


# --- PROCESAR CADA PARTIDO DE CHAMPIONS ---
partidos_analizados = []
candidatos_parlay = []

for j in juegos_dia:
    h_eq, a_eq = j["home"], j["away"]
    hn, an = h_eq["name"], a_eq["name"]
    sh, sa = buscar_st(h_eq), buscar_st(a_eq)

    # Auditoría limpia: descontar goles de este mismo juego si ya terminó hace pocos días
    f_dt = datetime.strptime(fecha_str, "%Y-%m-%d").date()
    if j["terminado"] and f_dt >= (hoy_mx - timedelta(days=10)) and h_eq["score"] is not None and a_eq["score"] is not None:
        if sh["gp"] >= 1:
            sh["gf"] = max(0.0, sh["gf"] - h_eq["score"])
            sh["ga"] = max(0.0, sh["ga"] - a_eq["score"])
            sh["gp"] = max(0.0, sh["gp"] - 1.0)
        if sa["gp"] >= 1:
            sa["gf"] = max(0.0, sa["gf"] - a_eq["score"])
            sa["ga"] = max(0.0, sa["ga"] - h_eq["score"])
            sa["gp"] = max(0.0, sa["gp"] - 1.0)

    logs_h = l10_map.get(h_eq["id"], [])
    logs_a = l10_map.get(a_eq["id"], [])
    lh = analizar_libreta_ucl(logs_h, 2.5)
    la = analizar_libreta_ucl(logs_a, 2.5)

    # Suavizado Bayesiano Champions + mezcla con forma oficial L10 (35%)
    k_pr = 4.0
    h_att_ucl = (sh["gf"] + k_pr * liga_gf) / (sh["gp"] + k_pr)
    h_def_ucl = (sh["ga"] + k_pr * liga_gf) / (sh["gp"] + k_pr)
    a_att_ucl = (sa["gf"] + k_pr * liga_gf) / (sa["gp"] + k_pr)
    a_def_ucl = (sa["ga"] + k_pr * liga_gf) / (sa["gp"] + k_pr)

    h_att = 0.65 * h_att_ucl + 0.35 * (lh["gf_avg"] if lh else h_att_ucl)
    h_def = 0.65 * h_def_ucl + 0.35 * (lh["ga_avg"] if lh else h_def_ucl)
    a_att = 0.65 * a_att_ucl + 0.35 * (la["gf_avg"] if la else a_att_ucl)
    a_def = 0.65 * a_def_ucl + 0.35 * (la["ga_avg"] if la else a_def_ucl)

    lam_h = (h_att * a_def) / liga_gf * 1.12
    lam_a = (a_att * h_def) / liga_gf * 0.90

    ppg_h = (sh["pts"] / max(1.0, sh["gp"])) if sh["gp"] > 0 else 1.4
    ppg_a = (sa["pts"] / max(1.0, sa["gp"])) if sa["gp"] > 0 else 1.4
    diff_ppg = float(np.clip((ppg_h - ppg_a) * 0.06, -0.14, 0.14))
    lam_h *= (1.0 + diff_ppg)
    lam_a *= (1.0 - diff_ppg)

    fuente_odds = "Modelo IA Champions"
    if j["home_ml"] or j["over_under"]:
        fuente_odds = f"En vivo ({j['fuente_odds'] or 'ESPN'})"
        if j["over_under"]:
            tot_raw = lam_h + lam_a
            if tot_raw > 0:
                fac = (0.70 * tot_raw + 0.30 * float(j["over_under"])) / tot_raw
                lam_h *= fac
                lam_a *= fac

    lam_h = float(np.clip(lam_h, 0.45, 3.5))
    lam_a = float(np.clip(lam_a, 0.35, 3.1))
    mat = construir_matriz_ucl(lam_h, lam_a)
    pc = mat["p_cond"]

    fav_h = mat["p_h"] >= mat["p_a"]
    fav_n, dog_n = (hn, an) if fav_h else (an, hn)
    lado_fav = "1X" if fav_h else "X2"

    p_o25 = pc(lambda h, a: (h + a) >= 3)
    p_u25 = round(100.0 - p_o25, 1)
    p_o15 = pc(lambda h, a: (h + a) >= 2)
    p_u35 = pc(lambda h, a: (h + a) <= 3)
    p_h_o15 = pc(lambda h, a: h >= 2)
    p_a_o15 = pc(lambda h, a: a >= 2)
    p_h_o05 = pc(lambda h, a: h >= 1)
    p_a_o05 = pc(lambda h, a: a >= 1)
    p_sp_fav_m15 = pc(lambda h, a: (h - a) >= 2 if fav_h else (a - h) >= 2)
    p_combo_o15 = pc(lambda h, a: ((h >= a) if fav_h else (a >= h)) and (h + a) >= 2)

    mercados_main = [
        {"label": f"{hn} gana (1)", "prob": mat["p_h"], "cuota_est": j["home_ml"] or momio_realista_casa(mat["p_h"], "main"), "eval_key": "1", "eval_val": 0},
        {"label": "Empate (X)", "prob": mat["p_d"], "cuota_est": j["draw_ml"] or momio_realista_casa(mat["p_d"], "main"), "eval_key": "X", "eval_val": 0},
        {"label": f"{an} gana (2)", "prob": mat["p_a"], "cuota_est": j["away_ml"] or momio_realista_casa(mat["p_a"], "main"), "eval_key": "2", "eval_val": 0},
        {"label": f"{hn} o Empate (1X)", "prob": mat["p_1x"], "cuota_est": momio_realista_casa(mat["p_1x"], "alt"), "eval_key": "1X", "eval_val": 0},
        {"label": f"{an} o Empate (X2)", "prob": mat["p_x2"], "cuota_est": momio_realista_casa(mat["p_x2"], "alt"), "eval_key": "X2", "eval_val": 0},
        {"label": "Over 2.5 goles", "prob": p_o25, "cuota_est": momio_realista_casa(p_o25, "main"), "eval_key": "over_tot", "eval_val": 2.5},
        {"label": "Under 2.5 goles", "prob": p_u25, "cuota_est": momio_realista_casa(p_u25, "main"), "eval_key": "under_tot", "eval_val": 2.5},
        {"label": "Ambos anotan: SÍ (BTTS)", "prob": mat["p_btts_si"], "cuota_est": momio_realista_casa(mat["p_btts_si"], "main"), "eval_key": "btts_si", "eval_val": 0},
    ]

    mercados_extra = [
        {"label": f"{hn} Empate No Acción (DNB)", "prob": mat["p_dnb_h"], "cuota_est": momio_realista_casa(mat["p_dnb_h"], "alt"), "eval_key": "dnb_h", "eval_val": 0, "tag": "EMPATE ANULA (DNB)"},
        {"label": f"{an} Empate No Acción (DNB)", "prob": mat["p_dnb_a"], "cuota_est": momio_realista_casa(mat["p_dnb_a"], "alt"), "eval_key": "dnb_a", "eval_val": 0, "tag": "EMPATE ANULA (DNB)"},
        {"label": "Over 1.5 goles (Alt)", "prob": p_o15, "cuota_est": momio_realista_casa(p_o15, "alt"), "eval_key": "over_tot", "eval_val": 1.5, "tag": "ALTA PROB · TOTAL ALT"},
        {"label": "Under 3.5 goles (Alt)", "prob": p_u35, "cuota_est": momio_realista_casa(p_u35, "alt"), "eval_key": "under_tot", "eval_val": 3.5, "tag": "ALTA PROB · UNDER ALT"},
        {"label": "Ambos anotan: NO", "prob": mat["p_btts_no"], "cuota_est": momio_realista_casa(mat["p_btts_no"], "main"), "eval_key": "btts_no", "eval_val": 0, "tag": "AMBOS ANOTAN"},
        {"label": f"{hn} ↑ 0.5 goles (Anota)", "prob": p_h_o05, "cuota_est": momio_realista_casa(p_h_o05, "alt"), "eval_key": "h_over", "eval_val": 0.5, "tag": "GOLES EQUIPO"},
        {"label": f"{an} ↑ 0.5 goles (Anota)", "prob": p_a_o05, "cuota_est": momio_realista_casa(p_a_o05, "alt"), "eval_key": "a_over", "eval_val": 0.5, "tag": "GOLES EQUIPO"},
        {"label": f"{hn} ↑ 1.5 goles", "prob": p_h_o15, "cuota_est": momio_realista_casa(p_h_o15, "main"), "eval_key": "h_over", "eval_val": 1.5, "tag": "GOLES EQUIPO"},
        {"label": f"{an} ↑ 1.5 goles", "prob": p_a_o15, "cuota_est": momio_realista_casa(p_a_o15, "main"), "eval_key": "a_over", "eval_val": 1.5, "tag": "GOLES EQUIPO"},
        {"label": f"{fav_n} -1.5 (Hándicap)", "prob": p_sp_fav_m15, "cuota_est": momio_realista_casa(p_sp_fav_m15, "main"), "eval_key": "sp_h" if fav_h else "sp_a", "eval_val": -1.5, "tag": "HÁNDICAP"},
        {"label": f"{fav_n} ({lado_fav}) y ↑ 1.5 goles", "prob": p_combo_o15, "cuota_est": momio_realista_casa(p_combo_o15, "sgp"), "eval_key": "combo", "eval_val": (lado_fav, "Over", 1.5), "tag": "COMBO SEGURO"},
    ]

    # Same-Game Parlay (Crea tu Apuesta) exacto sobre la matriz 9x9
    sgp_defs = []
    if es_alta_prob:
        sgp_defs.append((f"{fav_n} o Empate ({lado_fav})", lambda h, a, fh=fav_h: (h >= a) if fh else (a >= h)))
        if mat["exp_tot"] >= 2.35:
            sgp_defs.append(("Over 1.5 goles", lambda h, a: (h + a) >= 2))
            sgp_defs.append((f"{fav_n} ↑ 0.5 goles", lambda h, a, fh=fav_h: (h >= 1) if fh else (a >= 1)))
        else:
            sgp_defs.append(("Under 3.5 goles", lambda h, a: (h + a) <= 3))
            sgp_defs.append((f"{dog_n} ↓ 1.5 goles", lambda h, a, fh=fav_h: (a <= 1) if fh else (h <= 1)))
    else:
        if max(mat["p_h"], mat["p_a"]) >= 48.0:
            sgp_defs.append((f"{fav_n} gana (90m)", lambda h, a, fh=fav_h: (h > a) if fh else (a > h)))
        else:
            sgp_defs.append((f"{fav_n} o Empate ({lado_fav})", lambda h, a, fh=fav_h: (h >= a) if fh else (a >= h)))
        if mat["exp_tot"] >= 2.65:
            sgp_defs.append(("Over 2.5 goles", lambda h, a: (h + a) >= 3))
            sgp_defs.append((f"{fav_n} ↑ 1.5 goles", lambda h, a, fh=fav_h: (h >= 2) if fh else (a >= 2)))
        else:
            sgp_defs.append(("Under 3.5 goles", lambda h, a: (h + a) <= 3))
            sgp_defs.append((f"{dog_n} ↓ 1.5 goles", lambda h, a, fh=fav_h: (a <= 1) if fh else (h <= 1)))

    sgp_use = sgp_defs[:patas_sgp]
    sgp_legs = [{"label": lbl, "prob": pc(fn), "fn": fn} for lbl, fn in sgp_use]
    sgp_prob = pc(lambda h, a, fns=[fn for _, fn in sgp_use]: all(f(h, a) for f in fns))
    sgp_cuota = momio_realista_casa(sgp_prob, "sgp")

    # Apuesta sugerida del partido
    if es_alta_prob:
        pool_seg = [
            mercados_main[3], mercados_main[4],  # 1X, X2
            mercados_extra[2], mercados_extra[3],  # Over 1.5, Under 3.5
            mercados_extra[0], mercados_extra[1],  # DNB
        ]
        cands = [m for m in pool_seg if 70.0 <= m["prob"] <= 85.0]
        pick_sug = max(cands, key=lambda x: x["prob"] - (10.0 if x["prob"] > 85.0 else 0.0)) if cands else mercados_main[3 if fav_h else 4]
        tag_sug = pick_sug.get("tag", "ALTA PROBABILIDAD · CHAMPIONS")
    else:
        if max(mat["p_h"], mat["p_a"]) >= 50.0:
            pick_sug = mercados_main[0] if fav_h else mercados_main[2]
            tag_sug = "PICK PRINCIPAL · 1X2 (90 MIN)"
        else:
            pick_sug = mercados_extra[0] if fav_h else mercados_extra[1]
            tag_sug = "PICK PRINCIPAL · EMPATE ANULA (DNB)"

    cuota_min = round(cuota_justa(pick_sug["prob"]) * 1.03, 2)
    desc_sug = (
        f"Proyección Dixon-Coles: {hn} {mat['exp_h']:.2f} - {mat['exp_a']:.2f} {an} (Total {mat['exp_tot']:.2f} goles · Empate {mat['p_d']:.0f}%). "
        f"Juégala derecha o en parlay corto solo si tu casa paga {cuota_min:.2f} o más."
    )

    # Patrones Libreta L10
    patrones = []
    if lh and lh["home_n"] >= 3 and lh["home_inv"] / lh["home_n"] >= 0.8:
        patrones.append(f"<span class='hl-green'>{hn} es fuerte en casa</span> ({lh['home_inv']}/{lh['home_n']} sin perder).")
    if la and la["away_n"] >= 3 and la["away_inv"] / la["away_n"] >= 0.75:
        patrones.append(f"<span class='hl-green'>{an} compite bien fuera</span> ({la['away_inv']}/{la['away_n']} sin perder).")
    if lh and la and lh["over_cnt"] >= 6 and la["over_cnt"] >= 6:
        patrones.append(f"<span class='hl-yellow'>Ambos superan 2.5 goles</span> ({lh['over_cnt']}/{lh['n']} y {la['over_cnt']}/{la['n']}).")
    if lh and la and lh["btts_cnt"] >= 6 and la["btts_cnt"] >= 6:
        patrones.append(f"<span class='hl-yellow'>Tendencia a Ambos Anotan</span> ({lh['btts_cnt']}/{lh['n']} y {la['btts_cnt']}/{la['n']}).")

    titulo_tab = (
        f"{hn} {h_eq['score']}-{a_eq['score']} {an} [Final]"
        if (j["terminado"] and h_eq["score"] is not None)
        else f"{j['hora_cst']} · {hn} vs {an}"
    )

    partidos_analizados.append({
        "titulo": titulo_tab, "juego": j, "h_eq": h_eq, "a_eq": a_eq,
        "sh": sh, "sa": sa, "mat": mat, "fuente_odds": fuente_odds,
        "mercados_main": mercados_main, "mercados_extra": mercados_extra,
        "pick_sug": pick_sug, "tag_sug": tag_sug, "desc_sug": desc_sug, "cuota_min": cuota_min,
        "sgp_legs": sgp_legs, "sgp_prob": sgp_prob, "sgp_cuota": sgp_cuota,
        "logs_h": logs_h, "logs_a": logs_a, "patrones": patrones,
    })

    if es_pasada or (not j["terminado"]):
        est_s, _ = evaluar_pick_ucl(pick_sug, j)
        candidatos_parlay.append({
            "gkey": j["game_key"], "partido": f"{hn} vs {an}",
            "label": pick_sug["label"],
            "sub": f"{j['hora_cst']} · Proy: {mat['exp_h']:.1f}-{mat['exp_a']:.1f} · {fuente_odds}",
            "prob": pick_sug["prob"], "cuota_est": clamp_cuota(pick_sug["cuota_est"]),
            "score": pick_sug["prob"], "est_real": est_s,
        })

# --- TÍTULO ---
st.title(f"⚽ IA Champions League · Jornada {fecha_str}")
st.caption(f"{len(partidos_analizados)} partidos · Modo: **{modo_pick}** · Dixon-Coles 9×9 + Libreta L10 oficial")

# ==========================================================
# SECCIÓN 1: PARLAY AUTOMÁTICO DE LA JORNADA
# ==========================================================
candidatos_parlay.sort(key=lambda x: x["score"], reverse=True)
parlay_auto = candidatos_parlay[:num_patas_auto]

if parlay_auto:
    st.markdown(
        f"<div class='parlay-banner'>"
        f"<div class='parlay-tag'>{'AUDITORÍA PARLAY AUTOMÁTICO' if es_pasada else 'PARLAY RECOMENDADO DE LA JORNADA · IA CHAMPIONS'}</div>"
        f"<div class='parlay-title'>Ticket Automático de {len(parlay_auto)} Patas (Partidos Distintos)</div>"
        f"<div style='font-size:12px;color:#b8d4c2;'>Ajusta cualquier cuota si Draftea o Caliente paga distinto para recalcular tu valor (+EV) al momento.</div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    p_conj, c_conj = 1.0, 1.0
    g_ok, g_bad, g_push = 0, 0, 0
    cuotas_auto = []
    for i_pa, leg in enumerate(parlay_auto):
        justa = cuota_justa(leg["prob"])
        c1, c2, c3 = st.columns([4.7, 1.15, 1.25])
        with c3:
            c_u = st.number_input(
                "cuota", min_value=1.01, max_value=25.0, value=clamp_cuota(leg["cuota_est"]),
                step=0.01, format="%.2f", key=f"ucl_auto_{fecha_str}_{es_alta_prob}_{i_pa}_{leg['gkey']}",
                label_visibility="collapsed"
            )
        cuotas_auto.append(c_u)
        ev_i = ((leg["prob"] / 100.0) * c_u - 1.0) * 100.0
        fc = "bar-fill-high" if leg["prob"] >= 74.0 else "bar-fill"
        br = ""
        if leg["est_real"] == "✅ GANADA":
            br = " &nbsp; <b style='color:#4ade80;'>✅ GANADA</b>"
        elif leg["est_real"] == "❌ PERDIDA":
            br = " &nbsp; <b style='color:#f87171;'>❌ PERDIDA</b>"
        elif leg["est_real"] == "⚪ PUSH":
            br = " &nbsp; <b style='color:#cbd5e1;'>⚪ PUSH</b>"

        with c1:
            st.markdown(
                f"<div class='bar-wrap'>"
                f"<div><span class='bar-title'>{i_pa+1}. [{leg['partido']}] {leg['label']}</span>"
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
        if leg["est_real"] == "⚪ PUSH":
            g_push += 1
        else:
            c_conj *= c_u
            if leg["est_real"] == "✅ GANADA":
                g_ok += 1
            elif leg["est_real"] == "❌ PERDIDA":
                g_bad += 1

    ev_tot = ((p_conj * c_conj) - 1.0) * 100.0
    k_a = kelly_pct_bank(p_conj * 100, c_conj)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Cuota Parlay Est.", f"{c_conj:.2f}x")
    m2.metric("Prob. Real Conjunta", f"{p_conj * 100:.1f}%")
    if g_bad > 0:
        m3.metric("Patas Acertadas", f"{g_ok}/{len(parlay_auto) - g_push}")
        m4.metric("Resultado", "❌ PERDIDO")
    elif g_ok > 0 and (g_ok + g_push) == len(parlay_auto):
        m3.metric("Patas Acertadas", f"{g_ok}/{len(parlay_auto) - g_push}")
        m4.metric("Resultado", "✅ GANADO")
    else:
        m3.metric("Valor (+EV)", f"{ev_tot:+.1f}%")
        m4.metric("Stake Sugerido", f"{k_a:.1f}% (${bank_total * k_a / 100:,.0f})" if k_a > 0 else "Ajustar cuotas")

    if st.button("＋ Pasar este Parlay Automático a mi Boleto", type="primary"):
        st.session_state["ucl_boleto"] = [
            {"partido": l["partido"], "pick": l["label"], "prob": l["prob"], "cuota": cuotas_auto[idx]}
            for idx, l in enumerate(parlay_auto)
        ]
        st.toast("Parlay automático cargado al boleto.")
        st.rerun()

st.divider()

# ==========================================================
# SECCIÓN 2: TARJETA DEL PARTIDO + SGP + LIBRETA L10
# ==========================================================
if any(p["juego"]["terminado"] for p in partidos_analizados):
    g_d, p_d = 0, 0
    for p in partidos_analizados:
        es_r, _ = evaluar_pick_ucl(p["pick_sug"], p["juego"])
        if es_r == "✅ GANADA":
            g_d += 1
        elif es_r == "❌ PERDIDA":
            p_d += 1
    if (g_d + p_d) > 0:
        st.success(f"Auditoría de sugerencias individuales ({fecha_str}): **{g_d} de {g_d + p_d} ganadas ({g_d / (g_d + p_d) * 100:.1f}%)**")

titulos = [p["titulo"] for p in partidos_analizados]
sel_idx = st.selectbox("Analizar partido individual:", range(len(titulos)), format_func=lambda i: titulos[i])
P = partidos_analizados[sel_idx]

vista = st.radio("Vista", ["📊 Tarjeta de Partido y SGP", "📒 Libreta (Últimos 10 Partidos)"], horizontal=True, label_visibility="collapsed")

if vista.startswith("📊"):
    h_eq, a_eq, j, mat = P["h_eq"], P["a_eq"], P["juego"], P["mat"]
    hn, an = h_eq["name"], a_eq["name"]
    est_sug, marc_r = evaluar_pick_ucl(P["pick_sug"], j)

    hdr_pill = (
        f"<div class='proj-pill'>Final: {marc_r}</div>"
        if j["terminado"] and marc_r
        else f"<div class='proj-pill'>Proy {mat['exp_h']:.2f} - {mat['exp_a']:.2f} · Total {mat['exp_tot']:.2f}</div>"
    )
    st.markdown(
        f"<div class='match-card'><div class='match-header'>"
        f"<div><div class='team-code'>{hn}</div><div class='team-sub'>LOCAL · {j['hora_cst']}</div></div>"
        f"<div style='color:#9aa0a6;font-weight:700;font-size:13px;'>VS</div>"
        f"<div style='text-align:right;'><div class='team-code'>{an}</div><div class='team-sub'>VISITA</div>{hdr_pill}</div>"
        f"</div></div>",
        unsafe_allow_html=True,
    )

    def render_barra_ucl(label, prob, cuota_est, idx_k, est_r=None):
        justa = cuota_justa(prob)
        c_add, c_bar, c_pct, c_inp = st.columns([0.65, 4.4, 1.15, 1.25])
        with c_inp:
            c_u = st.number_input(
                "cuota", min_value=1.01, max_value=25.0, value=clamp_cuota(cuota_est),
                step=0.01, format="%.2f", key=f"ucl_b_{fecha_str}_{j['game_key']}_{idx_k}", label_visibility="collapsed"
            )
        ev_p = ((prob / 100.0) * c_u - 1.0) * 100.0
        fc = "bar-fill-high" if prob >= 72.0 else "bar-fill"
        br = ""
        if est_r == "✅ GANADA":
            br = " &nbsp; <b style='color:#4ade80;'>✅ GANADA</b>"
        elif est_r == "❌ PERDIDA":
            br = " &nbsp; <b style='color:#f87171;'>❌ PERDIDA</b>"
        elif est_r == "⚪ PUSH":
            br = " &nbsp; <b style='color:#cbd5e1;'>⚪ PUSH</b>"

        with c_add:
            if st.button("＋", key=f"ucl_add_{fecha_str}_{j['game_key']}_{idx_k}", help="Agregar al boleto"):
                st.session_state["ucl_boleto"].append({"partido": f"{hn} vs {an}", "pick": label, "prob": prob, "cuota": c_u})
                st.toast(f"Agregado: {label}")
                st.rerun()
        with c_bar:
            st.markdown(
                f"<div class='bar-wrap'><div><span class='bar-title'>{label}</span><span class='bar-fair'>justa {justa:.2f}</span>{br}</div>"
                f"<div class='bar-track'><div class='{fc}' style='width:{min(100, prob):.1f}%;'></div></div></div>",
                unsafe_allow_html=True,
            )
        with c_pct:
            eh = f"<div class='ev-pos'>+{ev_p:.1f}% EV</div>" if ev_p >= 0.3 else f"<div class='ev-neg'>{ev_p:.1f}%</div>"
            st.markdown(f"<div class='pct-txt'>{prob:.1f}%</div>{eh}", unsafe_allow_html=True)

    # 1. Mercados principales
    for i_m, m in enumerate(P["mercados_main"]):
        er, _ = evaluar_pick_ucl(m, j)
        render_barra_ucl(m["label"], m["prob"], m["cuota_est"], f"m_{i_m}", est_r=er)

    # 2. Más mercados
    with st.expander("▶ MÁS MERCADOS (DNB · OVER 1.5 · UNDER 3.5 · GOLES POR EQUIPO · HÁNDICAP · COMBOS)"):
        for i_e, me in enumerate(P["mercados_extra"]):
            er, _ = evaluar_pick_ucl(me, j)
            render_barra_ucl(me["label"], me["prob"], me["cuota_est"], f"e_{i_e}", est_r=er)

    # 3. Parlay Armado de este Partido (Same-Game Parlay / Bet Builder)
    est_sgp = evaluar_sgp_ucl(P["sgp_legs"], j)
    sgp_badge_r = f" · <b style='color:#4ade80;'>{est_sgp}</b>" if est_sgp == "✅ SGP GANADO" else (f" · <b style='color:#f87171;'>{est_sgp}</b>" if est_sgp == "❌ SGP PERDIDO" else "")
    legs_html = "".join(f"<div class='sgp-leg'>• <b>{lg['label']}</b> <span style='color:#9aa0a6;'>({lg['prob']:.1f}%)</span></div>" for lg in P["sgp_legs"])
    justa_sgp = cuota_justa(P["sgp_prob"])

    st.markdown(
        f"<div class='sgp-box'>"
        f"<div style='margin-bottom:6px;'><span class='sgp-badge'>Parlay del Partido ({len(P['sgp_legs'])} patas)</span>"
        f"<span style='font-size:12px;color:#9aa0a6;'>Prob. conjunta exacta Dixon-Coles: <b style='color:#fff;'>{P['sgp_prob']:.1f}%</b> · justa {justa_sgp:.2f}x{sgp_badge_r}</span></div>"
        f"{legs_html}</div>",
        unsafe_allow_html=True,
    )

    cs1, cs2, cs3 = st.columns([3.5, 1.3, 1.4])
    with cs2:
        c_sgp_u = st.number_input(
            "Cuota SGP", min_value=1.01, max_value=25.0, value=clamp_cuota(P["sgp_cuota"]),
            step=0.01, format="%.2f", key=f"ucl_sgp_c_{fecha_str}_{j['game_key']}_{patas_sgp}_{es_alta_prob}",
            label_visibility="collapsed"
        )
    ev_sgp = ((P["sgp_prob"] / 100.0) * c_sgp_u - 1.0) * 100.0
    with cs1:
        ev_t_sgp = f"<span style='color:#4ade80;font-weight:700;'>+{ev_sgp:.1f}% EV</span>" if ev_sgp >= 0 else f"<span style='color:#f87171;'>{ev_sgp:.1f}% EV</span>"
        st.markdown(
            f"<div class='bar-wrap'><div class='bar-sub'>Cuota Bet Builder estimada: <b>{P['sgp_cuota']:.2f}x</b> · {ev_t_sgp}</div>"
            f"<div class='bar-track'><div class='bar-fill-high' style='width:{min(100, P['sgp_prob']):.1f}%;'></div></div></div>",
            unsafe_allow_html=True,
        )
    with cs3:
        if st.button("＋ Boleto SGP", key=f"ucl_sgp_add_{fecha_str}_{j['game_key']}", use_container_width=True):
            res_p = " + ".join(lg["label"] for lg in P["sgp_legs"])
            st.session_state["ucl_boleto"].append({"partido": f"SGP {hn} vs {an}", "pick": res_p, "prob": P["sgp_prob"], "cuota": c_sgp_u})
            st.toast(f"SGP agregado: {hn} vs {an}")
            st.rerun()

    # 4. Caja verde de Apuesta Sugerida
    ps = P["pick_sug"]
    k_s = kelly_pct_bank(ps["prob"], P["cuota_min"]) or 2.5
    eb = f" · {est_sug}" if est_sug else ""
    st.markdown(
        f"<div class='suggest-box'><div class='suggest-top'>"
        f"<div><div class='suggest-tag'>{P['tag_sug']}{eb}</div><div class='suggest-pick'>{ps['label']}</div></div>"
        f"<div class='suggest-pct'>{ps['prob']:.1f}%</div></div>"
        f"<div class='suggest-desc'>{P['desc_sug']}</div>"
        f"<div class='suggest-foot'><div><div style='font-size:11px;font-weight:700;color:#86efac;'>APUESTA SUGERIDA · SOLO CON VALOR</div>"
        f"<div style='font-size:12px;color:#c8dfd0;'>Modelo {ps['prob']:.1f}% · cuota est. casa <b>{ps['cuota_est']:.2f}x</b> · rentable desde <b>{P['cuota_min']:.2f}x</b></div></div>"
        f"<div class='bank-badge'>{k_s:.1f}% del bank (${bank_total * k_s / 100:,.0f})</div></div></div>",
        unsafe_allow_html=True,
    )

    col_sp, col_btn = st.columns([4.5, 1.3])
    with col_btn:
        if st.button("＋ BOLETO (Sugerida)", type="primary", use_container_width=True):
            st.session_state["ucl_boleto"].append({"partido": f"{hn} vs {an}", "pick": ps["label"], "prob": ps["prob"], "cuota": P["cuota_min"]})
            st.toast(f"Sugerida agregada: {ps['label']}")
            st.rerun()

    # 5. Chips de tabla, racha y fuente
    chips = f"<span class='chip-green'>{hn}: #{P['sh']['rank']} ({P['sh']['rec']})</span>"
    chips += f"<span class='chip-blue'>{an}: #{P['sa']['rank']} ({P['sa']['rec']})</span>"
    if h_eq["form"]:
        chips += f"<span class='chip-inj'>Forma {hn}: {h_eq['form']}</span>"
    if a_eq["form"]:
        chips += f"<span class='chip-inj'>Forma {an}: {a_eq['form']}</span>"
    chips += f"<span class='chip-green'>Fuente: {P['fuente_odds']}</span>"
    st.markdown(f"<div class='chips-row'>{chips}</div>", unsafe_allow_html=True)

else:
    h_eq, a_eq = P["h_eq"], P["a_eq"]
    ek = f"ucl_lib_{fecha_str}_{h_eq['id']}_{a_eq['id']}"
    if ek not in st.session_state:
        st.session_state[ek] = "H"
    c1, c2 = st.columns(2)
    with c1:
        if st.button(f"{h_eq['name']} (Local)", use_container_width=True, type="primary" if st.session_state[ek] == "H" else "secondary"):
            st.session_state[ek] = "H"
            st.rerun()
    with c2:
        if st.button(f"{a_eq['name']} (Visita)", use_container_width=True, type="primary" if st.session_state[ek] == "A" else "secondary"):
            st.session_state[ek] = "A"
            st.rerun()
    es_h_act = (st.session_state[ek] == "H")
    st.markdown(
        render_libreta_ucl_html(
            h_eq, a_eq,
            P["logs_h"] if es_h_act else P["logs_a"],
            h_eq if es_h_act else a_eq,
            es_h_act, 2.5, P["patrones"]
        ),
        unsafe_allow_html=True,
    )
