"""
Module météo pour polymarket_agent.py — marchés "Highest temperature in <ville> on <date>?"

Ces marchés sont des événements à ~11 tranches (une tranche = un marché Yes/No), résolus sur le maximum de la journée
relevé à UNE station d'aéroport précise (Wunderground, degrés entiers). On ne modélise donc pas "la météo de la ville"
mais la loi du maximum à la station.

Chaîne: parsing déterministe de la question (regex, pas de LLM) + contrôle du code ICAO annoncé dans les règles
 -> prévision Open-Meteo (moyenne de plusieurs modèles) -> loi normale centrée sur la prévision + biais local
 -> probabilité de chaque tranche (arrondi à l'entier) -> comparaison au prix.

Calibration: sigma(lead) a un prior; le biais par ville et le facteur d'échelle de sigma s'apprennent des marchés
réellement résolus (la tranche gagnante donne la température observée à ±1 degré). Rien n'est deviné: tant que
l'échantillon est petit, les paramètres restent proches du prior.

Limites connues (à lire avant d'interpréter les résultats):
 - Open-Meteo est une grille modèle, la station peut s'en écarter (îlot urbain, brise de mer): d'où le biais appris.
 - Les loi normale ignore l'asymétrie (fronts, orages, brouillard): les queues de distribution sont les moins fiables.
 - Les stations ci-dessous viennent des règles de résolution observées; le contrôle ICAO rejette un marché qui en change.
"""
import math
import re
from datetime import date, datetime, timedelta

import numpy as np

OPEN_METEO = "https://api.open-meteo.com/v1/forecast"
MAX_LEAD_DAYS = 4

# nom normalisé -> (ICAO station de résolution, latitude, longitude, fuseau, slug Polymarket)
_NYC = ("KLGA", 40.7772, -73.8726, "America/New_York", "nyc")
STATIONS = {
    "nyc": _NYC, "new york city": _NYC, "new york": _NYC,
    "toronto": ("CYYZ", 43.6777, -79.6248, "America/Toronto", "toronto"),
    "london": ("EGLC", 51.5053, 0.0553, "Europe/London", "london"),
    "tokyo": ("RJTT", 35.5533, 139.7811, "Asia/Tokyo", "tokyo"),
    "seoul": ("RKSI", 37.4691, 126.4505, "Asia/Seoul", "seoul"),
    "amsterdam": ("EHAM", 52.3105, 4.7683, "Europe/Amsterdam", "amsterdam"),
    "beijing": ("ZBAA", 40.0801, 116.5846, "Asia/Shanghai", "beijing"),
    "kuala lumpur": ("WMKK", 2.7456, 101.7099, "Asia/Kuala_Lumpur", "kuala-lumpur"),
    "lagos": ("DNMM", 6.5774, 3.3212, "Africa/Lagos", "lagos"),
    "chengdu": ("ZUUU", 30.5785, 103.9471, "Asia/Shanghai", "chengdu"),
    "jeddah": ("OEJN", 21.6796, 39.1565, "Asia/Riyadh", "jeddah"),
}

_MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
           "november", "december"]


# ---------- parsing ----------
def _parse_date(q, today):
    m = re.search(r"\bon\s+([A-Za-z]{3,9})\.?\s+(\d{1,2})\b", q)
    if not m:
        return None
    try:
        mon = datetime.strptime(m.group(1)[:3].title(), "%b").month
        day = int(m.group(2))
    except ValueError:
        return None
    best = None
    for y in (today.year - 1, today.year, today.year + 1):
        try:
            d = date(y, mon, day)
        except ValueError:
            continue
        if best is None or abs((d - today).days) < abs((best - today).days):
            best = d
    return best.isoformat() if best else None


def parse_weather_question(q, desc="", now=None):
    """Retourne {city, icao, unit, lo, hi, date} ou None. lo/hi en degrés entiers de l'unité du marché; None = tranche ouverte."""
    ql = (q or "").lower()
    if "highest temperature" not in ql:
        return None
    mc = re.search(r"highest temperature in (.+?)(?:\s+be\b|\s+on\b|\?|$)", ql)
    if not mc:
        return None
    city = mc.group(1).strip()
    if city not in STATIONS:
        return None
    icao = STATIONS[city][0]
    # Contrôle de sécurité: si les règles citent une autre station, on n'y touche pas
    ms = re.search(r"wunderground\.com/history/daily/[^\s\"')]*?/([A-Za-z]{4})\b", desc or "")
    if ms and ms.group(1).upper() != icao:
        return None
    today = (now or datetime.utcnow()).date()
    d = _parse_date(q, today)
    if not d:
        return None
    num = r"(-?\d+(?:\.\d+)?)"
    deg = r"\s*(?:°|º)?\s*"
    mr = re.search(r"\bbe\s+(?:between\s+)?" + num + deg + r"(?:-|–|—|to)\s*" + num + deg + r"([cf])\b", q, re.I)
    if mr:
        lo, hi, unit = float(mr.group(1)), float(mr.group(2)), mr.group(3).upper()
        if lo > hi:
            return None
    else:
        m1 = re.search(r"\bbe\s+" + num + deg + r"([cf])\b(?:\s+or\s+(below|lower|less|higher|above|more))?", q, re.I)
        if not m1:
            return None
        v, unit, mod = float(m1.group(1)), m1.group(2).upper(), (m1.group(3) or "").lower()
        lo, hi = (None, v) if mod in ("below", "lower", "less") else (v, None) if mod in ("higher", "above", "more") else (v, v)
    if any(x is not None and x != int(x) for x in (lo, hi)):
        return None
    return {"city": city, "icao": icao, "unit": unit, "date": d,
            "lo": None if lo is None else int(lo), "hi": None if hi is None else int(hi)}


def band_mid_c(spec):
    """Température observée approchée (°C) quand la tranche gagnante est fermée des deux côtés."""
    if spec.get("lo") is None or spec.get("hi") is None:
        return None
    mid = (spec["lo"] + spec["hi"]) / 2.0
    return (mid - 32.0) / 1.8 if spec["unit"] == "F" else mid


# ---------- probabilités ----------
def prior_sigma_c(lead):
    return 1.2 + 0.45 * max(0, lead)


def _cdf(x, mu, s):
    return 0.5 * (1.0 + math.erf((x - mu) / (s * math.sqrt(2.0))))


def band_prob(lo, hi, mu, s):
    """P(arrondi(T) dans [lo, hi]) pour T ~ N(mu, s): bornes à +/-0.5 (la source mesure en degrés entiers)."""
    a = 0.0 if lo is None else _cdf(lo - 0.5, mu, s)
    b = 1.0 if hi is None else _cdf(hi + 0.5, mu, s)
    return max(0.0, b - a)


def calibration(residuals, shrink=8.0):
    """residuals: liste de [résidu °C (observé - prévu), sigma prior utilisé]. Retourne (biais °C, facteur d'échelle de sigma)."""
    arr = residuals[-60:]
    n = len(arr)
    if n == 0:
        return 0.0, 1.0
    res = np.array([a[0] for a in arr], float)
    ps = np.array([a[1] for a in arr], float)
    bias = float(res.mean()) * n / (n + shrink)
    k2 = float(np.mean(((res - bias) / ps) ** 2))
    k = math.sqrt((n * k2 + shrink * 1.0) / (n + shrink))
    return bias, float(np.clip(k, 0.6, 2.0))


def weather_prob(spec, fc, cal=(0.0, 1.0)):
    """fc = {'mu': {date: °C}, 'today': date locale de la station}. Retourne None si hors horizon ou sans prévision."""
    mu_c = (fc or {}).get("mu", {}).get(spec["date"])
    if mu_c is None or not fc.get("today"):
        return None
    lead = (date.fromisoformat(spec["date"]) - date.fromisoformat(fc["today"])).days
    if lead < 0 or lead > MAX_LEAD_DAYS:
        return None
    bias, k = cal
    sig_c = max(0.6, k * prior_sigma_c(lead))
    mu_c_adj = mu_c + bias
    if spec["unit"] == "F":
        mu, s = mu_c_adj * 1.8 + 32.0, sig_c * 1.8
    else:
        mu, s = mu_c_adj, sig_c
    p = band_prob(spec["lo"], spec["hi"], mu, s)
    return {"p": float(min(max(p, 0.005), 0.995)), "mu_c": float(mu_c), "lead": lead, "sigma_c": float(sig_c)}


# ---------- données ----------
def fetch_forecast(http_get, city):
    """Moyenne de plusieurs modèles (ECMWF, GFS, ICON) du maximum journalier, au fuseau de la station."""
    _, lat, lon, tz, _ = STATIONS[city]
    base = {"latitude": lat, "longitude": lon, "daily": "temperature_2m_max", "timezone": tz, "forecast_days": 7}
    for extra in ({"models": "ecmwf_ifs025,gfs_seamless,icon_seamless"}, {}):
        try:
            d = http_get(OPEN_METEO, {**base, **extra})
        except Exception:
            continue
        daily = (d or {}).get("daily", {}) or {}
        times = daily.get("time", [])
        keys = [k for k in daily if k.startswith("temperature_2m_max")]
        mu = {}
        for i, t in enumerate(times):
            vals = [daily[k][i] for k in keys if i < len(daily[k]) and daily[k][i] is not None]
            if vals:
                mu[t] = float(np.mean(vals))
        if mu:
            return {"mu": mu, "today": times[0], "n_models": len(keys)}
    return None


def fetch_weather_raw(http_get, gamma, now):
    """Marchés bruts de température: scan du tag météo, puis repli par slugs déterministes pour les villes connues."""
    out = {}

    def add(ev):
        for m in ev.get("markets") or []:
            if "highest temperature" in (m.get("question") or "").lower():
                m = dict(m)
                m["events"] = [{"id": ev.get("id")}]
                out[str(m.get("id"))] = m

    try:
        off = 0
        while off < 1000:
            batch = http_get(f"{gamma}/events", {"active": "true", "closed": "false", "tag_slug": "weather",
                                                 "limit": 100, "offset": off})
            if not batch:
                break
            for ev in batch:
                add(ev)
            if len(batch) < 100:
                break
            off += 100
    except Exception:
        pass

    today = now.date()
    slugs = sorted({(s[4], today + timedelta(days=k)) for s in STATIONS.values() for k in range(0, MAX_LEAD_DAYS)})
    slugs = [f"highest-temperature-in-{c}-on-{_MONTHS[d.month - 1]}-{d.day}-{d.year}" for c, d in slugs]
    for i in range(0, len(slugs), 20):
        try:
            for ev in http_get(f"{gamma}/events", {"slug": slugs[i:i + 20]}) or []:
                if not ev.get("closed"):
                    add(ev)
        except Exception:
            continue
    return list(out.values())
