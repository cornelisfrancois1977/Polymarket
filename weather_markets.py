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
 - La loi normale ignore l'asymétrie (fronts, orages, brouillard): les queues de distribution sont les moins fiables.
 - Aucune observation intra-journée: pour lead 0, la prévision ignore le maximum déjà relevé alors que le prix l'intègre.
 - Le sigma prior est global (1.2 + 0.45*lead): propre à aucun climat. Seul le facteur d'échelle appris par ville le corrige,
   et il reste proche du prior tant que l'échantillon est petit (shrink).
 - Le contrôle de station ne rejette que si les règles citent une AUTRE station. Sans URL Wunderground reconnaissable, le marché
   passe, sauf si WEATHER_STRICT_STATION=1 (à activer une fois les règles réelles vérifiées).
 - Les stations ci-dessous viennent des règles de résolution observées; le contrôle ICAO rejette un marché qui en change.
"""
import math
import os
import re
import time
from datetime import date, datetime, timedelta

import numpy as np

OPEN_METEO = "https://api.open-meteo.com/v1/forecast"
MAX_LEAD_DAYS = 4
BIAS_CLIP_C = 3.0              # un écart station/grille appris > 3 °C évoque plutôt une erreur de station qu'un biais
STRICT_STATION = os.environ.get("WEATHER_STRICT_STATION", "0") == "1"   # exige une station vérifiable dans les règles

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
_UNKNOWN_CITIES = set()


def _parse_date(q, today):
    m = re.search(r"\bon\s+([A-Za-z]{3,9})\.?\s+(\d{1,2})(?:st|nd|rd|th)?\b", q)
    if not m:
        return None
    tok = m.group(1).lower()
    mon = next((i + 1 for i, n in enumerate(_MONTHS) if tok == n or tok == n[:3] or (tok == "sept" and n == "september")), None)
    if mon is None:
        return None
    day = int(m.group(2))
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
        if city[:40] not in _UNKNOWN_CITIES:
            _UNKNOWN_CITIES.add(city[:40])
            print(f"[WEATHER] ville non supportée ignorée: '{city[:40]}' (à ajouter à STATIONS après vérification de la station)")
        return None
    icao = STATIONS[city][0]
    # Contrôle de sécurité: si les règles citent une autre station, on n'y touche pas
    ms = re.search(r"wunderground\.com/history/daily/[^\s\"')]*?/([A-Za-z]{4})\b", desc or "")
    if ms and ms.group(1).upper() != icao:
        return None
    if STRICT_STATION and not ms:
        return None        # station non vérifiable dans les règles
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
    """Température observée approchée (°C) déduite de la tranche gagnante.
    Tranche fermée: son milieu. Tranche ouverte: on n'écarte plus ces cas (ce qui censurait justement les plus grosses
    erreurs et rendait sigma trop optimiste); on renvoie la borne observable (à +/-0.5 près) seulement quand la prévision
    (spec['mu_c']) est de l'autre côté de cette borne. Le résidu obtenu est alors une borne inférieure de l'erreur réelle:
    prudent mais non nul. Sinon (prévision du côté de la tranche): None, l'erreur est indéterminée."""
    lo, hi = spec.get("lo"), spec.get("hi")
    conv = (lambda x: (x - 32.0) / 1.8) if spec["unit"] == "F" else (lambda x: float(x))
    if lo is not None and hi is not None:
        return conv((lo + hi) / 2.0)
    mu = spec.get("mu_c")
    if mu is None:
        return None
    if hi is None:                      # "lo ou plus": T >= lo - 0.5
        edge = conv(lo - 0.5)
        return edge if mu < edge else None
    edge = conv(hi + 0.5)               # "hi ou moins": T <= hi + 0.5
    return edge if mu > edge else None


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
    bias = float(np.clip(res.mean() * n / (n + shrink), -BIAS_CLIP_C, BIAS_CLIP_C))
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
_OM_FAIL_STREAK = 0
_OM_DOWN_UNTIL = 0.0


def fetch_forecast(http_get, city):
    """Moyenne de plusieurs modèles (ECMWF, GFS, ICON) du maximum journalier, au fuseau de la station.
    Disjoncteur: après 2 villes de suite où toutes les requêtes échouent (panne Open-Meteo), on arrête d'appeler 10 minutes
    au lieu de bloquer le cycle ville par ville (retries x timeout)."""
    global _OM_FAIL_STREAK, _OM_DOWN_UNTIL
    if time.time() < _OM_DOWN_UNTIL:
        return None
    _, lat, lon, tz, _ = STATIONS[city]
    base = {"latitude": lat, "longitude": lon, "daily": "temperature_2m_max", "timezone": tz, "forecast_days": 7}
    raised = 0
    for extra in ({"models": "ecmwf_ifs025,gfs_seamless,icon_seamless"}, {}):
        try:
            d = http_get(OPEN_METEO, {**base, **extra})
        except Exception:
            raised += 1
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
            _OM_FAIL_STREAK = 0
            return {"mu": mu, "today": times[0], "n_models": len(keys)}
    if raised == 2:
        _OM_FAIL_STREAK += 1
        if _OM_FAIL_STREAK >= 2:
            _OM_DOWN_UNTIL = time.time() + 600
            print("[WEATHER] Open-Meteo injoignable: prévisions suspendues 10 minutes.")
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
    except Exception as e:
        print(f"[WEATHER] Scan par tag échoué ({e}): repli par slugs.")

    today = now.date()
    # de la veille (stations en retard sur UTC) à lead MAX_LEAD_DAYS + 1 (stations en avance): l'ancien range(0, 4) ratait lead 4
    slugs = sorted({(s[4], today + timedelta(days=k)) for s in STATIONS.values() for k in range(-1, MAX_LEAD_DAYS + 2)})
    slugs = [f"highest-temperature-in-{c}-on-{_MONTHS[d.month - 1]}-{d.day}-{d.year}" for c, d in slugs]
    for i in range(0, len(slugs), 20):
        try:
            for ev in http_get(f"{gamma}/events", {"slug": slugs[i:i + 20]}) or []:
                if not ev.get("closed"):
                    add(ev)
        except Exception as e:
            print(f"[WEATHER] Lecture par slugs échouée ({e})")
            continue
    return list(out.values())
