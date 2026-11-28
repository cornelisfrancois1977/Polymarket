"""
Rapport email quotidien pour polymarket_agent.py (paper trading).

Contenu: sommes investies, gains / pertes, taux de réussite (global, météo, générique, 7 derniers jours),
évolution du capital et du skill des modèles contre le prix du marché (graphiques), nouveaux paris avec le commentaire
de Gemini, paris écartés par Gemini, résultats commentés, positions ouvertes, valeur réelle du veto Gemini.

Lecture du "taux de réussite": il ne prouve rien seul. Il faut le comparer au prix moyen payé (un pari acheté 30 cents
doit gagner plus de 30% du temps pour avoir un avantage). Le skill vs prix (Brier) est la mesure de référence.
"""
import html
import io
import os
import re
import smtplib
from datetime import datetime, timedelta, timezone
from email.mime.image import MIMEImage
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

SRC_LABEL = {"stat": "Stat (calibration)", "ml": "ML", "weather": "Météo", "gemini": "Gemini", "final": "Décision finale"}


# ---------- formats ----------
def _m(x):
    return f"${x:,.2f}"


def _sm(x):
    return f"{'+' if x >= 0 else '-'}${abs(x):,.2f}"


def _p(x):
    return "—" if x is None else f"{x:.0%}"


def _sp(x):
    return "—" if x is None else f"{x:+.1%}"


def skill(state, src, last=500):
    arr = state.get("eval", {}).get(src, [])[-last:]
    if len(arr) < 5:
        return None, len(arr)
    bs, bm = sum(a[0] for a in arr), sum(a[1] for a in arr)
    return (1 - bs / bm if bm > 0 else None), len(arr)


def stats(closed):
    n = len(closed)
    wins = [c for c in closed if c["pnl"] > 0]
    staked = sum(c["cost"] for c in closed)
    pnl = sum(c["pnl"] for c in closed)
    entries = [c["entry"] for c in closed if c.get("entry") is not None]
    return {"n": n, "wins": len(wins), "win_rate": len(wins) / n if n else None, "staked": staked, "pnl": pnl,
            "roi": pnl / staked if staked else None, "gain": sum(c["pnl"] for c in wins),
            "loss": sum(c["pnl"] for c in closed if c["pnl"] <= 0), "avg_entry": sum(entries) / len(entries) if entries else None}


def daily_series(state):
    by = {}
    for e in state.get("equity_log", []):
        by[e["date"]] = e["equity"]
    return sorted(by.items())


# ---------- graphiques ----------
def make_chart(state, bankroll0):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    fig, ax = plt.subplots(3, 1, figsize=(8, 10))
    ser = daily_series(state)
    if ser:
        xs = [datetime.strptime(d, "%Y-%m-%d") for d, _ in ser]
        ax[0].plot(xs, [v for _, v in ser], marker="o", color="#1f6feb")
        ax[0].axhline(bankroll0, ls="--", color="gray", lw=1)
    ax[0].set_title("Capital papier ($) — pointillé = capital de départ")

    closed = sorted(state.get("closed", []), key=lambda c: c.get("ts", 0))
    if closed:
        wins = cum = 0.0
        hit, cpnl, xs2 = [], [], []
        for i, c in enumerate(closed, 1):
            wins += c["pnl"] > 0
            cum += c["pnl"]
            hit.append(wins / i)
            cpnl.append(cum)
            xs2.append(i)
        ax[1].plot(xs2, [h * 100 for h in hit], color="#2da44e", label="taux de réussite cumulé (%)")
        ax[1].set_ylabel("%")
        a2 = ax[1].twinx()
        a2.plot(xs2, cpnl, color="#cf222e", label="P&L cumulé ($)")
        a2.axhline(0, color="gray", lw=0.8)
        a2.set_ylabel("$")
        ax[1].legend(loc="upper left", fontsize=8)
        a2.legend(loc="lower right", fontsize=8)
    ax[1].set_title("Paris clos: réussite cumulée et P&L cumulé (axe x = numéro du pari)")

    sl = state.get("skill_log", {})
    dates = sorted(sl)
    for src, col in (("ml", "#8250df"), ("stat", "#bf8700"), ("weather", "#0969da"), ("final", "#000000")):
        ys = [sl[d].get("skill", {}).get(src) for d in dates]
        if any(y is not None for y in ys):
            ax[2].plot([datetime.strptime(d, "%Y-%m-%d") for d in dates],
                       [float("nan") if y is None else y * 100 for y in ys], marker="o", label=SRC_LABEL[src], color=col)
    ax[2].axhline(0, color="gray", lw=1)
    ax[2].set_ylabel("%")
    ax[2].set_title("Impact des modèles: Brier battu contre le prix du marché (>0 = meilleur que le marché)")
    if ax[2].get_legend_handles_labels()[0]:
        ax[2].legend(fontsize=8)
    for a in (ax[0], ax[2]):
        for lab in a.get_xticklabels():
            lab.set_rotation(30)
            lab.set_fontsize(8)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    plt.close(fig)
    return buf.getvalue()


# ---------- contenu ----------
def build_email(state, equity, weights, w_weights, today, brief="", since_ts=0.0, bankroll0=1000.0, has_chart=False):
    parts = []
    H = lambda t: parts.append(("h", t))
    P = lambda t: parts.append(("p", t))
    T = lambda head, rows: parts.append(("t", head, rows))

    closed, positions = state.get("closed", []), state.get("positions", {})
    open_cost = sum(p["cost"] for p in positions.values())
    latent = sum(p["shares"] * p.get("mark", p["entry_price"]) - p["cost"] for p in positions.values())
    st_all = stats(closed)
    ser = daily_series(state)
    prev = [v for d, v in ser if d < today]
    d_eq = equity - (prev[-1] if prev else bankroll0)
    total_pnl = equity - bankroll0

    if brief:
        H("Synthèse Gemini")
        P(brief)

    H("Résumé")
    T(["Indicateur", "Valeur"], [
        ["Capital papier", f"{_m(equity)} (départ {_m(bankroll0)}, {total_pnl / bankroll0:+.1%})"],
        ["Variation depuis hier", _sm(d_eq)],
        ["Cash disponible", _m(state.get("cash", 0.0))],
        ["Somme investie en ce moment", f"{_m(open_cost)} dans {len(positions)} paris ({open_cost / equity:.0%} du capital)" if equity else "—"],
        ["Total misé depuis le début", _m(st_all["staked"] + open_cost)],
        ["P&L réalisé (paris clos)", _sm(st_all["pnl"])],
        ["P&L latent (paris ouverts, valeur de sortie)", _sm(latent)],
        ["P&L total", _sm(total_pnl)],
    ])

    H("Réussite et échec")
    wk = [c for c in closed if c.get("family") == "weather"]
    gen = [c for c in closed if c.get("family") != "weather"]
    cut = (datetime.strptime(today, "%Y-%m-%d") - timedelta(days=7)).strftime("%Y-%m-%d")
    rows = []
    for name, sub in (("Tous", closed), ("Météo", wk), ("Générique (stat/ML/Gemini)", gen),
                      ("7 derniers jours", [c for c in closed if c.get("closed", "") >= cut])):
        s = stats(sub)
        rows.append([name, str(s["n"]), str(s["wins"]), _p(s["win_rate"]), _p(s["avg_entry"]), _m(s["staked"]),
                     _sm(s["gain"]), _sm(s["loss"]), _sm(s["pnl"]), _sp(s["roi"])])
    T(["Famille", "Clos", "Gagnés", "Réussite", "Prix moyen payé", "Misé", "Gains", "Pertes", "P&L", "ROI"], rows)
    P("Lecture: la réussite n'a de valeur que comparée au prix moyen payé (un pari payé 30 cents doit gagner plus de 30% du temps).")

    H("Évolution et impact des modèles")
    if has_chart:
        parts.append(("img", "evo"))
    sl = state.get("skill_log", {})
    rows = []
    for d in sorted(sl)[-7:]:
        r = sl[d]
        sk = r.get("skill", {})
        rows.append([d, _m(r.get("equity", 0.0))] + [_sp(sk.get(s)) for s in ("ml", "stat", "weather", "final")]
                    + [f"ML {_p(r.get('w', {}).get('ml'))} | météo {_p(r.get('w', {}).get('weather'))}"])
    if rows:
        T(["Date", "Capital", "ML", "Stat", "Météo", "Finale", "Poids"], rows)
    mi = state.get("model_info") or {}
    live = []
    for src in ("stat", "ml", "weather", "gemini", "final"):
        sk, n = skill(state, src)
        live.append([SRC_LABEL[src], _sp(sk), str(n)])
    T(["Source", "Skill LIVE vs prix", "Observations"], live)
    P(f"Skill backtest (marchés déjà résolus): {mi.get('skill', 'pas encore de modèle')} | poids actuels: "
      f"générique {{{', '.join(f'{k} {v:.0%}' for k, v in weights.items())}}}, météo {w_weights.get('weather', 0):.0%} | "
      f"événements météo résolus: {state.get('weather_events', 0)}")

    journal = [j for j in state.get("journal", []) if j.get("ts", 0) > since_ts]
    opens = [j for j in journal if j["kind"] == "open"]
    vetos = [j for j in journal if j["kind"] == "veto"]
    H(f"Nouveaux paris ({len(opens)})")
    if opens:
        T(["Pari", "Côté", "Mise", "Prix", "Proba modèle / marché", "Edge", "Commentaire Gemini"],
          [[j["q"][:70], j["side"], _m(j["stake"]), f"{j['price']:.2f}", f"{j['p_side']:.0%} / {j['p_mkt_side']:.0%}",
            f"{j['edge']:+.1%}", j.get("comment") or "—"] for j in opens])
    else:
        P("Aucun nouveau pari depuis le dernier rapport.")

    if vetos:
        H(f"Paris écartés par Gemini ({len(vetos)})")
        T(["Pari", "Côté", "Edge", "Raison"], [[j["q"][:70], j["side"], f"{j['edge']:+.1%}", j.get("comment") or "—"] for j in vetos])

    new_closed = [c for c in closed if c.get("ts", 0) > since_ts]
    H(f"Résultats ({len(new_closed)})")
    if new_closed:
        T(["Pari", "Côté", "Type", "Issue", "P&L", "Commentaire Gemini"],
          [[c["q"][:70], c["side"], "règlement" if c["kind"] == "settle" else "sortie anticipée",
            (c.get("outcome") or "—"), _sm(c["pnl"]), c.get("comment") or "—"] for c in new_closed])
    else:
        P("Aucun pari clos depuis le dernier rapport.")

    H(f"Positions ouvertes ({len(positions)})")
    if positions:
        T(["Pari", "Côté", "Mise", "Entrée", "Valeur", "Commentaire Gemini à l'entrée"],
          [[p["q"][:60], p["side"], _m(p["cost"]), f"{p['entry_price']:.2f}", _m(p["shares"] * p.get("mark", p["entry_price"])),
            p.get("why") or "—"] for p in sorted(positions.values(), key=lambda x: -x["cost"])[:20]])

    vr = state.get("veto_results", [])
    if vr:
        wins = sum(1 for v in vr if v["pnl_per_dollar"] > 0)
        roi = sum(v["pnl_per_dollar"] for v in vr) / len(vr)
        H("Valeur du veto Gemini")
        P(f"{len(vr)} paris écartés puis résolus: ils auraient gagné {wins / len(vr):.0%} du temps pour un ROI hypothétique de {roi:+.1%}. "
          "ROI négatif = le veto a évité des pertes; ROI positif = le veto a coûté des gains.")

    subject = (f"Polymarket paper — {today} | capital {_m(equity)} ({_sm(total_pnl)}) | "
               f"réussite {_p(st_all['win_rate'])} sur {st_all['n']} paris")
    return subject, _render_plain(parts), _render_html(parts, has_chart)


def _render_plain(parts):
    out = []
    for p in parts:
        if p[0] == "h":
            out += ["", f"=== {p[1]} ==="]
        elif p[0] == "p":
            out.append(p[1])
        elif p[0] == "t":
            out.append(" | ".join(p[1]))
            out += [" | ".join(str(c) for c in r) for r in p[2]]
    return "\n".join(out)


def _cell(c):
    t = html.escape(str(c))
    if re.match(r"^[+-]\$", str(c)):
        return f'<span style="color:{"#1a7f37" if str(c)[0] == "+" else "#cf222e"}">{t}</span>'
    return t


def _render_html(parts, has_chart):
    css = ("body{font-family:Arial,Helvetica,sans-serif;font-size:13px;color:#222}h2{font-size:15px;margin:18px 0 6px;"
           "border-bottom:2px solid #ddd}table{border-collapse:collapse;margin:6px 0}th,td{border:1px solid #ddd;padding:4px 7px;"
           "text-align:left;vertical-align:top}th{background:#f3f4f6}p{margin:6px 0}")
    out = [f"<html><head><meta charset='utf-8'><style>{css}</style></head><body>",
           "<h1 style='font-size:17px'>Polymarket — paper trading</h1>"]
    for p in parts:
        if p[0] == "h":
            out.append(f"<h2>{html.escape(p[1])}</h2>")
        elif p[0] == "p":
            out.append(f"<p>{html.escape(p[1]).replace(chr(10), '<br>')}</p>")
        elif p[0] == "img" and has_chart:
            out.append("<img src='cid:evo' style='max-width:100%'>")
        elif p[0] == "t":
            out.append("<table><tr>" + "".join(f"<th>{html.escape(h)}</th>" for h in p[1]) + "</tr>")
            out += ["<tr>" + "".join(f"<td>{_cell(c)}</td>" for c in r) + "</tr>" for r in p[2]]
            out.append("</table>")
    out.append("<p style='color:#888'>Paper trading: aucun ordre réel. Ceci n'est pas un conseil financier.</p></body></html>")
    return "".join(out)


def send_email_html(subject, plain, html_body, png=None):
    s, pw, r = (os.environ.get(k) for k in ("EMAIL_SENDER", "EMAIL_PASSWORD", "EMAIL_RECIPIENT"))
    if not (s and pw and r):
        print("Identifiants email absents: rapport enregistré dans data/daily_email.html seulement.")
        return None
    try:
        msg = MIMEMultipart("related")
        msg["From"], msg["To"], msg["Subject"] = s, r, subject
        alt = MIMEMultipart("alternative")
        msg.attach(alt)
        alt.attach(MIMEText(plain, "plain", "utf-8"))
        alt.attach(MIMEText(html_body, "html", "utf-8"))
        if png:
            img = MIMEImage(png, "png")
            img.add_header("Content-ID", "<evo>")
            img.add_header("Content-Disposition", "inline", filename="evolution.png")
            msg.attach(img)
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as srv:
            srv.login(s, pw)
            srv.sendmail(s, r, msg.as_string())
        return True
    except Exception as e:
        print(f"Échec envoi email: {e}")
        return False
