import math

# ==========================================
# 1. FUSION DE PROBABILITÉ (p_final)
# ==========================================
def compute_blended_probability(p_mkt: float, p_weather: float, w_weather: float = 0.30) -> float:
    """
    Fusionne la probabilité du marché et du modèle météo en espace log-odds (logit).
    Le log-odds évite que le marché n'écrase ton signal météo sur les extrêmes.
    """
    # Sécurisation des bornes pour éviter log(0)
    eps = 1e-4
    p_mkt = max(eps, min(1.0 - eps, p_mkt))
    p_weather = max(eps, min(1.0 - eps, p_weather))
    
    w_mkt = 1.0 - w_weather
    
    logit_mkt = math.log(p_mkt / (1.0 - p_mkt))
    logit_weather = math.log(p_weather / (1.0 - p_weather))
    
    logit_final = (w_mkt * logit_mkt) + (w_weather * logit_weather)
    p_final = 1.0 / (1.0 + math.exp(-logit_final))
    
    return round(p_final, 6)


# ==========================================
# 2. ANTI-CORRÉLATION DÉTERMINISTE (HARD BLOCK)
# ==========================================
def has_correlated_position(event_id: str, positions: dict) -> bool:
    """Bloque tout pari si une position est déjà ouverte sur le même événement."""
    return any(str(pos.get("event")) == str(event_id) for pos in positions.values())


# ==========================================
# 3. SIZING SÉCURISÉ (KELLY + CAP DYNAMIQUE)
# ==========================================
def compute_safe_stake(
    p_side: float,
    price: float,
    bankroll: float,
    kelly_fraction: float = 0.25,
    max_stake: float = 20.0
) -> float:
    """Calcule la mise avec protection contre les cotes asymétriques ("loterie")."""
    # Filtre anti-loterie : pas de pari si probabilité de gain < 25% ou cote < 0.15
    if p_side < 0.25 or price < 0.15 or price >= 0.95:
        return 0.0

    b = (1.0 - price) / price
    q = 1.0 - p_side
    kelly = (b * p_side - q) / b
    
    if kelly <= 0:
        return 0.0

    raw_stake = bankroll * kelly * kelly_fraction

    # Plafond progressif : réduit la mise max si le prix d'entrée est bas (< 0.50)
    dynamic_cap = min(max_stake, max_stake * (price / 0.50))

    return round(min(raw_stake, dynamic_cap), 2)


# ==========================================
# 4. PIPELINE COMPLET D'EXÉCUTION (À APPELER DANS TA BOUCLE)
# ==========================================
def process_trade_candidate(candidate: dict, state: dict, gemini_audit_fn) -> dict:
    """
    Pipeline complet : Anti-doublon -> Calcul p_final -> Sizing -> Audit Fail-Safe.
    """
    market_id = str(candidate["id"])
    event_id = str(candidate["event"])
    side = candidate["side"]  # "YES" ou "NO"
    price = float(candidate["price"])
    
    # --- ÉTAPE A : Blocage dur des doublons AVANT tout appel API ---
    if has_correlated_position(event_id, state["positions"]):
        return {
            "action": "VETO",
            "reason": f"Hard block : position déjà ouverte sur l'événement {event_id}"
        }

    # --- ÉTAPE B : Recalcul propre de p_final ---
    w_weather = state.get("skill_log", {}).get("2026-11-28", {}).get("w", {}).get("weather", 0.30)
    p_yes_final = compute_blended_probability(
        p_mkt=candidate["p_mkt"],
        p_weather=candidate["weather"],
        w_weather=w_weather
    )
    
    p_side = p_yes_final if side == "YES" else (1.0 - p_yes_final)
    edge = round(p_side - price, 4)

    if edge < 0.07:  # Ton seuil minimum actuel (~7%)
        return {"action": "IGNORE", "reason": f"Edge insuffisant ({edge:.1%})"}

    # --- ÉTAPE C : Sizing sécurisé ---
    stake = compute_safe_stake(
        p_side=p_side,
        price=price,
        bankroll=state["cash"]
    )
    if stake < 2.0:  # Mise minimale pour éviter les micro-ordres
        return {"action": "IGNORE", "reason": "Mise calculée trop faible ou cote extrême"}

    # --- ÉTAPE D : Audit Gemini avec mode dégradé sécurisé (SKIP) ---
    audit_status, audit_comment = gemini_audit_fn(candidate, p_side, edge, stake)

    if audit_status == "VETO":
        return {"action": "VETO", "reason": audit_comment}
    
    elif audit_status == "SKIP":
        # Mode Fail-Safe : exige au moins 10% d'edge et divise la mise par 2
        if edge >= 0.10:
            stake = round(stake * 0.5, 2)
            audit_comment = f"[MODE DÉGRADÉ - Mise 50%] {audit_comment}"
        else:
            return {"action": "VETO", "reason": "Audit indisponible et edge < 10%"}

    # --- ÉTAPE E : Validation finale ---
    return {
        "action": "OPEN",
        "id": market_id,
        "side": side,
        "stake": stake,
        "price": price,
        "p_final": p_yes_final,
        "edge": edge,
        "audit": audit_status,
        "why": audit_comment
    }
