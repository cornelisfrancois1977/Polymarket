## Polymarket paper — 2026-12-02 02:01 UTC

Equity $984.25 (départ $1,000, -1.6%) | cash $769.00 | 18 paris ouverts | exposition $231.00
Paris clos: 0

**Poids appris:** stat 0%, ml 0%, gemini 0% (le prix garde 100%)
**Skill backtest vs prix (Brier):** {'platt': -0.0051, 'logit': -0.0118, 'hgb': -0.0727} sur 536 marchés
**Skill LIVE vs prix (résolutions réelles):** stat: n=0, trop tôt | ml: n=0, trop tôt | gemini: n=0, trop tôt | weather: n=0, trop tôt | final: n=0, trop tôt
**Météo:** poids 30% | 0 événements résolus (preuve requise: 25)

| Pari | Côté | Mise | Entrée | Valeur | Fin | Commentaire Gemini |
|---|---|---|---|---|---|---|
| Will the highest temperature in London be 13°C on November 30? | NO | $20.00 | 0.45 | $25.93 | 11-30 | Pari cohérent : station EGLC, unité °C, date (30 nov. 2026), échéance (~2 j) et intervalle [13, 13] conformes aux règles. Paramètres météo réalistes et edge de 11,8 % crédible. |
| Will the highest temperature in Beijing be 17°C on November 30? | NO | $20.00 | 0.61 | $19.84 | 11-30 | (audit Gemini indisponible) |
| Will the highest temperature in Tokyo be 15°C on November 29? | NO | $19.91 | 0.08 | $0.00 | 11-29 | (audit Gemini indisponible) |
| Will the highest temperature in Toronto be 10°C on November 29? | NO | $19.91 | 0.66 | $29.70 | 11-29 | Pari cohérent : station CYYZ, unité °C, bande [10, 10] et date du 29/11/2026 alignées avec les règles. Edge de 7,8 % réaliste, liquidité suffisante et aucun doublon détecté. |
| Will the highest temperature in Paris be 8°C on December 1? | NO | $19.07 | 0.48 | $19.07 | 12-01 | Paramètres cohérents (station LFPB, date 2026-12-01, unité Celsius). Modèle et liquidité alignés. Pas d'aberration détectée. |
| Will the highest temperature in Munich be 1°C on December 1? | NO | $15.13 | 0.39 | $0.00 | 12-01 | Pari cohérent. Données météo cohérentes avec la station EDDM, échéance très proche, edge et liquidité acceptables pour ce bot fictif. |
| Will the highest temperature in New York City be between 58-59°F on November 29? | NO | $13.30 | 0.72 | $17.85 | 11-29 | (audit Gemini indisponible) |
| Will the highest temperature in London be 14°C on December 2? | NO | $12.86 | 0.32 | $9.50 | 12-02 | Paramètres cohérents. Station EGLC, unité Celsius et date cible alignées. L'écart est modéré et la liquidité suffisante pour ce petit montant fictif. |
| Will the highest temperature in Munich be 0°C on December 2? | NO | $11.59 | 0.59 | $11.59 | 12-02 | Pari cohérent. Données météo claires pour EDDM, modèle probabiliste solide et edge crédible sans ambiguïté sur les règles ou les unités. |
| Will the highest temperature in London be 14°C on December 1? | NO | $11.20 | 0.29 | $32.62 | 12-01 | Paramètres cohérents, station EGLC correcte, date future (décembre 2026) avec un lead time de 0 jour incohérent avec l'année mais accepté pour le test papier. |
| Will the highest temperature in Tel Aviv be 22°C on December 1? | NO | $11.09 | 0.39 | $11.09 | 12-01 | Parametres coherents, station LLBG correcte, echeance 2026-12-01 (attention a l'annee lointaine, mais donnees valides). Liquidite faible mais mise minime. |
| Will the highest temperature in Beijing be 9°C on November 29? | NO | $11.02 | 0.65 | $17.07 | 11-29 | Pari cohérent : station ZBAA, date (29/11/2026) et unité (°C) conformes. Prévision de 6,5°C (±1,2°C) rendant 9°C peu probable, edge crédible (13,6%) et mise adaptée à la liquidité. |
| Will the highest temperature in New York City be between 56-57°F on November 29? | NO | $9.94 | 0.44 | $0.02 | 11-29 | Station KLGA, date et bande [56,57] °F cohérentes avec la prévision (11,7 °C ≈ 53,1 °F). Edge crédible (12,8 %) et prix d'entrée cohérent, sans doublon. |
| Will the highest temperature in Amsterdam be 8°C or higher on November 30? | NO | $8.98 | 0.43 | $10.35 | 11-30 | Pari cohérent : station EHAM, unité °C, date et seuil ≥8°C conformes aux règles. Prévision (6,4°C) favorable au NO, edge crédible (7,1%) et mise adaptée à la liquidité. |
| Will the highest temperature in Jeddah be 34°C on November 29? | NO | $8.66 | 0.43 | $0.00 | 11-29 | Station OEJN, date du 29/11/26, unité °C et bande [34,34] conformes aux règles. Prévision 33,6°C cohérente, edge de 10,1% crédible et mise raisonnable par rapport à la liquidité. |
