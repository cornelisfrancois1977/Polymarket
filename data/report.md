## Polymarket paper — 2026-12-05 15:01 UTC

Equity $914.68 (départ $1,000, -8.5%) | cash $884.76 | 5 paris ouverts | exposition $31.64
Paris clos: 32 | taux de réussite 31% | ROI sur mises -23.1%

**Poids appris:** stat 0%, ml 0%, gemini 25% (le prix garde 75%)
**Skill backtest vs prix (Brier):** {'platt': -0.0051, 'logit': -0.0118, 'hgb': -0.0727} sur 536 marchés
**Skill LIVE vs prix (résolutions réelles):** stat: n=0, trop tôt | ml: n=0, trop tôt | gemini: n=0, trop tôt | weather: -285.7% (n=500) | final: -0.9% (n=500)
**Météo:** poids 0% | 219 événements résolus (preuve requise: 25) | biais °C / échelle sigma: LEMD -0.2/x0.97, KDAL +0.1/x0.92, LTFM -0.1/x0.88, VHHH +0.2/x0.93, MPMG +0.2/x0.93, KAUS +0.2/x0.86, OEJN +0.3/x0.82, KDEN -0.0/x0.98, SBGR -0.0/x0.82, EPWA +0.2/x0.84, FACT +0.1/x0.88, KMIA +0.5/x0.93, RCSS +0.5/x1.01, CYYZ +0.2/x0.88, LLBG +0.2/x0.86, RJTT +0.3/x0.84, KSFO +0.1/x0.85, LIMC +0.3/x0.93, ZSPD +0.2/x0.99, WSSS +0.5/x0.97, LFPB +0.2/x1.08, NZWN +0.8/x1.10, EHAM +0.0/x0.78, EDDM -0.6/x0.95, KHOU +0.4/x1.04, EFHK +0.1/x0.87, ZUUU -0.2/x1.12, SAEZ +0.2/x0.95, EGLC +0.3/x0.80, ZBAA +0.6/x0.93, KLAX +0.1/x0.85, ZUCK +0.0/x0.96, WMKK +0.2/x1.06, KORD +0.1/x0.93, RKPK +0.3/x0.92, KATL +0.0/x0.85, KSEA +0.2/x0.84, OPKC +0.2/x0.90, ZHHH -0.1/x1.10, ZSQD -0.0/x0.95, MMMX +0.0/x0.86, LTAC +0.1/x0.86, UUWW -0.1/x0.93, KLGA +0.3/x0.87, ZGSZ +0.2/x0.91, RKSI +0.2/x0.89, RPLL +0.2/x1.02, VILK -0.1/x0.82, ZGGG +0.2/x1.07

| Pari | Côté | Mise | Entrée | Valeur | Fin | Commentaire Gemini |
|---|---|---|---|---|---|---|
| Will the highest temperature in Busan be 14°C or below on December 5? | NO | $8.59 | 0.87 | $9.82 | 12-05 | Pari cohérent. Données météo claires pour RKPK, source officielle METAR sans ambiguïté, et edge modeste aligné avec la liquidité. |
| Will the highest temperature in Ankara be 5°C on December 5? | NO | $6.53 | 0.56 | $11.75 | 12-05 | Pari cohérent. Données météo cohérentes, station LTAC correcte, échéance très proche (décembre 2026 est probablement une coquille dans l'énoncé mais la date cible 2026-12-05 concorde avec les règles). |
| Will the highest temperature in Milan be 11°C on December 5? | NO | $6.00 | 0.76 | $7.93 | 12-05 | Donnees coherentes. Station LIMC, date 2026-12-05, temperature 11°C, ecart-type et previsions meteorologiques plausibles. Pas d'aberration detectee. |
| Will the highest temperature in Munich be -1°C on December 5? | NO | $5.43 | 0.16 | $0.07 | 12-05 | Pari cohérent. Modèle aligné avec les données météo (station EDDM, prévision 0.3°C), risque et liquidité maîtrisés pour ce test en paper trading. |
| Will the highest temperature in London be 10°C on December 5? | NO | $5.09 | 0.15 | $0.35 | 12-05 | Pari cohérent. Les règles météo (EGLC, Celsius, METAR) sont respectées et l'écart avec le modèle reste plausible pour cette liquidité. |
