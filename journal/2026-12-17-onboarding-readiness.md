# 2026-12-17 — Readiness et onboarding conversationnel

## Contexte

Un tenant neuf doit pouvoir reprendre un parcours adaptatif jusqu’à une première
recette sans stocker une copie transverse de ses données métier.

## Changement

Le Chat Agent agrège en lecture les preuves détenues par Tenant Access, la
gateway, Meal Planner et Recipe. Le contrat classe chaque preuve, indique son
propriétaire et ses outils de correction, puis propose la prochaine question.
Le prompt autorise les configurations minimales et les quatre modes de première
recette tout en conservant la confirmation humaine des mutations.

## Impact

Nouvelle route `GET /v1/onboarding/readiness`. Les sessions existantes restent
la reprise conversationnelle ; l’état réel est relu à chaque démarrage.
