# 2026-12-17 — Onboarding structuré et reprenable

## Contexte

La readiness tenant indiquait la prochaine question utile, mais le parcours
restait associé à la conversation locale du navigateur. Les états de reprise,
de proposition, d'application, de blocage et d'annulation n'étaient pas
persistés explicitement.

## Changement

Les sessions Chat peuvent désormais être typées `onboarding` et porter une
machine d'état bornée. Une API administrateur démarre, retrouve, rafraîchit ou
annule le parcours. La préparation d'une proposition, sa confirmation et la
relecture des domaines font évoluer l'état sans stocker de données métier dans
Chat Agent. Le repository Mongo recherche la dernière session d'onboarding par
tenant et sujet afin de permettre la reprise sur un autre appareil.

## Impact

Le contrat REST ajoute quatre routes tenant-scoped et un index MongoDB
compatible avec les documents existants. Les mutations métier continuent à
passer par les propositions confirmées, leur contrôle de version et leur
relecture. Aucun secret, profil foyer ou contenu de recette supplémentaire
n'est dupliqué dans Chat Agent.
