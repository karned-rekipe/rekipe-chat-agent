# SKILLS.md — `rekipe-chat-agent`

## SK-CHAT01 — Autoriser un nouvel outil de lecture

1. Ajouter son nom exact a `READ_TOOL_ALLOWLIST`.
2. Verifier que le tool n'a aucun effet de bord, y compris cout fournisseur.
3. Ajouter un test d'autorisation et un test de contexte tenant.
4. Documenter l'outil dans le README.

## SK-CHAT02 — Autoriser une nouvelle mutation

1. Ajouter une `MutationSpec` exacte avec lecture de cible si elle existe.
2. Implementer la projection `before`/`after` et la relecture persistante.
3. Tester proposition sans ecriture, confirmation, annulation, stale,
   double-confirmation et issue incertaine sans retry. Pour un ajout de recette
   au planning, tester aussi le candidat unique applique dans le meme tour et
   plusieurs candidats sans ecriture.
4. Documenter l'impact et ajouter une entree au journal du workspace.

## SK-CHAT03 — Valider une conversation sur Kael

1. Utiliser un tenant et une identite de test explicites.
2. Prouver une lecture sans mutation.
3. Prouver qu'une mutation generale ne fait que proposer.
4. Prouver qu'un ajout explicite avec une recette unique est applique dans le
   meme tour, puis relire l'objet persiste.
5. Prouver que plusieurs recettes candidates demandent un choix sans ecriture.
6. Confirmer une proposition generale et verifier l'absence de seconde ecriture.
7. Supprimer la donnee de test par le chemin metier autorise et prouver son
   absence. Ne jamais utiliser un outil `purge_all`.
