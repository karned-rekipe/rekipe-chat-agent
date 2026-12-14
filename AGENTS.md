# AGENTS.md — `rekipe-chat-agent`

Lire d'abord le `AGENTS.md` du workspace Rekipe et l'ADR-0006.

## Role

Ce service possede uniquement la conversation : sessions courtes, messages,
propositions de mutation et audit expurge. Il ne possede aucune entite Recipe,
Meal Planner ou Shopping. Toute lecture ou action metier passe exclusivement
par `mcp-gateway`.

## Regles obligatoires

- Architecture hexagonale : `domain` ne depend que de Pydantic et de la
  bibliotheque standard.
- Deny-by-default : un outil MCP decouvert n'est jamais automatiquement expose
  au modele.
- Les lectures allowlistees peuvent etre executees pendant un tour.
- Une ecriture allowlistee cree toujours une proposition persistante.
- La creation IA d'une recette depuis une URL utilise exclusivement l'outil
  gateway `recipe_creator_ai_create_recipe_from_url`, reste confirmable et ne
  force un doublon qu'apres une demande explicite de l'utilisateur.
- Seul l'ajout explicite d'une recette unique dans un creneau de planning peut
  etre applique dans le meme tour, apres les memes controles de cible, version,
  digest et acquisition atomique qu'une confirmation. Toute ambiguite ou autre
  mutation reste soumise a confirmation.
- Les suppressions, purges et operations administratives restent interdites.
- Une ecriture n'est jamais retentee automatiquement.
- Le bearer, le tenant et la correlation sont propages par liste fermee.
- Une session et une proposition restent liees a leur sujet et tenant.
- Ne jamais journaliser bearer, prompt, arguments ou reponse MCP.
- MongoDB est l'adaptateur de production ; la memoire est reservee aux tests.
- Tests >= 80 %, `make quality` et `make precommit` avant PR.

## Ports

- API REST/SSE : `8056`
- Probes : `9056`
- Gateway MCP consommee : `8051/mcp`

Le service n'expose pas de MCP propre. Le port `8054` reste libre.
