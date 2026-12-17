# Rekipe Chat Agent

Service conversationnel transverse de Rekipe. Il conserve un historique court,
interroge exclusivement la gateway MCP unifiee et transforme toute mutation
autorisee en proposition persistante avant execution.

## Frontieres

- API REST/SSE : `http://127.0.0.1:8056`
- Gateway consommee : `http://127.0.0.1:8051/mcp`
- Base MongoDB : `rekipe-chat-agent`
- Aucun endpoint MCP propre et aucune entite Recipe, Planning ou Shopping.
- Sessions : 7 jours et 50 messages maximum.
- Propositions confirmables : 15 minutes ; trace expurgee : 30 jours.

L'architecture et les alternatives sont documentees par l'ADR-0006 du
workspace Rekipe.

## Contrat HTTP

| Methode | Route | Role |
|---|---|---|
| `GET` | `/v1/onboarding/readiness` | Relire les preuves détenues par les domaines |
| `POST` | `/v1/onboarding/sessions` | Démarrer ou reprendre le parcours structuré |
| `GET` | `/v1/onboarding/sessions/current` | Retrouver le parcours sur un autre appareil |
| `POST` | `/v1/onboarding/sessions/{uuid}/refresh` | Revalider l'état métier réel |
| `POST` | `/v1/onboarding/sessions/{uuid}/cancel` | Annuler le parcours sans mutation métier |
| `POST` | `/v1/chat/sessions` | Creer une session |
| `GET` | `/v1/chat/sessions` | Lister les sessions du sujet et du tenant |
| `GET` | `/v1/chat/sessions/{uuid}` | Relire une session et son historique |
| `POST` | `/v1/chat/sessions/{uuid}/messages/stream` | Envoyer un message et recevoir les evenements SSE |
| `GET` | `/v1/chat/proposals/{uuid}` | Relire une proposition |
| `POST` | `/v1/chat/proposals/{uuid}/confirm` | Confirmer le digest affiche |
| `POST` | `/v1/chat/proposals/{uuid}/cancel` | Annuler sans mutation |

Evenements SSE : `started`, `progress`, `tool_started`, `tool_finished`,
`text_delta`, `proposal`, `completed` et `error`.

## Onboarding reprenable

Le parcours d'onboarding est une session de conversation typée. Il conserve
uniquement son état technique (`not_started`, `collecting`, `proposal_ready`,
`applying`, `blocked`, `completed` ou `cancelled`) ; les personnes,
préférences et recettes restent détenues par leurs domaines. Chaque reprise
relit la readiness réelle et réutilise la même session pour le couple
tenant/sujet, y compris depuis un autre appareil. Une confirmation passe par
la proposition MCP idempotente habituelle, puis le résultat est relu avant de
marquer le parcours terminé. Une annulation ne déclenche aucune écriture
métier et un redémarrage crée une nouvelle session isolée.

## Securite des outils

La decouverte MCP ne donne aucun droit. Les noms autorises sont enumeres dans
`application/policy.py` :

- les lectures passent par `read_calls` ;
- les mutations allowlistees produisent une `MutationProposal` ;
- une demande naturelle de creation ou d'import de recette contenant une URL
  est routee vers `recipe_creator_ai_create_recipe_from_url`, puis confirmee
  avant d'appeler l'agent IA specialise ;
- un doublon detecte n'est pas cree silencieusement : l'utilisateur peut
  demander explicitement « cree-la quand meme », ce qui produit une nouvelle
  proposition confirmable avec `allow_duplicate=true` ;
- un ajout explicite au planning est applique dans le meme tour uniquement si
  la recherche ne retourne qu'une recette candidate correspondant a l'item ;
- la recherche classe le catalogue Recipe par titre, sous-titre, description,
  type, tags et ingredients, sans dupliquer les recettes dans une base
  vectorielle ; accents, variantes usuelles et fautes simples sont toleres ;
- plusieurs recettes candidates provoquent une demande de choix numerotee sans
  ecriture ; la reponse de selection applique directement l'ajout choisi ;
- les ajouts et deplacements utilisent `planning_patch_calendar`, contrat
  canonique qui etend le calendrier perpetuel aux dates demandees ;
- la relecture d'un creneau passe par le calendrier Meal Planner couvrant les
  dates modifiees, afin d'utiliser ses participants calcules ;
- un creneau sans participant n'est jamais modifie et la reponse propose, si
  possible, des creneaux proches auxquels une personne participe ;
- un deplacement est une seule proposition atomique `remove_item` + `add_item`
  et reste soumis a une confirmation metier lisible ;
- les suppressions, purges, fusions, synchronisations et operations
  administratives sont absentes ;
- une confirmation relit la cible, controle son empreinte/version, acquiert
  atomiquement la proposition, appelle l'outil une fois, puis relit le resultat ;
- une issue downstream incertaine devient `in_doubt` et n'est jamais retentee.
- les sorties MCP riches sont bornées uniquement dans le prompt du modèle ; les
  controles deterministes conservent la reponse complete et le modèle peut
  relire une fiche précise si l'échantillon signale une troncature.

L'ajout d'un outil suit `SKILLS.md` et exige les tests de proposition,
confirmation, stale, idempotence et relecture. L'exception additive exige aussi
des tests de resolution unique, de faute de frappe, de recherche descriptive,
d'ambiguite sans ecriture, de creneau vide et de selection explicite.

## Authentification

OAuth est active par defaut. Le service valide signature, issuer, audience,
expiration, sujet et role `rekipe:mcp-access`. Il propage uniquement :

- `Authorization` ;
- `X-Rekipe-Tenant-Id` ;
- `X-Request-ID` ;
- `traceparent` / `tracestate`.

Le mode local explicite `REKIPE_CHAT_AUTH_DISABLED=true` exige toujours
`REKIPE_TENANT_ID` et `REKIPE_MEMBERSHIP_ID` dans l'environnement. Une session
ou proposition n'est visible que par le meme couple sujet/tenant.

## Configuration

| Variable | Defaut | Usage |
|---|---|---|
| `REKIPE_CHAT_HOST` | `127.0.0.1` | Adresse d'ecoute |
| `REKIPE_CHAT_PORT` | `8056` | Port API |
| `REKIPE_CHAT_GATEWAY_URL` | `http://127.0.0.1:8051/mcp` | Endpoint MCP unique |
| `REKIPE_CHAT_GATEWAY_TIMEOUT_SECONDS` | `300` | Timeout des actions MCP longues |
| `REKIPE_CHAT_MONGODB_URL` | `mongodb://127.0.0.1:5971` | MongoDB |
| `REKIPE_CHAT_AUTH_DISABLED` | `false` | Bypass local explicite |
| `REKIPE_CHAT_AUTH_ISSUER_URL` | - | Issuer Keycloak |
| `REKIPE_CHAT_AUTH_JWKS_URI` | - | JWKS Keycloak |
| `REKIPE_CHAT_AUTH_AUDIENCE` | `rekipe-chat-agent` | Audience attendue |
| `REKIPE_CHAT_LLM_MODEL` | `gpt-5.4-mini` | Modele pydantic-ai |
| `REKIPE_CHAT_LLM_TIMEOUT_SECONDS` | `90` | Timeout fournisseur |
| `REKIPE_CHAT_LLM_MAX_TOKENS` | `4096` | Budget de sortie par decision |

Le secret OpenAI est resolu par Vault au chemin local deja provisionne
`rekipe/meal-planner-agent/openai`. Il n'est jamais copie dans MongoDB, les
logs, les evenements SSE ou la configuration versionnee.

## Lancement local

Depuis la racine du workspace, le chemin canonique provisionne Vault et injecte
son contexte au processus :

```bash
./rekipe_dev.sh up mcp-gateway
./rekipe_dev.sh up chat-agent
```

Lancement manuel si MongoDB, Vault et la gateway sont deja disponibles :

```bash
uv sync --frozen --group dev
REKIPE_CHAT_AUTH_DISABLED=true uv run --frozen python main.py
```

Smoke local :

```bash
curl -fsS -X POST http://127.0.0.1:8056/v1/chat/sessions \
  -H 'X-Rekipe-Tenant-Id: fc880718-cfc4-57e4-b7c5-2ceaad4199af'
```

## Qualite

```bash
make quality
make precommit
uv build
docker build .
```

Les audits techniques ne contiennent que des identifiants de correlation,
identifiants conversationnels, outils allowlistes, resultats, durees et
consommation modele. Sujet et tenant sont haches ; prompts, arguments, bearers
et resultats metier ne sont pas journalises.
