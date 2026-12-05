# TA-agents

Headless assistant runtime for **Talent Angels**. One main assistant
interprets a natural-language question, searches **every attached taxonomy**
(ESCO, O*NET and SFIA today; more suites register the same way), and returns a
cited JSON answer with tokens and cost.

`--suite` / API `suite` forces one taxonomy for debugging. Pathfind walks
`enumerate_paths` **per suite** (never ESCO→O*NET without a crosswalk).
Evaluate ranks those paths with a named policy. Cross-suite identity
(crosswalks) is still out of scope.

Sibling graph library: [`TA-taxonomies`](https://github.com/LFX-Talent-Angels/TA-taxonomies).
Workspace policy: [`TA-workspace`](https://github.com/LFX-Talent-Angels/TA-workspace).
Internals: [`ARCHITECTURE.md`](./ARCHITECTURE.md).

---

## What you get

```text
you  →  CLI or FastAPI (/docs)
           →  main assistant (LLM tool loop)
                 →  search_nodes / get_neighbors / enumerate_paths
                       →  Neo4j (ESCO, O*NET, SFIA, … attached suites)
```

- CLI prints one JSON object (`answer`, `plan`, `tools`, `tokens`, `cost_usd`).
- API is the same turn. Swagger: `http://127.0.0.1:8000/docs`.
- `.env` is loaded automatically (cwd, then repo root). Shell exports win.
---

## Prerequisites

- Python **3.11+**
- Docker (local Neo4j)
- ESCO English **DATABASE** xlsx (CC BY 4.0) — not in git
- An LLM key (optional — deterministic capabilities work without one). Start `ta-agent` to configure one interactively, use `/connect` inside the chat, or run `ta-agent setup`. See [`.env.example`](./.env.example) and [`docs/interfaces.md`](./docs/interfaces.md#bring-your-own-llm).

This README assumes the workspace layout:

```text
TA-workspace/
  TA-agents/        ← you are here
  TA-taxonomies/    ← graph loader + EscoSuite tools
```

Install the sibling [`TA-taxonomies`](https://github.com/LFX-Talent-Angels/TA-taxonomies)
package from official **`dev`** for day-to-day integration (suite contract,
ESCO loader, indexed Locate tools). Use `main` only when you intentionally
want the last promoted publish cut.

---

## 1. Start Neo4j (once)

```bash
cd ../TA-taxonomies
docker compose up -d
docker compose ps          # wait until ta-neo4j is healthy
```

| | |
| --- | --- |
| Browser | http://localhost:7474 |
| Bolt | `bolt://localhost:7687` |
| User / password | `neo4j` / `taxonomies-dev` |

Do **not** run `docker compose down -v` — that deletes the volume.

---

## 2. Install taxonomies and load the **full** graphs (once)

TA-agents attaches five taxonomies: ESCO, O*NET, SFIA, BLS and JobTech. Their
data is not in git; each teammate loads it once. The commands for all five,
the download links and the **expected counts** are in the TA-taxonomies
README, section "Load the full taxonomies". ESCO is shown step by step below;
the others follow the same pattern.

The small **fixture** (61 nodes) is for CI only. `--mode fixture` **wipes**
whatever is in this Neo4j. Do not run it against the demo database.

```bash
cd ../TA-taxonomies
git fetch origin
git switch dev

python3 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pip install openpyxl

# xlsx must include occupations_en.xlsx
export ESCO_DATA_DIR=data/esco/raw/DATABASE
ls "$ESCO_DATA_DIR/occupations_en.xlsx"

# This replaces the graph (loader default is wipe). Run it ONCE.
python -m ta_taxonomies.suites.esco.load --mode full
```

Already have a full graph from an older taxonomies tip? Do **not** reload
fixture. Apply schema only so the Locate full-text index exists:

```bash
python - <<'PY'
from ta_taxonomies.suites.esco.db import neo4j_driver
from ta_taxonomies.suites.esco.schema import apply_schema
with neo4j_driver() as (driver, database):
    apply_schema(driver, database)
PY
```

Download the English DATABASE package from
[ESCO download](https://esco.ec.europa.eu/en/use-esco/download) if
`data/esco/raw/DATABASE/` is empty (gitignored).

### Validate the load (must look like thousands, not 61)

```bash
python - <<'PY'
from ta_taxonomies.suites.esco.db import neo4j_driver
with neo4j_driver() as (driver, database):
    with driver.session(database=database) as s:
        print("nodes", s.run("MATCH (n) RETURN count(n) AS c").single()["c"])
        print("occupations", s.run("MATCH (n:Occupation) RETURN count(n) AS c").single()["c"])
        print("nurse", s.run(
            "MATCH (n:Occupation) WHERE toLower(n.pref_label) CONTAINS 'nurse' "
            "RETURN count(n) AS c"
        ).single()["c"])
PY
```

| Check | Fixture (wrong for demo) | Full ESCO (good) |
| --- | ---: | ---: |
| Nodes | 61 | ~18,000 |
| Occupations | 6 | ~3,039 |
| `nurse` occupations | 0 | many |

Or in Neo4j Browser:

```cypher
MATCH (n) RETURN count(n) AS nodes;
MATCH (n:Occupation) WHERE toLower(n.pref_label) CONTAINS 'nurse'
RETURN n.pref_label LIMIT 10;
```

### Build the vector indexes (once, free, ~1 minute)

Tier-5 search (natural-language job descriptions with no keyword match) needs
the label embeddings. The model runs locally; no key is needed.

```bash
pip install sentence-transformers
export NEO4J_URI=bolt://localhost:7687 NEO4J_USER=neo4j NEO4J_PASSWORD=taxonomies-dev
python -m ta_taxonomies.suites.esco.embed
python -m ta_taxonomies.suites.onet.embed
python -m ta_taxonomies.suites.sfia.embed
python -m ta_taxonomies.suites.bls.embed
python -m ta_taxonomies.suites.jobtech.embed
```

Check the counts against the table in the TA-taxonomies README ("Check your
load"), e.g. `MATCH (n:EscoNode) RETURN count(n), count(n.label_embedding)`
gives 18,237 and 18,237. Taxonomies before the keyset-pagination fix embedded
only about half — re-run to fill the gaps.

**Keep the graph:** never `--mode fixture` and never `pytest tests/suites/esco`
against this Bolt URL (those tests reload the fixture and wipe full data).

---

## 3. Install TA-agents

```bash
cd ../TA-agents
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pip install -e ../TA-taxonomies
cp .env.example .env
```

`pyproject.toml` pins `ta-taxonomies` to a commit. `uv sync` and `uv run`
reinstall that pin over your local checkout. If the app logs "ta-taxonomies
has no bls, jobtech suite; not attached", your installed taxonomies predate
those suites: re-run `pip install -e ../TA-taxonomies`, or move the pin to a
newer `dev` commit.

Edit `.env` (never commit it):

```dotenv
# Do not leave this as none for a live run
LLM_PROVIDER=litellm
LLM_MODEL=openrouter/poolside/laguna-s-2.1:free
OPENROUTER_API_KEY=sk-or-...
ANSWER_MODE=natural
LLM_REASONING_ENABLED=false

NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=taxonomies-dev
```

Any OpenRouter model slug works as `openrouter/<vendor>/<model>`. The CLI
reads `.env` by itself; you do not need `source .env`.

"We covered this before" recall is on by default (`TA_RECALL=hybrid`): keyword
recall over your past turns (SQLite FTS5), with meaning-based recall consulted
only when keyword finds nothing. Meaning-based recall uses a **free, local**
model (`all-MiniLM-L6-v2`, the same one the taxonomy vector indexes use):

```bash
pip install -e ".[local-embed]"   # optional; without it recall is keyword-only
```

Turns are indexed as they are recorded — no rebuild, no API key, and your
questions never leave the machine. `TA_RECALL=lexical` is keyword only;
`TA_RECALL=off` disables recall. Measured on the 43-query recall corpus with
the local model:

| mode | unanswered | p@1 | irrelevant hits |
|---|---|---|---|
| `lexical` | 2/36 | 0.917 | 0 |
| `hybrid` (default) | **1/36** | **0.917** | **0** |

Reproduce with `python -m talent_angels.evals.recall --vector --calibrate`
(prints the score bands the relevance floor separates). `vector` alone is not
recommended: a dense retriever never says "nothing here is relevant".
Recall adds a small block to the system prompt only —
`src/talent_angels/memory/retrieval.py` owns both the seam and the budget.

Offline tests still use `LLM_PROVIDER=none` (pytest sets that).

---

## 4. Query

```bash
cd ../TA-agents
source .venv/bin/activate

python -m talent_angels.cli query "Where is nurse in ESCO?"
python -m talent_angels.cli query "What essential skills does a software developer need?"
python -m talent_angels.cli query "developer"
python -m talent_angels.cli query "What is the skill path from data analyst to data scientist?"

# O*NET is a second suite on the same Neo4j, not a merge. Default remains ESCO.
python -m talent_angels.cli query --suite onet "Where is Software Engineer?"
python -m talent_angels.cli connect --suite onet "What skills does a software developer need?"

# SFIA 9 is a third suite (skills + levels, no occupations). Codes resolve exactly.
python -m talent_angels.cli locate --suite sfia "PROG"
python -m talent_angels.cli locate --suite sfia "PROG-4"

# Graph-Mapper: one name in, one cited JSON map out, no model call. No --suite = every
# taxonomy merged (official BLS-O*NET and JobTech-ESCO links only); --suites esco,onet = a subset.
python -m talent_angels.cli map "Software Developers" --depth 2 --breadth 4
python -m talent_angels.cli map --route "web developer" "software developer"

# Discovery map: a messy list of roles, tasks and skills in, one cited map out, no model call.
# Writes discovery.json, discovery.xlsx and discovery.html next to the file (or --out DIR).
ta-agent discover items.csv --depth 2 --breadth 4            # every taxonomy; --suites esco,onet
ta-agent discover items.csv --nodes discovery.json           # rerun from the recorded matches

# Learning order (policy learn-order-v1), no model call; JSON out, same bytes on every rerun.
ta-agent roadmap "data analyst" "data scientist"             # what to learn, in which order
ta-agent roadmap onet:occupation:15-2051.01 onet:occupation:15-2051.00 --suites onet
ta-agent successors "Python (computer programming)" --depth 2 --breadth 4   # what comes after
ta-agent predecessors "Python (computer programming)"                      # what comes before
```

`ta-agent discover` takes `.txt` (one item per line), `.csv`/`.xlsx` (column `item`, else
the first column; optional `kind` and `related_to`, the guesses, `;`-separated) or `.json`;
at most 100 items. Each item is matched only when a taxonomy has a clear label for it
(anything else is listed as unclear or not found, never guessed), mapped, and merged. The
report shows what links the items directly, the shared connectors, routes between the rest,
items that connect to nothing, clusters, and whether each of your guesses holds in the graph.
Same matches, same graph: byte-identical output. See
[`docs/decisions/0012-discovery-map.md`](./docs/decisions/0012-discovery-map.md).

`ta-agent roadmap FROM TO [--suites a,b] [--per-step N]` lists what the second occupation needs
that the first does not, in four steps (1 Foundations: knowledge; 2 Core; 3 Field; 4
Job-specific, from ESCO's reuse level; O\*NET skills are Core). The gap per taxonomy: ESCO the
target's essential skills minus the start's; JobTech its skills minus the start's; O\*NET skills
and knowledge with importance >= 3.0 whose level for the target is >= 0.5 above the start's (both
levels shown, plus both Job Zones); BLS the target's entry education, experience and training as
`credentials`. A stated ESCO essential-for link puts the needed skill first; inside a step the
largest level jump comes first, then importance, label and node ID. Every item carries its
`suite`, `cite`, `reasons` and `stated_prerequisite`: only `true` means a taxonomy states it as
a prerequisite, every other place comes from the policy. `ta-agent successors X [--suites]
[--depth 1..4] [--breadth 1..10] [--max-nodes N]` prints the tree of what comes after a skill
(ESCO: skills that need it, narrower and related later-level skills; SFIA: the next level), each
edge `kind: stated|policy`. Names resolve as in `map` (a clear match only, else `ambiguous` with
candidates; node IDs are always accepted); `ta-agent predecessors X` is the mirror (ESCO: the
skills it needs, broader and related earlier-level skills; SFIA: the previous level). A taxonomy with no order data says `no_order_data`.
The chat path card ("path from my job to my goal") adds a short "Learning order" section. It is
evidence, not a syllabus. See
[`docs/decisions/0013-learning-order-policy.md`](./docs/decisions/0013-learning-order-policy.md).

Expect JSON with `plan`, `answer`, `tools`, `tokens`, `cost_usd`.

| Question shape | What should happen |
| --- | --- |
| Where is *X* | Locate (`search_nodes`) |
| Essential skills of *X* | Locate then Connect (`get_neighbors`) |
| Ambiguous *developer* | Locate + clarification, no neighbors |
| Path / gap from A to B | Pathfind: the real skill gap, routes, and a full-retrain flag when the gap is too large |

Every capability (map, discover, roadmap, successors, predecessors, pathfind, tag) is reachable from the CLI,
the chat (`/map`, `/discover`, `/roadmap`, `/successors`, `/predecessors`, `/tag`), MCP and HTTP: see
[`docs/interfaces.md`](./docs/interfaces.md) for the matrix and example calls. The engine lists
what it can do (`GET /v1/capabilities`, MCP `capabilities`, `ta-agent capabilities`) and runs any
of it by name (`POST /v1/run`, MCP `run`, `ta-agent run`): that manifest is the one declaration.

Batch-tag a whole client document instead of chatting row by row: see [`docs/tagging.md`](./docs/tagging.md) (`ta-agent tag <project>`).

### HTTP / Swagger

```bash
uvicorn talent_angels.api.app:app --reload
```

Endpoints: `GET /v1/health` (per suite + LLM), `POST /v1/query`,
`POST /v1/sessions` → `session_id` (pass it in later queries for follow-ups
like "what skills does it need?"), `GET /v1/sessions/{id}/history`,
`DELETE /v1/sessions/{id}` (forget one conversation); the deterministic
capabilities `POST /v1/capabilities/{pathfind,map,discover,roadmap,successors,predecessors}`
(no model call; `curl` examples in [`docs/interfaces.md`](./docs/interfaces.md)), the engine front
door `GET /v1/capabilities` and `POST /v1/run`, and `POST /v1/jobs` (+ `GET /v1/jobs/{id}`,
`POST /v1/jobs/{id}/cancel`) for `tag`, the minutes-long batch (starting one needs
`TA_JOBS_ENABLED=1` on the server; the API has no auth). Set `TA_CORS_ORIGINS` for a browser
UI.

Open http://127.0.0.1:8000/docs and `POST /v1/query` with
`{"question": "What essential skills does a software developer need?"}`
or `{"question": "Software Engineer", "suite": "onet", "kind": "occupation"}`.

---

## 5. Tests (does not reload ESCO)

```bash
# Offline — no Neo4j, no API key
ruff check .
ruff format --check .
mypy src
pytest -q --ignore=tests/integration

# Live — uses whatever is already in Neo4j (full or fixture)
pytest -q tests/integration -rs
```

---

## Troubleshooting

| Symptom | Cause |
| --- | --- |
| Node count `61`, nurse `not_found` | Fixture graph. Load `--mode full` once. |
| Full graph disappeared after tests | Taxonomies `pytest tests/suites/esco` wiped it. Reload full; do not run those tests here. |
| `LLM_PROVIDER=none` / `tokens.calls: 0` | `.env` still has stub mode, or a shell export overrides the file. |
| `Provider List:` banner | LiteLLM ad, not a crash. |
| `ModuleNotFoundError: ta_taxonomies` | `pip install -e ../TA-taxonomies` from official `dev`. |
| `cannot import EscoSuite` | Taxonomies checkout is behind org `dev`. `git fetch origin && git switch dev && git pull`. |
| `fulltext_index_missing` / slow alias search | Graph predates indexed Locate. Run `apply_schema()` (no wipe) — see §2. |

---

## Layout

```
src/talent_angels/
├── assistant/    # LangGraph: intent → plan → tool loop → answer
├── skills/       # locate / connect / pathfind / evaluate (skeleton)
├── contracts/    # AgentResult
├── llm/          # LiteLLM + stub
├── runlog/       # JSONL + rate card
├── api/          # thin FastAPI
└── cli.py
```

---

## Contributing

See [`CONTRIBUTING.md`](./CONTRIBUTING.md). Branch, `git commit -s` (DCO),
open a PR, request a mentor review. Never commit `.env` or secrets.

## License

Apache-2.0 — see [`LICENSE`](./LICENSE).
