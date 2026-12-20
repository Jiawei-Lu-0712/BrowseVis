# BrowseVis

**BrowseVis: Benchmarking Autonomous Visual Analytics Agents over the Open Web**

BrowseVis is a benchmark for open-web visual analytics. Given a natural-language analysis question (NLQ), an agent must complete three coupled tasks **without any URL, data source, or table schema provided**:

1. **Open-web retrieval** — Search for and locate relevant data series on authoritative pages;
2. **Structured extraction** — Organize fragmented web information into a wide table `data_table`, and record `source_urls`;
3. **Visualization generation** — Output executable Altair code `viz_code`.

The evaluation protocol uses revision-aware three-layer metrics that jointly measure data fidelity, chart structural correctness, and perceptual quality, aggregated into **BrowseVis-Score** (0–100).

---

## Publications

- **KDD 2027**: *BrowseVis: Benchmarking Autonomous Visual Analytics Agents over the Open Web*

---

## Dataset Overview

| Metric | Value |
|--------|-------|
| Benchmark entries (pre-anchoring) | 818 |
| Total tasks after NLQ augmentation | 1,636 |
| Authoritative data sources | 7 (Tier 1/2/3) |
| Analysis categories | 5 (trend / comparison / distribution / relationship / composition) |
| Chart types | 25 |
| Difficulty levels | Easy / Medium / Hard (based on retrieval, reasoning, and visualization axes) |
| Data splits | train 1,144 · val 254 · test 238 |

Each sample includes: `id`, `NLQ`, `gold_code`, agent-hidden `data_snapshot` (CSV), `source_pages`, and metadata such as difficulty, category, and chart type. At runtime, the agent **only sees** `id` and `NLQ`.

---

## Project Structure

```text
BrowseVis/
├── README.md
├── requirements.txt
│
├── BrowseVis-Bench/              # Released dataset
│   ├── train.json / val.json / test.json
│   └── snapshots/                # Construction-time CSV snapshots (eval reference, not exposed to agents)
│
├── baselines/                    # Official baseline implementations
│   ├── no_browse.py              # No browsing, single-turn LLM generation
│   ├── search_browse.py          # Search-augmented single-turn generation
│   ├── react_browse.py           # ReAct + Playwright tool chain
│   ├── oracle_data.py            # Oracle-Data upper bound (given gold table)
│   ├── prompt_builder.py         # Filter leakage fields, build agent prompts
│   ├── prompts/                  # Baseline prompt templates
│   └── tools/playwright_tools.py # ReAct browser / Python sandbox tools
│
├── eval/                         # Evaluation pipeline
│   ├── run_eval.py               # Batch scoring and report entry point
│   ├── score_execute.py          # Whether code executes and produces a chart
│   ├── score_datascore.py        # L1: revision-aware data fidelity
│   ├── score_vis_structure.py    # L2: Altair structure comparison
│   ├── score_vis_vlm.py          # L3: VLM perceptual quality
│   └── aggregate_score.py        # BrowseVis-Score weighted aggregation
│
├── config/
│   ├── eval.yaml                 # Eval paths, backbone, weights, concurrency
│   ├── llm_providers.yaml        # LLM API credentials (fill in yourself)
│   └── genai.yaml                # Gemini native client config
│
├── scripts/
│   ├── eval_llm_lib.py           # Agent output parsing, VLM calls
│   ├── gold_code_runner.py       # Gold code sandbox execution
│   ├── llm/                      # LLM provider
│   ├── nlq_gen/                  # NLQ synthesis (dataset construction)
│   ├── nlq_variant/              # NLQ colloquial variant augmentation
│   └── code_gen/                 # Gold code generation (dataset construction)
│
└── data/
    ├── registry.yaml             # Data source registry
    └── slots_pool.json           # Slot pool
```

**Runtime output directories** (defaults; configurable in `config/eval.yaml`):

| Directory | Contents |
|-----------|----------|
| `runs/` | Baseline output `artifact.json` files |
| `scores/` | Per-item `score.json` and aggregates |
| `logs/eval_llm/` | LLM / VLM call logs |

---

## Environment Setup

**Requirements:** Python 3.11+ (developed on 3.13). Run the following from the project root:

```bash
pip install -r requirements.txt
playwright install chromium
```

**API credentials:** Edit `config/llm_providers.yaml` and `config/genai.yaml`, and fill in each provider's `base_url` and `api_key` (or point `api_key_env` to an environment variable). Default evaluation backbones are listed in `config/eval.yaml`:

- `gemini-3.5-flash`
- `gpt-5.4`

---

## Running Commands

All commands below are run from the **BrowseVis project root**.

### 1. Run Baselines

**Batch run on the test set:**

```bash
python scripts/run_baselines.py full-batch \
  --runs-dir runs/full \
  --logs-dir logs/eval_llm
```

Baseline descriptions:

| Name | Description |
|------|-------------|
| `no_browse` | NLQ only; single-turn generation of table + Altair code |
| `search_browse` | Enable provider-native search tools, then generate |
| `oracle` | Give the model the released gold table and generate visualization code |
| `react_browse` | ReAct loop: search, open pages, extract tables, Python sandbox; up to 10 turns |


Output artifact path: `runs/<baseline>/<model>/<item_id>/artifact.json`. Core fields:

```json
{
  "viz_code": "...",
  "data_table": [{ "...": "..." }],
  "extraction_log": { "source_urls": ["https://..."] }
}
```

### 2. Batch Evaluation

Score artifacts under `runs/`:

```bash
python eval/run_eval.py batch \
  --runs-dir runs/formal \
  --scores-dir scores/formal \
  --subset BrowseVis-Bench/test.json
```

> **Automatic snapshot re-fetch:** Before scoring, the evaluation script automatically refreshes reference snapshots under `BrowseVis-Bench/snapshots/` from their live `source_pages` so that agents retrieving up-to-date web values are not unfairly penalized against stale snapshots. If any endpoint fails and prevents a snapshot from updating, scoring stops immediately and writes all failed endpoints to `logs/refetch_failures.log`. Please manually update the affected snapshots according to the log, then re-run evaluation while skipping re-fetch:

```bash
python eval/run_eval.py batch \
  --runs-dir runs/formal \
  --scores-dir scores/formal \
  --subset BrowseVis-Bench/test.json \
  --skip-refetch
```

### 3. Generate Evaluation Report

```bash
python eval/run_eval.py full-report \
  --scores-dir scores/full
```

Reports are written by default to `statistic/YYYY-MM-DD-eval-full-report.md`.

---

## Evaluation Metrics

| Layer | Name | Weight | Meaning |
|-------|------|--------|---------|
| L1 | DataScore | 35% | Column coverage, entity matching, numeric precision, source evidence (revision-aware) |
| L2 | VisStructureScore | 25% | Altair spec structure comparison (type, mapping, encoding, interaction, etc.) |
| L3 | VisVLMScore | 40% | VLM comparison of rendered chart perceptual quality |
| — | **BrowseVis-Score** | — | Weighted total of L1–L3|

---

## Custom Agent Integration

If you use a custom agent, save each test sample's output as an `artifact.json` in the same format as the baselines, with directory structure:

```text
runs/<your_method>/<model>/<item_id>/artifact.json
```

Then call `eval/run_eval.py batch` to reuse the full evaluation protocol. Prompts automatically filter leakage fields such as `gold_code`, `data_snapshot`, and `source_pages` (see `baselines/prompt_builder.py`).

---

## Dataset Construction

The repository also includes the source-first construction scripts from the paper. A typical pipeline is:

```text
data/registry.yaml → data/slots_pool.json → nlq_gen → web anchoring → code_gen → QC → BrowseVis-Bench/
```

Related entry points: `scripts/nlq_gen/batch_llm1.py`, `scripts/code_gen/batch_llm2.py`, `scripts/nlq_variant/augment_nlq.py`.

---

## Citation

The formal citation will be added once the paper is officially published in the KDD 2027 proceedings.

---