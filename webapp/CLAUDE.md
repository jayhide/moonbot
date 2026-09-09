# Webapp — Model Dashboard

Visual dashboard for browsing trained model runs, their configurations, LoRA adapter details, and training metadata. Also supports comparing model inference outputs side-by-side on training samples.

## Data Privacy

This repo is public. Discord exports and everything derived from them (features,
labels, logs, model outputs) contain messages and identifiers belonging to other
people in the server. None of that may ever be committed or pushed. See the
"Data Privacy" section of the root `CLAUDE.md` for the full rules.

## Architecture

```
webapp/
├── api/
│   └── server.py              # FastAPI backend — /api/models, /api/samples, /api/compare
├── src/
│   ├── api/
│   │   └── client.ts          # fetch wrappers for /api/models and /api/samples
│   ├── components/
│   │   ├── ComparisonPage.tsx  # Inference comparison view: sample picker + results grid
│   │   ├── ConfigSection.tsx   # 15 model config fields + system prompt toggle
│   │   ├── InferencePanel.tsx  # Per-model inference result (loading/generating/done/error)
│   │   ├── LoraSection.tsx     # Adapter rank/alpha/dropout/targets
│   │   ├── ModelCard.tsx       # Summary card (loss, seq length, strategy)
│   │   ├── ModelDetail.tsx     # Expanded view: Config + LoRA + Training
│   │   ├── ModelList.tsx       # Sortable grid of ModelCards + "Compare Outputs" button
│   │   ├── SampleContext.tsx   # Renders conversation context + ground truth
│   │   ├── SamplePicker.tsx    # Fetches and displays random training samples
│   │   ├── StatusBadge.tsx     # Green "Complete" / yellow "Incomplete" pill
│   │   └── TrainingSection.tsx # Loss, samples, epochs, timestamps, data size
│   ├── hooks/
│   │   ├── useInference.ts    # SSE connection management for /api/compare
│   │   └── useModels.ts       # useState + useEffect data-fetching hook
│   ├── types/
│   │   ├── inference.ts       # TypeScript interfaces for samples, SSE events, results
│   │   └── models.ts          # TypeScript interfaces mirroring /api/models response
│   ├── index.css              # Single Tailwind v4 import
│   ├── App.tsx                # Root: header, page routing (list vs compare)
│   └── main.tsx               # React entry point
├── index.html
├── vite.config.ts             # React plugin + /api proxy to :8000
├── tsconfig.json              # References app + node configs
├── eslint.config.js           # Flat config with TS + React rules
└── package.json               # React 19, Vite 7, Tailwind 4
```

## Backend (`api/server.py`)

Three endpoints:

### `GET /api/models`
Returns a JSON array of model runs with config, LoRA, and training metadata. See `types/models.ts` for the response shape.

### `GET /api/samples?n=20`
Returns `n` randomly-selected training samples from `output/training_data.json`. Cached at module level after first load. Response is an array of `{id, channel_name, context, response, reply_context}`.

### `GET /api/compare?models=run-a,run-b&sample_id=abc123` (SSE)
Runs inference comparison. Streams Server-Sent Events as each model loads, generates, and unloads. Events: `status` (phase updates), `result` (model response), `error` (per-model failures), `done` (complete). An asyncio lock prevents concurrent inference (single GPU). Returns 409 if another job is running.

The compare endpoint imports `inference.py` lazily (heavy torch/transformers deps) and uses `run_in_executor` for blocking GPU operations.

CORS is configured for `http://localhost:5173` (Vite dev server).

## Frontend

### Page Routing

State-based routing in `App.tsx` — no React Router. Two views:
- `{kind: "list"}` — model list (default)
- `{kind: "compare", models: ModelRun[]}` — inference comparison

`ModelList` has a "Compare Outputs" button (visible when models are selected) that triggers the page switch. `ComparisonPage` has a "Back" button to return.

### Data Flow

```
App (useModels hook, page state)
 ├─ ModelList (sorting + selection, "Compare Outputs" button)
 │   └─ ModelCard → ModelDetail → ConfigSection, LoraSection, TrainingSection
 └─ ComparisonPage (useInference hook)
     ├─ SamplePicker (GET /api/samples → random sample list)
     ├─ SampleContext (renders selected sample's conversation)
     └─ InferencePanel[] (one per model, SSE results via useInference)
```

### Component Responsibilities

| Component | Role |
|-----------|------|
| `ModelList` | Sorts by name/date/loss, renders responsive grid, manages selection, "Compare Outputs" button |
| `ModelCard` | Shows summary stats (loss, seq length, strategy, reply mode), expands on click |
| `ConfigSection` | Displays all 15 ModelConfig fields; system prompt behind a show/hide toggle |
| `LoraSection` | Shows adapter config or "No adapter found" |
| `TrainingSection` | Shows loss, samples, epochs, hyperparams, timestamps, data size |
| `StatusBadge` | Colored pill: green for complete, yellow for incomplete |
| `ComparisonPage` | Layout for comparison: sample picker + context + inference panels |
| `SamplePicker` | Fetches random samples from `/api/samples`, displays as clickable cards, "Shuffle" button |
| `SampleContext` | Renders conversation context messages + ground truth response |
| `InferencePanel` | Per-model panel: shows loading/generating spinner, generated response, or error |

### Hooks

| Hook | Role |
|------|------|
| `useModels` | Fetches `/api/models` on mount, returns `{models, loading, error}` |
| `useInference` | Manages SSE connection to `/api/compare`. Returns `{results, errors, currentStatus, isRunning, error, run, cancel}` |

### Type System

- `types/models.ts` — `ModelConfig`, `LoraConfig`, `TrainingInfo`, `ModelRun` (mirrors `/api/models`)
- `types/inference.ts` — `Sample`, `ContextMessage`, `SampleResponse`, `InferenceStatus`, `InferenceResult`, `InferenceError` (mirrors `/api/samples` and SSE events)

## Styling Conventions

- **Dark theme only**: `bg-gray-900` root, `bg-gray-800/50` to `bg-gray-950` for cards
- **Tailwind utility classes only** — no component CSS files, no CSS modules
- **Responsive grid**: `md:grid-cols-2 xl:grid-cols-3`, max-width `7xl`
- **Accent colors**: Blue for selection/active states, green/yellow for status badges

## Running

```bash
# Terminal 1: FastAPI backend (from project root)
poetry run uvicorn webapp.api.server:app --reload --port 8000

# Terminal 2: Vite dev server
cd webapp && npm run dev
```

Open `http://localhost:5173`. The Vite proxy forwards `/api` requests to the FastAPI backend.

```bash
npm run build    # TypeScript check + production build → dist/
npm run lint     # ESLint on all TS/TSX files
```

## Key Conventions

- **Unidirectional data flow**: API → hook → components. No state management library.
- **Pipeline integration**: Backend imports `pipeline.model_config.load_config()` and `pipeline.sample.truncate_and_prepare()` — keeps the dashboard consistent with training/inference.
- **No duplication**: Types and config defaults come from one source. Don't redefine pipeline logic in the webapp.
- **Lazy inference imports**: `inference.py` (torch, transformers) is imported only when `/api/compare` is called, not at server startup.
