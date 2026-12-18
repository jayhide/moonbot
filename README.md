# Moonbot

Fine-tunes a small LLM to write like me, using my own Discord messages as training
data, and gives me a dashboard to compare model runs side by side.

## Results so far

A classifier tries to tell each model's replies from the ones I really sent. An AUC of 0.5
means it can't; 1.0 means it always can. On 466 held-out replies, with the current base
model (Mistral 7B):

| Model | Surface AUC | Text AUC |
|---|---|---|
| Untuned base model | 1.00 | 0.99 |
| Best fine-tuned model (three-seed mean) | 0.57 | 0.63 |
| My replies against each other | 0.50-0.51 | 0.50-0.51 |
| My replies against my friends' messages | 0.67 | 0.70 |

Fine-tuning removes most of the gap from the untuned model. The best model scores closer to
me than a friend's messages do, but is still detectable. `ROADMAP.md` has the full results
and the planned improvements.

## How it works

1. `extract_training_data.py` turns Discord JSON exports into (context, reply) samples.
2. `convert_to_training_format.py` renders them with a config preset from `configs/`.
3. `train.py` / `train_queue.py` run QLoRA fine-tunes on a single 16 GB GPU.
4. `preview_discord.py` and the dashboard in `webapp/` compare what each run would
   have said at real conversation points.
5. `eval_style.py` measures how closely each run's replies match my real ones.

The formatting and context logic in `pipeline/` is shared between training and
inference so the two never drift. The config preset is the single source of truth for a
run: prompt, context, sequence length and sampling settings all come from it.

## Evaluating style

Training loss says how well a model predicts the exact words I sent, not whether a reply
sounds like me. `eval_style.py` uses classifiers instead: if a classifier can't tell the
model's replies from my real ones, the model has the style right.

- A **detector** is trained on real and generated replies to the same held-out
  conversations. The surface version sees counts such as length, capitals and punctuation;
  the text version sees characters and words.
- A **yardstick** is trained once on my messages against my friends', and checks that
  generated replies score like real ones.

Neither checks whether a reply makes sense in its conversation.
[docs/style-eval.md](docs/style-eval.md) covers the options, the output tables and how the
scores are kept fair.

## Privacy

The training data includes other people's messages. Exports, extracted samples, logs,
generated replies and model weights are gitignored and never leave this machine; the eval
prints aggregate numbers only. See the Data Privacy section of `CLAUDE.md` for the full
rules.

## Running locally

Needs an NVIDIA GPU with 16 GB of VRAM, [Poetry](https://python-poetry.org/) and Node.

1. Copy `.env.example` to `.env` and fill it in.
2. Put Discord JSON exports in `exports/`.
3. For the style eval, put exports the model must never train on in
   `exports/unseen_exports/`.

```bash
poetry install
poetry run python3 extract_training_data.py
poetry run python3 convert_to_training_format.py configs/reply_anchored_max_fit.json
poetry run python3 train.py
poetry run python3 eval_style.py generate output/model/adapter --label my-run
poetry run python3 eval_style.py score

# Dashboard (two terminals)
poetry run uvicorn webapp.api.server:app --reload --port 8000
cd webapp && npm install && npm run dev
```
