# Evaluating style

Training loss says how well a model predicts the exact words I sent. It doesn't say
whether a reply sounds like me, it ignores sampling settings, and it can't compare models
trained on different sample formats. A blind test by people isn't practical either: I
remember the conversations, and my friends don't have the time.

`eval_style.py` uses classifiers instead. If a classifier can't tell the model's replies
from my real ones, the model has the style right.

## What it measures

The model writes one reply for each held-out conversation, so every generated reply is
paired with the reply I really sent. Two kinds of classifier then score the pairs.

| Classifier | Trained on | What it answers | Good result |
|---|---|---|---|
| Detector | Real and generated replies to the same conversations. Retrained for each model. | Can the model's replies be told apart from real ones? | AUC near 0.5 |
| Yardstick | Real messages only: me against my friends. Trained once and reused for every model. | Do the model's replies look like me as often, and as strongly, as real replies do? | Gap near 0 |

The detector comes in two versions, which see different things:

- **Surface** sees 17 counts: length, lines, capitals, punctuation, emoji, mentions and
  stretched letters ("sooo"). It catches habits such as replies that are too short or that
  end with a period.
- **Text** sees character sequences (1-4 characters) and words and word pairs. It also
  catches vocabulary, spelling and phrasing.

All of them are logistic regressions, so scoring needs no GPU.

The yardstick exists because the detector is retrained for every model, so its scores aren't
on a fixed scale. The yardstick is the same for every model. Its gap is the largest
difference between the score distributions of real and generated replies (the
Kolmogorov-Smirnov statistic). The aim is the same spread of scores as real replies, not the
highest score: a model that sounds more like me than I do is also wrong.

Neither classifier checks whether a reply makes sense in its conversation.

## Running it

Held-out conversations are read from `exports/unseen_exports/`. They must be exports the
model never trained on; `score` stops if any message there is also in the training exports.

```bash
# Write one reply per held-out conversation (GPU, about 2 seconds each)
poetry run python3 eval_style.py generate output/<run>/model/adapter --label <name>

# Score every file in output/style_eval/ (CPU)
poetry run python3 eval_style.py score
```

Options for `generate`:

| Option | Use |
|---|---|
| `--temperature`, `--top-p`, `--min-p`, `--repetition-penalty` | Override the sampling settings in the model's config, to compare settings without retraining |
| `--seed` | Repeat a run to check that a difference isn't luck |
| `--no-adapter` | Score the untuned base model, as a control that should be easy to catch |
| `--limit N` | Use only the first N held-out samples |
| `--overwrite` | Replace an existing file with the same label |

An interrupted `generate` continues where it stopped when rerun with the same settings.

## Reading the output

`score` prints four tables and saves the numbers to `output/style_eval/results.json`.

**Controls** are cases with a known answer. Check them before reading anything else.

| Control | Expected |
|---|---|
| My replies against each other, with random labels | AUC about 0.5. `score` warns if the average is off by more than 0.03. |
| My replies against my friends' messages | AUC above 0.5 |
| The yardstick on held-out messages | AUC well above 0.5 |

The first control is repeated 40 times, and the range of its results is the noise level. A
difference between two models that is smaller than this range means little.

**Models** lists each generated file with both detector AUCs, the yardstick gap and the
yardstick's median score for real and generated replies. Each AUC has a 95% interval in
brackets.

**Habits** shows plain averages next to my real figures: reply length, share of
replies of three words or fewer, repeated replies, replies ending with a period and replies
starting with a capital. Read it alongside the AUCs. Two models can score the same while
failing in opposite ways, such as one writing replies that are too short and another adding
periods.

**Biggest giveaways** names the five surface counts that differ most between real and
generated replies for each model.

## How the scores are kept fair

- **Whole conversations stay together.** A silence of more than an hour in a channel starts a
  new conversation. Cross-validation keeps each conversation in one fold, and the intervals
  resample whole conversations, because messages in the same conversation aren't independent.
- **Real and generated text are treated identically.** Real replies with links were filtered
  out of the data, so a pair is dropped if the model wrote a link. Whitespace and burst
  separators are normalized on both sides.
- **The yardstick sees single messages.** Burst replies are split before scoring, since it
  was trained on single messages.
- **Models need the same test set to be compared.** Burst-grouped models are scored on
  grouped replies, a different test set, so their scores aren't comparable with the others.
- **Files with fewer than 20 conversations are skipped.**

Seeds move an AUC by about 0.02, so confirm a close result on several seeds.

## Privacy of the eval files

Generated files hold real and generated messages and stay in `output/`, which is
gitignored. `score` prints and saves aggregate numbers only, never message text, so its
tables are safe to copy into `ROADMAP.md`.

## Results

The headline numbers are in the [README](../README.md#results-so-far). The full results,
including the sampling-settings experiments, are in [ROADMAP.md](../ROADMAP.md).
