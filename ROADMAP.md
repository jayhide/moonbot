# Moonbot roadmap: weak points and improvements

Last updated: 2026-12-17

This repo is public. Keep this file to aggregate numbers and code references:
no message text, usernames, IDs or channel names.

**Current focus:** compare the prompted baseline (improvement 3) with the
fine-tuned models using `eval_style.py`, then decide between retrieval and
transcript training.

## Weak points

| # | Weak point | Evidence | Addressed by | Status |
|---|---|---|---|---|
| W1 | Most experiments can't be compared | 19 of 22 runs have no held-out eval history and predate prompt masking. Only ~2% of tokens are the reply (18 of 904). `bot_config.json` still points to one of these runs. | 1, 2 | Open |
| W2 | Eval scores are probably optimistic | The LLM and the reply gate both use random splits. In a simulated split, 88% of held-out replies also appeared in a training sample's context. | 1 | Open |
| W3 | Loss isn't the goal | It scores the exact words sent, not whether a reply sounds right. It ignores sampling settings, and burst runs aren't comparable with non-burst runs. | 1 | Open |
| W4 | Sampling probably flattens the voice | Temperature 0.7 and top-p 0.9 favour safe replies. Repetition penalty 1.1 also penalizes words in the prompt. | 2 | Partly confirmed 2026-12-17. The old settings shorten replies. Temperature 1.0 helps; removing the penalty restores length but adds periods. See the sampling results. |
| W5 | Data is old, and there is no memory | 72% of samples are from 2022-23. The model knows nothing outside its context window. | 4, fresh export | Open |
| W6 | The live bot scores the user's own messages | `on_message` in `bot/bot.py` skips only bots and invalid types, but the gate was trained on other people's messages. | Code fix | Open |
| W7 | Restarts wipe the bot's context | `bot/tracker.py` is in-memory, and `on_ready` doesn't load channel history. | Code fix | Open |
| W8 | Bursts are handled inconsistently | In 35% of samples the previous message is also the user's. The deployed model was trained without burst grouping. | 5 | Open |
| W9 | Inference added a second start token | `generate_response` tokenized an already-templated prompt, so every reply used a prompt format training never saw. | Code fix | Fixed 2026-12-17 |
| W10 | 10% of timestamps fail to parse | `datetime.fromisoformat` on Python 3.10 rejects fractions like `.61`. Burst grouping (120s) misses ~1,400 merges, and the staleness filter keeps messages it should drop. | Code fix, then retrain burst models | Open |

Notes:

- **W2:** this is serious for unmasked runs, which were trained to predict that
  context. It is milder for masked runs, where the reply is input only.
- **W2, gate:** one reply labels every message in the previous 10 minutes as
  positive, so near-identical rows land on both sides of the split. Treat its
  0.80 F1 as unproven.
- **Overfitting:** in `col-reply-anchored-max-fit`, eval loss rose from 2.70 to
  2.82 just after the first epoch.

## Improvements, in order

| # | Improvement | Why | Status |
|---|---|---|---|
| 1 | Build a real evaluation | Every later decision depends on it | Done: `eval_style.py`. Doesn't check whether replies make sense. |
| 2 | Cheap fixes: masked checkpoint, temperature ~1.0, min-p, no repetition penalty | No retraining needed | Tested 2026-12-17. Temperature 1.0 with the penalty kept is the best setting, confirmed on three seeds. Min-p does nothing measurable. Masking shows no gain. Start-token fix applied. |
| 3 | Baseline: stronger local model, prompted with examples, no fine-tuning | Shows what fine-tuning is buying | Not started |
| 4 | Retrieval over past messages | Facts, relationships and in-jokes | Not started |
| 5 | Train on whole transcripts, with loss on every one of the user's turns | Estimated 3x+ fewer tokens per epoch; learns bursts, and possibly when to stay silent | Not started |
| 6 | Newer 8-14B base model; compare instruct and base versions | Better comprehension, less "assistant" voice | Not started |
| 7 | Preference tuning on real replies or edited drafts | Targets the remaining giveaways; needs a trusted eval first | Not started |

Things to watch:

- **Retrieval (4):** only use messages everyone in the current channel can
  already see. In tests, exclude the real reply and anything after it. Include
  retrieved messages in some training samples.
- **Transcripts (5):** sample preparation, masking and the bot's prompt must
  change together. Keep the separate gate until this beats it on a time-based
  split.
- **Base model (6):** do this after 5, and check that 12-14B fits in 16GB.
- **Preference data (7):** the bot doesn't record approvals, edits or rejections
  yet. Adding that early lets the data build up.

## Evaluation plan

A human blind test isn't practical: the user remembers the conversations, and
friends don't have the time. Use classifiers instead.

| Check | Trained on | Good result |
|---|---|---|
| Real vs generated | Real and generated replies to the same conversations; retrained for each model | AUC near 0.5 |
| User vs friends | Real messages only; a fixed yardstick across models | Same spread of scores as real held-out replies, not the maximum |
| Fits the conversation | Real replies vs the user's replies from other conversations | Only usable if it can recognize real replies |

Rules:

- Test on conversations the generator never trained on. The February-March 2026
  exports have 466 usable samples, giving roughly +/-0.04 on AUC. A fresh export
  would tighten that.
- Keep whole conversations together when splitting.
- Treat real and generated text identically (whitespace, links, separators).
- Check known cases first: real vs real should score about 0.5, and an untuned
  base model should be easy to catch.
- Treat differences smaller than the real-vs-real range as noise.
- For finalists, the user picks between model A and model B with the real reply
  left out, about 30 pairs.

## Decision points

- **Baseline (3) beats fine-tuning:** focus on retrieval and prompting.
- **Sounds right but gets facts wrong:** prioritize 4.
- **Makes sense but doesn't sound right:** prioritize 5-7.

## Before the bot posts by itself

- Use a labelled bot account. Discord prohibits automating a normal user account.
- Friends should know about it, since it was trained on conversations with them
  and could repeat private things.

## Results log

466 held-out samples from February-March 2026. For both AUCs 0.5 is best, and for the
yardstick gap 0 is best. Each AUC is uncertain by about +/-0.04.

| Date | Model and settings | Pairs | Surface AUC | Text AUC | Yardstick gap | Biggest giveaways |
|---|---|---|---|---|---|---|
| 2026-12-17 | `reply-anchored-max-fit` (unmasked, in the bot), old sampling | 461 | 0.62 | 0.70 | 0.08 | Shorter replies |
| 2026-12-17 | `col-reply-anchored-max-fit` (masked), temperature 1.0, min-p 0.05, no penalty | 466 | 0.74 | 0.70 | 0.12 | Ends with a period, starts with a capital |
| 2026-12-17 | `col-reply-anchored-max-fit` (masked), old sampling | 466 | 0.70 | 0.73 | 0.12 | Shorter replies |
| 2026-12-17 | `col-burst120-nextsep` (masked), new sampling | 342 | 0.73 | 0.77 | 0.10 | Shorter replies; different test set, not comparable |
| 2026-12-17 | Untuned Mistral 7B (control) | 450 | 1.00 | 0.99 | 0.13 | Far longer replies |

Controls: the user's replies against each other score 0.50-0.51 (noise range about
0.42-0.59). The user against friends scores 0.67 surface, 0.70 text.

What this shows:

- Fine-tuning removes most of the gap from the untuned model, but replies are still about
  as easy to tell from the user's as a friend's messages are.
- The older unmasked model is at least as good as the masked one. Masking hasn't shown a
  benefit on this measure.
- With the old sampling settings, fine-tuned models write shorter replies than the user.

### Sampling settings, one change at a time (2026-12-17)

Old settings: temperature 0.7, top-p 0.9, no min-p, repetition penalty 1.1. One seed, so
AUC differences under about 0.05 may be luck. The user's real figures: 14.3 mean words,
20% of replies of 3 words or fewer, 3% repeated, 9% ending with a period.

| Model | Change | Surface AUC | Text AUC | Yardstick gap | Mean words | <=3 words | Repeated | Ends with period |
|---|---|---|---|---|---|---|---|---|
| Unmasked (in the bot) | None | 0.62 | 0.70 | 0.08 | 9.9 | 27% | 11% | 11% |
| Unmasked | Temperature 1.0 | 0.58 | 0.64 | 0.08 | 12.0 | 28% | 8% | 13% |
| Unmasked | Top-p 1.0, min-p 0.05 | 0.64 | 0.70 | 0.08 | 10.0 | 28% | 12% | 9% |
| Unmasked | Penalty off | 0.70 | 0.80 | 0.09 | 12.8 | 18% | 4% | 25% |
| Unmasked | All but the penalty | 0.61 | 0.67 | 0.05 | 11.7 | 24% | 8% | 14% |
| Unmasked | All | 0.65 | 0.73 | 0.11 | 14.1 | 21% | 6% | 22% |
| Masked | All but the penalty | 0.69 | 0.69 | 0.08 | 8.6 | 32% | 12% | 15% |
| Masked | All | 0.74 | 0.70 | 0.12 | 13.7 | 20% | 8% | 31% |

- **Temperature 1.0** is the only change that improves the detector scores. It adds about
  2 words and cuts repeats.
- **Removing the repetition penalty** restores the user's length and variety, but
  period endings rise from about 11% to 22-31%. The detectors catch that more easily than
  short replies. The penalty suppresses periods because they appear in the prompt.
- **Min-p and top-p** make no measurable difference.
- No setting tested gives both the right length and the right punctuation. Untested
  options: a penalty between 1.0 and 1.1, or one that ignores the prompt.
- The masked model stays behind the unmasked one at every setting.

### Seeds and middle penalties (2026-12-17)

Unmasked model. Three seeds each for the first two rows (range in brackets), one seed for
the others.

| Settings | Surface AUC | Text AUC | Mean words | Repeated | Ends with period |
|---|---|---|---|---|---|
| Old | 0.63 (0.62-0.65) | 0.70 (0.68-0.72) | 10.0 | 11% | 11% |
| Temperature 1.0, penalty 1.1 | 0.57 (0.57-0.58) | 0.63 (0.61-0.64) | 11.5 | 7% | 12% |
| Temperature 1.0, penalty 1.05 | 0.61 | 0.65 | 12.8 | 5% | 17% |
| Temperature 1.0, penalty 1.03 | 0.59 | 0.66 | 14.6 | 4% | 19% |

- The gain from temperature 1.0 holds on every seed: the two ranges don't overlap. Seeds
  move a score by about 0.02.
- A lower penalty trades length and variety for periods smoothly. No value gets both, and
  none beats penalty 1.1 on the detectors.
- Best setting so far: temperature 1.0, everything else unchanged. Applied to the bot's adapter config
  on 2026-12-17.
