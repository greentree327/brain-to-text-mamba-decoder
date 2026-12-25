# Slide outline (draft, not yet approved)

A 20-minute talk in English. It answers two prompts: (1) one achievement, with the problem, method and impact; (2) one major technical challenge, with more weight on the problem-solving process than on the final solution.

The words are in `talk-script.md`. The numbers for each chart are in `chart-data.json`. Charts should be redrawn from those numbers.

| # | Time | Headline | On the slide |
|---|---|---|---|
| 1 | 0:30 | Decoding speech from the brain on a single GPU | Name, team of five, 7th of 463 teams |
| 2 | 0:45 | The goal: turn an attempt to speak into a sentence | Brain-signal heatmap → sentence |
| | | **Part 1: Achievement** | |
| 3 | 1:45 | Three constraints made this hard | Signal drifts over 45 sessions; no timing labels; one GPU against a 300 GB model |
| 4 | 0:30 | Our system has four stages | Pipeline diagram |
| 5 | 1:30 | Stage 1: brain signals become phonemes | "cat" → K, A, T; two-way Mamba; one input layer per recording day |
| 6 | 0:45 | Stage 2: a smaller language model that fits | 300 GB vs 19 GB bars |
| 7 | 1:15 | Stage 3: know when not to trust a language model | Gate scores with the cut-off; 36 of 40 caught, 1 false alarm |
| 8 | 1:30 | Stage 4: the majority is not always right | Votes for "vengeance", "immanence" and "advantage" |
| 9 | 1:45 | We placed 7th of 463, with a 2.99% word error rate | Public bars 4.45, 2.79, 1.85; private 2.99 shown separately; limits |
| | | **Part 2: Challenge** | |
| 10 | 1:30 | My two metrics disagreed | GRU validation loss and phoneme error over training, step 8,000 marked |
| 11 | 1:00 | The usual fixes did not beat the baseline | Baseline 8.98%; four fixes at 9.1%, 9.2%, 9.3% and 11.7% |
| 12 | 1:45 | So I asked where the model was memorising | Error by experiment: 10.3, 10.4, 9.7, 9.7, 9.6, 8.9 |
| 13 | 1:15 | The likely answer was the first layer | Before/after diagram: 7,168 → 768 inputs, 5.5M unprotected weights |
| 14 | 2:15 | Was the improvement real? | Dot plot of about 40 seeds, with the 0.6-point threshold |
| 15 | 0:45 | Averaging turned the noise into an advantage | Public score: single 2.8–3.0% → averaged 2.6% → combined 2.2% |
| 16 | 0:45 | Three lessons | Check the measurement; locate the problem first; know your noise |

Backup slides: B1 final ensemble and the GRU bug; B2 temporal consistency loss against seed noise; B3 other failed experiments.

## Still open

- Approval of this outline. No slides have been designed yet.
- Presenter name, and which parts of the work were theirs.
- File format, such as PowerPoint or Google Slides.
- Order of the "dropout only" and "first layer" experiments on slide 12. It was inferred from file dates.
- The memory figure differs by source: 14 GB in the README, 19 GB in the Medium article, 18 GB for the model file in the build log.
