# Political Parallax: Word Embeddings Quantify 150 years of Political Stereotypes 

How the company of six political labels (the words that sit near them in word-vector space) and their
tone (whether they sit nearer pleasant or unpleasant words) changed in printed English from the 1850s to
the 1990s. The group labels are communist, capitalist, socialist, fascist, democrat and republican. The
measurements use the HistWords word vectors (Hamilton, Leskovec and Jurafsky 2016) of two corpora:
ENGALL (Google Books, all English) and COHA (the Corpus of Historical American English).

The analysis is one script, `political_parallax.py`. The notebook `political_parallax.ipynb` holds the
same code split into cells and gives the same numbers. Both read the raw HistWords archives and the
Warriner et al. (2013) pleasantness ratings directly, with no preprocessing step. Every setting is a
constant at the top of the code.

## Setup

```
python -m venv .venv
.venv\Scripts\activate          # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

It needs Python 3.10 or later, plus numpy, pandas and matplotlib (versions in `requirements.txt`). The
script does not need scipy or Jupyter.

## Data

The code reads a `data/` folder next to itself. That folder is not in git (see `.gitignore`), because it
holds several gigabytes of third-party data. To set up a fresh clone, put the files here:

```
data/
  raw/
    eng-all/
      freqs.pkl
      sgns/1850-w.npy, 1850-vocab.pkl, ..., 1990-w.npy, 1990-vocab.pkl
    coha-word/
      freqs.pkl
      sgns/1850-w.npy, 1850-vocab.pkl, ..., 1990-w.npy, 1990-vocab.pkl
  external/
    warriner.csv
```

- **`raw/`** holds the unzipped HistWords archives for ENGALL (`eng-all`) and COHA (`coha-word`), from
  https://nlp.stanford.edu/projects/histwords/. Use the archives that include `freqs.pkl`: the frequency
  gate below needs it. Only `freqs.pkl` and the `sgns/` files for 1850–1990 are read, about 6 GB in all.
  The rest of each archive (`counts/`, `pos/`, `svd/`, other decades and so on) may stay, but it is not
  used.
- **`external/warriner.csv`** holds the ratings of Warriner, Kuperman and Brysbaert (2013), published
  with their paper (https://doi.org/10.3758/s13428-012-0314-x). Only the columns `Word` and
  `V.Mean.Sum` (mean pleasantness, or valence, on a 1–9 scale) are read.

The code checks that every file it needs is present before it starts, and lists any that are missing.

## Run

```
python political_parallax.py
```
or if you want to use notebooks with cells
```
python political_parallax.ipynb
```

- `--data DIR` reads the data from somewhere other than `./data`.
- `--out DIR` writes the outputs somewhere other than `./output`.

A full run takes about 2–3 minutes on a laptop. It prints its key numbers and also writes them to
`output/summary.txt`. Every random draw has its own fixed seed, so a rerun gives the same numbers.

You can also run it as a notebook. `political_parallax.ipynb` has one heading cell and one run cell per
part. Graphs show inline as well as being saved.

- It needs Jupyter (`pip install notebook`) or the VS Code Jupyter extension.
- Open it from this folder, so that `data/` and `output/` resolve.
- Run the cells top to bottom.
- To read or write elsewhere, change `DATA` and `OUT_DIR` in its setup cell.

## What it does

| Part | Output folder | What it measures |
|---|---|---|
| 1 | `1_replication` | WEAT 1 (flowers/insects against pleasant/unpleasant) and Garg et al.'s gender relative norm distance (RND), as a check against published answers |
| 2 | `2_occupations` | RND of Garg et al.'s occupations (the 66 of 76 usable in every decade) between every pair of groups, how each occupation leans in each era, label variants, and a COHA side check |
| 3 | `3_weat` | WEAT with pleasant and unpleasant words for every pair of groups, label variants, which results hold up, and a COHA side check |
| 4 | `4_axis_size` | SemAxis tone on pleasant–unpleasant axes of 25 to about 4,000 rated words a pole, a leakage audit, and agreement with WEAT |
| 5 | `5_drift` | Rated words whose implied pleasantness drifted since the 1850s, the filtered word pools, axis quality, and how much the filter moves group tones |
| 6 | `6_pairwise_tone` | tone(a) − tone(b) for every pair on the 1,500-word filtered axis, unfiltered, label variants, and how sensitive results are to the cutoff |
| 7 | `7_collections` | ENGALL against COHA, first on a shared word pool and then on poles balanced the same way in each corpus |

Conventions:

- In a pair "a vs b", a value above 0 favours a.
- A word or group with no usable vector becomes a missing row, never a zero.
- The groups fall into two sides. One is capitalist, communist and fascist, the side found to keep less
  pleasant company; the other is socialist, democrat and republican. Each pair is either *across the
  sides* or *within a side*, and "the split" in the summary counts the across-side results that favour
  socialist, democrat or republican.
- Nothing is corrected for multiple testing, because all of this is exploratory.

### How it is built

- **One gate.** A word gets a vector only if it is in the vocabulary, its vector is non-zero, and its
  recorded frequency for that decade is at or above the floor (2.69e-8 for ENGALL, 3.83e-6 for COHA).
  Everything goes through `Slice.vec`.
- **Group vectors.** A group's vector is the unit-length mean of its usable labels. For example,
  capitalist uses capitalist, capitalists and capitalism. Fascist has no vector before the 1920s.
- **Label variants.** Each result is rerun with one label per group, with each label of a three-label
  group left out in turn, and with communist extended by marxist and bolshevik. A variant "reproduces"
  the original when Spearman ρ ≥ 0.70 over at least 5 decades.
- **Measures.**
  - WEAT: 10,000 permutations, plus a bootstrap interval for d.
  - RND: bootstrap over occupations.
  - SemAxis: 1,000 bootstrap draws of the axis words, with a normal-approximation interval.
  - Implied pleasantness: the mean rating of a word's 20 nearest rated neighbours. The drift filter
    drops a word whose implied pleasantness in any decade is more than 1.0 point from its 1990s value.
- **Seeds.** Each random draw is seeded from one fixed seed plus a key naming its cell (measure, pair,
  decade, variant and so on). A rerun gives identical numbers, and no cell's draws depend on what ran
  before it.

## Checking a run

A complete run on the data above prints these numbers, among others:

- WEAT 1: d = 1.08 on ENGALL in the 1990s (published on GloVe: d = 1.50).
- Gender RND: +4.28 in the 1910s, falling to +2.37 in the 1990s.
- Label variants that reproduce the original series: RND 78 of 80, WEAT 65 of 80, and pairwise tone
  73 of 80 unfiltered and 67 of 80 filtered.
- Drift filter: ENGALL keeps 6,940 of 8,035 rated words and COHA keeps 2,555 of 3,393.
- Balanced poles: 833 words a pole for ENGALL and 389 for COHA.

## Outputs

A run creates `output/`, which is not in git. `output/summary.txt` holds everything the script printed.
Each part's folder holds the following:

- `1_replication`: gender_rnd
- `2_occupations`:
  - rnd_all_pairs, rnd_headline, rnd_heatmap
  - occupation_lean
  - rnd_label_variants, rnd_label_agreement
  - rnd_coha
- `3_weat`:
  - weat_all_pairs, weat_headline, weat_heatmap
  - weat_strong_pairs: every pair with p < 0.05 in at least half its tested decades, over time
  - weat_label_variants, weat_label_agreement, weat_original_results_held
  - weat_coha
- `4_axis_size`:
  - axis_words
  - tone_by_axis_size, what_a_bigger_axis_buys
  - agreement_with_weat
- `5_drift`:
  - valence_drift, drift
  - check_words
  - axis_quality
  - tone_filtered_vs_unfiltered
- `6_pairwise_tone`:
  - tone_difference_all_pairs, tone_difference_all_pairs_unfiltered
  - tone_difference_headline, tone_difference_heatmap
  - label_variants, label_agreement, clear_results_held
  - cutoff_sensitivity
- `7_collections`:
  - axis_balance, axis_balance_by_decade, axis_balance_summary
  - tone_difference_headline_shared_pool, tone_difference_all_pairs_balanced
  - coha_side_check
  - coha_side_check_strong_pairs: part 3's strong WEAT pairs, both corpora on their balanced axes

Most items come as both a `.csv` and a `.png`.

## References for code-side of the project

- An, J., Kwak, H. and Ahn, Y.-Y. (2018). SemAxis: a lightweight framework to characterize
  domain-specific word semantics beyond sentiment. *Proceedings of ACL 2018*.
- Caliskan, A., Bryson, J. J. and Narayanan, A. (2017). Semantics derived automatically from language
  corpora contain human-like biases. *Science* 356(6334).
- Garg, N., Schiebinger, L., Jurafsky, D. and Zou, J. (2018). Word embeddings quantify 100 years of
  gender and ethnic stereotypes. *PNAS* 115(16).
- Greenwald, A. G., McGhee, D. E. and Schwartz, J. L. K. (1998). Measuring individual differences in
  implicit cognition: the implicit association test. *Journal of Personality and Social Psychology*
  74(6).
- Hamilton, W. L., Leskovec, J. and Jurafsky, D. (2016). Diachronic word embeddings reveal statistical
  laws of semantic change. *Proceedings of ACL 2016*. Data: https://nlp.stanford.edu/projects/histwords/
- Warriner, A. B., Kuperman, V. and Brysbaert, M. (2013). Norms of valence, arousal, and dominance for
  13,915 English lemmas. *Behavior Research Methods* 45(4). https://doi.org/10.3758/s13428-012-0314-x
