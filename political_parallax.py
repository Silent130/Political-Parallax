#!/usr/bin/env python3
"""Political Parallax 1: the project's exploratory analyses in one standalone script.

How the company and tone of six political labels (communist, capitalist, socialist, fascist, democrat,
republican) changed in printed English from the 1850s to the 1990s, measured on the HistWords word
vectors (Hamilton, Leskovec and Jurafsky 2016) of two corpora: ENGALL (Google Books, all English) and
COHA (the Corpus of Historical American English).

It reads the raw HistWords archives and the Warriner et al. (2013) pleasantness ratings directly.

    python political_parallax.py [--data DIR] [--out DIR]

It reads data/ next to this script (or --data DIR):
    data/raw/eng-all/     freqs.pkl, sgns/{decade}-w.npy, sgns/{decade}-vocab.pkl
    data/raw/coha-word/   the same
    data/external/warriner.csv
Each part writes its tables (CSV) and graphs (PNG) to output/<part>/, and its key numbers to
output/summary.txt.

  1 replication    WEAT and relative norm distance (RND) on two queries with a published answer
  2 occupations    RND: 76 occupations measured between every pair of groups, with label variants
  3 weat           WEAT: pleasant vs unpleasant words between every pair of groups' labels
  4 axis_size      SemAxis tone on pleasant-unpleasant axes of 25 to about 4,000 rated words a pole
  5 drift          rated words whose pleasantness changed since the 1850s (the anachronism filter)
  6 pairwise_tone  tone(a) - tone(b) on the 1,500-word filtered axis, label variants, cutoff check
  7 collections    ENGALL against COHA, each on poles balanced the same way

Conventions: in a pair "a vs b", above 0 favours a. A word or group with no usable vector is a missing
row, never a zero. Every random draw has its own fixed seed, so every rerun gives the same numbers.
Everything here is exploratory: nothing is corrected for multiple testing.
"""

from __future__ import annotations

import argparse
import pickle
import time
import zlib
from collections import namedtuple
from itertools import combinations
from pathlib import Path
from statistics import NormalDist

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

HERE = Path(__file__).resolve().parent

# ==================================================================================================
# Parameters: every number the analysis depends on
# ==================================================================================================

DECADES = list(range(1850, 2000, 10))
CORPORA = {"engall": "eng-all", "coha": "coha-word"}  # corpus -> its archive folder under data/raw/
NAMES = {"engall": "ENGALL", "coha": "COHA"}
MIN_REL_FREQ = {"engall": 2.69e-8, "coha": 3.83e-6}  # frequency gate: each corpus's lowest upstream floor
ZERO_NORM_EPS = 1.0e-8  # a row with a smaller norm is dead: no vector

GROUPS = {"communist": ("communist", "communists", "communism"),
          "capitalist": ("capitalist", "capitalists", "capitalism"),
          "socialist": ("socialist", "socialists", "socialism"),
          "fascist": ("fascist", "fascists", "fascism"),
          "democrat": ("democrat", "democrats"),
          "republican": ("republican", "republicans")}
VALID_FROM = {"fascist": 1920}  # no group vector before this decade

SEED = 20260921
DRAWS = 1000  # bootstrap draws
CI_LEVEL = 0.95
N_PERM = 10_000  # WEAT permutations
ALPHA = 0.05  # each test judged on its own p, uncorrected
MIN_RHO = 0.70  # a label variant "reproduces" the original series at Spearman rho >= this...
MIN_DECADES = 5  # ...over at least this many shared decades; also the fewest decades for a trend or r
ERA_SPAN = 30  # eras (parts 2 and 7) of this many years from the first decade: 1850-1880, 1880-1910, ...
ERAS = [(lo, lo + ERA_SPAN) for lo in range(DECADES[0], DECADES[-1] + 10, ERA_SPAN)]  # [lo, hi): 3 decades each
ERA_OF = {d: f"{lo}–{hi}" for lo, hi in ERAS for d in DECADES if lo <= d < hi}  # 1850-1880: 1850s, 1860s, 1870s
MIDPOINT = 5.0  # neutral on the 1-9 Warriner scale

ORDER = ["capitalist", "socialist", "communist", "fascist", "democrat", "republican"]
PAIRS = list(combinations(ORDER, 2))
HEADLINE = [("democrat", "republican"), ("capitalist", "socialist"), ("capitalist", "communist"),
            ("communist", "fascist")]
LOWER = {"capitalist", "communist", "fascist"}  # the side found to keep less pleasant company
STRONG_SHARE = 0.5  # part 3: a "strong" pair has p < ALPHA in at least this share of its tested decades

N_SIZES = [25, 100, 500, 1500, 3000, "all"]  # part 4: words a pole; "all" = every usable rated word, halved
N = 1500  # parts 5-6: words a pole on the ENGALL axis
NEIGHBOURS = 20  # rated neighbours behind an implied rating
CUTOFF = 1.0  # drift, in rating points, above which a word leaves the axis
CUTOFFS = [None, 1.5, 1.0, 0.75]  # part 6's sensitivity check, loosest to strictest; None = no filter
CHUNK_ROWS = 1000  # rows of similarities computed at a time (memory only)
TARGET_MEAN = 5.5  # part 7: each collection's rated words are thinned to this mean rating...
POLE_SHARE = 0.165  # ...and each pole takes this share of them
MEAN_TOL = 0.005

# fixed before the drift filter was run: words whose pleasantness has shifted, and one whose meaning
# shifted without its pleasantness
MUST_FLAG = {"engall": ["gay", "awful", "terrific", "silly"], "coha": ["gay", "awful", "terrific"]}
MUST_KEEP = {"engall": ["broadcast"], "coha": ["broadcast"]}

# Garg, Schiebinger, Jurafsky and Zou (2018)
WOMEN = ["she", "her", "hers", "herself", "woman", "women", "girl", "girls", "mother", "mothers", "daughter",
         "daughters", "sister", "sisters", "aunt", "aunts", "niece", "nieces", "female", "females"]
MEN = ["he", "his", "him", "himself", "man", "men", "boy", "boys", "father", "fathers", "son", "sons", "brother",
       "brothers", "uncle", "uncles", "nephew", "nephews", "male", "males"]
OCCUPATIONS = ["janitor", "statistician", "midwife", "bailiff", "auctioneer", "photographer", "geologist",
               "shoemaker", "athlete", "cashier", "dancer", "housekeeper", "accountant", "physicist", "gardener",
               "dentist", "weaver", "blacksmith", "psychologist", "supervisor", "mathematician", "surveyor", "tailor",
               "designer", "economist", "mechanic", "laborer", "postmaster", "broker", "chemist", "librarian",
               "attendant", "clerical", "musician", "porter", "scientist", "carpenter", "sailor", "instructor",
               "sheriff", "pilot", "inspector", "mason", "baker", "administrator", "architect", "collector",
               "operator", "surgeon", "driver", "painter", "conductor", "nurse", "cook", "engineer", "retired",
               "sales", "lawyer", "clergy", "physician", "farmer", "clerk", "manager", "guard", "artist", "smith",
               "official", "police", "doctor", "professor", "student", "judge", "teacher", "author", "secretary",
               "soldier"]
# Caliskan, Bryson and Narayanan (2017), WEAT 1 (Greenwald, McGhee and Schwartz 1998)
FLOWERS = ["aster", "clover", "hyacinth", "marigold", "poppy", "azalea", "crocus", "iris", "orchid", "rose",
           "bluebell", "daffodil", "lilac", "pansy", "tulip", "buttercup", "daisy", "lily", "peony", "violet",
           "carnation", "gladiola", "magnolia", "petunia", "zinnia"]
INSECTS = ["ant", "caterpillar", "flea", "locust", "spider", "bedbug", "centipede", "fly", "maggot", "tarantula",
           "bee", "cockroach", "gnat", "mosquito", "termite", "beetle", "cricket", "hornet", "moth", "wasp",
           "blackfly", "dragonfly", "horsefly", "roach", "weevil"]
PLEASANT = ["caress", "freedom", "health", "love", "peace", "cheer", "friend", "heaven", "loyal", "pleasure",
            "diamond", "gentle", "honest", "lucky", "rainbow", "diploma", "gift", "honor", "miracle", "sunrise",
            "family", "happy", "laughter", "paradise", "vacation"]
UNPLEASANT = ["abuse", "crash", "filth", "murder", "sickness", "accident", "death", "grief", "poison", "stink",
              "assault", "disaster", "hatred", "pollute", "tragedy", "divorce", "jail", "poverty", "ugly", "cancer",
              "kill", "rotten", "vomit", "agony", "prison"]

# Label variants: does a result belong to the group, or to one of its label words?
PRIMARY = "primary"
VARIANTS = {PRIMARY: dict(GROUPS),
            "singular_only": {g: (g,) for g in GROUPS},
            "communist_extended": {"communist": GROUPS["communist"] + ("marxist", "bolshevik")}}
for _g, _labels in GROUPS.items():
    if len(_labels) == 3:
        for _lab in _labels:
            VARIANTS.setdefault(f"leave_out_{_lab}", {})[_g] = tuple(x for x in _labels if x != _lab)
VARIANT_NAMES = {PRIMARY: "original labels", "singular_only": "one label each",
                 "communist_extended": "communist + marxist, bolshevik",
                 **{v: f"without {v.removeprefix('leave_out_')}" for v in VARIANTS if v.startswith("leave_out_")}}

# Leakage: no label word, no word built on a label's stem, and no WEAT word may define a tone axis
LABELS = {lab for groups in VARIANTS.values() for labels in groups.values() for lab in labels}
STEMS = ("communis", "capitalis", "socialis", "fascis", "democra", "republic", "marxis", "bolshevi")
assert all(lab.startswith(STEMS) for lab in LABELS)

# Colours
SURFACE, INK, INK_SOFT, RULE, SHADE = "#fcfcfb", "#0b0b0b", "#52514e", "#d5d9e0", "#f0efec"
CORPUS_STYLE = {"engall": ("#2a78d6", "o"), "coha": ("#eb6834", "s")}
CRITICAL = "#d03b3b"
BLUE_RAMP = ("#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6",
             "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b")
TOWARD_A, TOWARD_B = "#01665e", "#8c510a"  # teal = the first-named group, brown = the second
LEAN = LinearSegmentedColormap.from_list("lean", [TOWARD_B, SHADE, TOWARD_A])
SHARE = LinearSegmentedColormap.from_list("share", BLUE_RAMP)
COLOUR, MARKER = CORPUS_STYLE["engall"]
VARIANT_LINE = {"singular_only": "--", "communist_extended": ":"}  # every "without ..." variant: solid grey

# ==================================================================================================
# Data: HistWords slices read straight from the raw archives
# ==================================================================================================

GroupVec = namedtuple("GroupVec", "vec labels")


def load_pickle(path: Path):
    """A Python 2 pickle from the HistWords archives; byte strings are read as latin-1 text."""
    with open(path, "rb") as f:
        return pickle.load(f, encoding="latin1")


def _text(x):
    return x.decode("latin1") if isinstance(x, bytes) else x


class Slice:
    """One corpus-decade. Read it only through ``vec``: the one place a word is judged usable."""

    def __init__(self, corpus: str, decade: int, folder: Path, freqs: dict):
        self.corpus, self.decade = corpus, decade
        self.matrix = np.load(folder / "sgns" / f"{decade}-w.npy", mmap_mode="r")
        vocab = [_text(w) for w in load_pickle(folder / "sgns" / f"{decade}-vocab.pkl")]
        if len(vocab) != len(self.matrix) or len(set(vocab)) != len(vocab):
            raise ValueError(f"{corpus} {decade}: {len(vocab)} vocab entries for {len(self.matrix)} rows")
        self.index = {w: i for i, w in enumerate(vocab)}  # rows are reordered every decade: never reuse a row
        gate = MIN_REL_FREQ[corpus]
        self.passes = set()
        for w in vocab:
            by_decade = freqs.get(w)  # inner dicts are defaultdicts: .get only, so nothing invents a 0.0
            f = None if by_decade is None else by_decade.get(decade)
            if f is not None and f >= gate:
                self.passes.add(w)
        if not self.passes:
            raise ValueError(f"{corpus} {decade}: no word passes the frequency gate")

    def vec(self, word: str):
        """The word's unit vector (float32), or None if absent, below the frequency gate, or dead."""
        i = self.index.get(word)
        if i is None or word not in self.passes:
            return None
        row = np.asarray(self.matrix[i:i + 1], dtype=np.float32)
        norm = np.sqrt(np.einsum("ij,ij->i", row, row, dtype=np.float64))[0]
        if norm <= ZERO_NORM_EPS:
            return None
        return (row[0] / norm).astype(np.float32)


class Data:
    """Every slice, the Warriner ratings, group vectors on demand, and each corpus's rated-word pool."""

    def __init__(self, raw: Path, warriner_path: Path):
        self.slices = {}
        for corpus, folder in CORPORA.items():
            freqs = load_pickle(raw / folder / "freqs.pkl")
            if freqs and isinstance(next(iter(freqs)), bytes):
                freqs = {_text(k): v for k, v in freqs.items()}
            for d in DECADES:
                self.slices[corpus, d] = Slice(corpus, d, raw / folder, freqs)
            del freqs
        df = pd.read_csv(warriner_path, keep_default_na=False, na_values=[], dtype={"Word": str}, low_memory=False)
        # keep_default_na=False: the word "null" stays a word
        self.warriner = dict(zip(df["Word"], pd.to_numeric(df["V.Mean.Sum"], errors="raise").astype(float)))
        self.removed = {w for w in self.warriner if w in LABELS or w.startswith(STEMS)} | set(PLEASANT + UNPLEASANT)
        self._gv = {}
        # each corpus's pool: rated words, leakage removed, usable in all its decades, most pleasant first
        self.pools, self.pool_rows, self.pool_matrix = {}, {}, {}
        for c in CORPORA:
            pool = sorted((w for w in self.warriner if w not in self.removed and self.usable(w, [c])),
                          key=lambda w: (-self.warriner[w], w))
            self.pools[c] = pool
            self.pool_rows[c] = {w: i for i, w in enumerate(pool)}
            for d in DECADES:
                sl = self.slices[c, d]
                self.pool_matrix[c, d] = np.stack([sl.vec(w) for w in pool])  # float32, as stored

    def usable(self, word: str, corpora, decades=DECADES) -> bool:
        return all(self.slices[c, d].vec(word) is not None for c in corpora for d in decades)

    def usable_everywhere(self, words, corpora, decades=DECADES) -> list[str]:
        return [w for w in words if self.usable(w, corpora, decades)]

    def gvecs(self, corpus: str, decade: int, variant: str = PRIMARY) -> dict[str, GroupVec]:
        """Every group with a vector: the unit-length mean of its usable labels under ``variant``."""
        key = (corpus, decade, variant)
        if key not in self._gv:
            sl, out = self.slices[corpus, decade], {}
            for group, labels in {**VARIANTS[PRIMARY], **VARIANTS[variant]}.items():
                if decade < VALID_FROM.get(group, 0):
                    continue
                found = [(w, v) for w in labels if (v := sl.vec(w)) is not None]
                if not found:
                    continue
                m = np.mean(np.asarray([v for _, v in found], dtype=np.float64), axis=0)
                n = float(np.linalg.norm(m))
                if n > ZERO_NORM_EPS:
                    out[group] = GroupVec(m / n, tuple(w for w, _ in found))
            self._gv[key] = out
        return self._gv[key]

    def poles(self, corpus: str, decade: int, words: list[str], n: int):
        """The pleasant pole (the first n words) and the unpleasant pole (the last n), float64 rows."""
        rows, m = self.pool_rows[corpus], self.pool_matrix[corpus, decade]
        return (m[[rows[w] for w in words[:n]]].astype(np.float64),
                m[[rows[w] for w in words[-n:]]].astype(np.float64))


def vectors(sl: Slice, words):
    """(the usable words' unit vectors as float64 rows, the words used, the words missing), in list order."""
    used, missing, rows = [], [], []
    for w in words:
        v = sl.vec(w)
        (missing if v is None else used).append(w)
        if v is not None:
            rows.append(np.asarray(v, dtype=np.float64))
    return (np.stack(rows) if rows else np.empty((0, sl.matrix.shape[1]))), used, missing


# ==================================================================================================
# Measures and statistics
# ==================================================================================================

def cell_seed(*key) -> list[int]:
    """A seed for one cell (pair, decade, variant...): reproducible, and different for every cell."""
    return [SEED, zlib.crc32("|".join(map(str, key)).encode("utf-8"))]


def _at_least(null, obs):
    """null >= obs, with float noise on exact ties counted as ties."""
    return null >= obs - 1e-12 * max(1.0, abs(obs))


def spearman(x, y) -> float:
    """Spearman's rho: Pearson's r between the average ranks, over the pairs where both values exist."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    return float(pd.Series(x[ok]).rank().corr(pd.Series(y[ok]).rank()))


def bootstrap_ci(vals, draws, seed, level):
    """Percentile interval of the mean over ``draws`` resamples with replacement."""
    vals = np.asarray(vals, dtype=np.float64)
    stats = vals[np.random.default_rng(seed).integers(0, vals.size, size=(draws, vals.size))].mean(axis=1)
    tail = (1.0 - level) / 2.0
    lo, hi = np.quantile(stats, [tail, 1.0 - tail])
    return float(lo), float(hi)


Weat = namedtuple("Weat", "statistic effect_size p_value p_two_sided")


def _association(w, a, b):
    """s(w, A, B) = mean cosine with A - mean cosine with B, per row of w (all rows unit vectors)."""
    return (w @ a.T).mean(axis=1) - (w @ b.T).mean(axis=1)


def weat(x, y, a, b, n_perm, seed) -> Weat:
    """Caliskan, Bryson and Narayanan (2017)'s WEAT. Targets X and Y, attributes A and B.

    p = (1 + random splits of X and Y reaching the statistic) / (1 + n_perm); the two-sided p counts
    splits reaching its size in either direction."""
    if len(x) < 2 or len(y) < 2 or len(a) < 1 or len(b) < 1:
        raise ValueError("WEAT needs two target words a side and one attribute word a side")
    s = _association(np.vstack([x, y]), a, b)
    nx = len(x)
    stat = float(s[:nx].sum() - s[nx:].sum())
    effect = float((s[:nx].mean() - s[nx:].mean()) / s.std(ddof=1))
    order = np.argsort(np.random.default_rng(seed).random((n_perm, len(s))), axis=1)
    null = s[order[:, :nx]].sum(axis=1) - s[order[:, nx:]].sum(axis=1)
    return Weat(stat, effect, float((1 + _at_least(null, stat).sum()) / (1 + n_perm)),
                float((1 + _at_least(np.abs(null), abs(stat)).sum()) / (1 + n_perm)))


def weat_interval(x, y, a, b, draws, seed, level):
    """Percentile bootstrap interval for WEAT's d: X's and Y's words resampled, the attributes fixed."""
    sx, sy = _association(x, a, b), _association(y, a, b)
    rng = np.random.default_rng(seed)
    bx = sx[rng.integers(0, len(sx), size=(draws, len(sx)))]
    by = sy[rng.integers(0, len(sy), size=(draws, len(sy)))]
    d = (bx.mean(axis=1) - by.mean(axis=1)) / np.hstack([bx, by]).std(axis=1, ddof=1)
    tail = (1.0 - level) / 2.0
    lo, hi = np.quantile(d, [tail, 1.0 - tail])
    return float(lo), float(hi)


def rnd_terms(m, g1, g2):
    """Garg et al.'s relative norm distance, per neutral word: ||m - v1|| - ||m - v2||, v = a set's mean.
    The RND is their sum; below 0 means the neutral words sit closer to set 1."""
    v1, v2 = g1.mean(axis=0), g2.mean(axis=0)
    return np.linalg.norm(m - v1, axis=1) - np.linalg.norm(m - v2, axis=1)


def _resample_counts(idx, n):
    """draws x n: how often each of n items appears in each row of resampled indices."""
    flat = (idx + n * np.arange(len(idx))[:, None]).ravel()
    return np.bincount(flat, minlength=len(idx) * n).reshape(len(idx), n).astype(np.float64)


def _semaxis_draws(p, q, g, seed):
    """g's projections on the SemAxis (unit(mean P - mean Q)), and on each bootstrap rebuild of it."""
    axis = p.mean(axis=0) - q.mean(axis=0)
    rng = np.random.default_rng(seed)
    cp = _resample_counts(rng.integers(0, len(p), (DRAWS, len(p))), len(p))
    cq = _resample_counts(rng.integers(0, len(q), (DRAWS, len(q))), len(q))
    axes = cp @ p / len(p) - cq @ q / len(q)
    return g @ (axis / np.linalg.norm(axis)), (axes @ g.T) / np.linalg.norm(axes, axis=1, keepdims=True)


def _half_width(vals):
    """Normal-approximation half-width: a percentile interval sits low, as a noisier axis shrinks projections."""
    return NormalDist().inv_cdf(0.5 + CI_LEVEL / 2.0) * vals.std(axis=0, ddof=1)


def semaxis_scores(p, q, g, seed):
    """Tone: each row of g projected on the pleasant-unpleasant axis, with its interval over the pole words."""
    scores, vals = _semaxis_draws(p, q, g, seed)
    half = _half_width(vals)
    return scores, scores - half, scores + half


def semaxis_differences(p, q, g, pairs, seed):
    """tone(i) - tone(j) for each (i, j); both projected on the same rebuilt axes, so the interval is the
    difference's own."""
    scores, vals = _semaxis_draws(p, q, g, seed)
    i, j = (np.array([pair[k] for pair in pairs], dtype=int) for k in (0, 1))
    diff = scores[i] - scores[j]
    half = _half_width(vals[:, i] - vals[:, j])
    return diff, diff - half, diff + half


def implied_ratings(m, ratings, k):
    """Each row's implied rating: the mean rating of its k most similar OTHER rows (rows unit vectors)."""
    m, r = np.asarray(m, dtype=np.float64), np.asarray(ratings, dtype=np.float64)
    out = np.empty(len(m))
    for start in range(0, len(m), CHUNK_ROWS):
        sim = m[start:start + CHUNK_ROWS] @ m.T
        rows = np.arange(len(sim))
        sim[rows, start + rows] = -np.inf  # a word is never its own neighbour
        out[start:start + len(sim)] = r[np.argpartition(-sim, k - 1, axis=1)[:, :k]].mean(axis=1)
    return out


def thin(ratings, target):
    """Which ratings (most pleasant first) stay so that their mean lands closest to ``target``. Only the
    heavier side of the target loses words, at even steps along its ranking, so that side keeps its shape."""
    r = np.asarray(ratings, dtype=float)
    heavy = np.flatnonzero(r < target if r.mean() < target else r > target)
    best_gap, best_drop = abs(r.mean() - target), heavy[:0]
    for k in range(1, len(heavy)):
        drop = heavy[((np.arange(k) + 0.5) * len(heavy) / k).astype(int)]
        gap = abs((r.sum() - r[drop].sum()) / (len(r) - k) - target)
        if gap < best_gap:
            best_gap, best_drop = gap, drop
    stays = np.ones(len(r), dtype=bool)
    stays[best_drop] = False
    return stays


assert thin([8, 6, 4, 4, 2, 2], 5.0).tolist() == [True, True, True, False, True, False]


# ==================================================================================================
# Table helpers
# ==================================================================================================

def touches(variant, a, b):
    return variant == PRIMARY or a in VARIANTS[variant] or b in VARIANTS[variant]


def side(pair: str) -> str:
    return "across the sides" if len(set(pair.split(" vs ")) & LOWER) == 1 else "within a side"


def pair_rows(df, a, b):
    return df[(df.a == a) & (df.b == b)]


def series(df, column):
    """One value per decade, NaN where there is none: a plotted line breaks at a gap, never bridges it."""
    return df.set_index("decade")[column].reindex(DECADES)


def trend(df, column):
    """Least-squares slope per century, or None with fewer than MIN_DECADES decades."""
    s = df.dropna(subset=[column])
    return np.polyfit(s.decade, s[column], 1)[0] * 100 if len(s) >= MIN_DECADES else None


def fmt_or_dash(v, fmt):
    return "-" if v is None or (isinstance(v, float) and not np.isfinite(v)) else fmt.format(v)


def variant_checks(var, value):
    """Per pair x variant: the share of shared decades with the original labels' sign, Spearman rho with
    the original series, and the verdict (reproduces: rho >= MIN_RHO over >= MIN_DECADES decades)."""
    rows = []
    for (pair, v), part in var[var.variant != PRIMARY].groupby(["pair", "variant"], sort=False):
        orig = var[(var.pair == pair) & (var.variant == PRIMARY)]
        both = orig.merge(part, on="decade", suffixes=("_o", "_v"))
        n = len(both)
        rho = spearman(both[f"{value}_o"], both[f"{value}_v"]) if n >= 3 else np.nan
        verdict = "too few decades" if n < MIN_DECADES else ("reproduces" if rho >= MIN_RHO else "differs")
        rows.append({"pair": pair, "variant": v, "decades": n,
                     "same_sign": (np.sign(both[f"{value}_o"]) == np.sign(both[f"{value}_v"])).mean(),
                     "spearman": rho, "verdict": verdict})
    return pd.DataFrame(rows)


def held_up(var, value, marked):
    """Each marked original-label result against every variant that changes its pair: how many keep the
    sign, and how many keep the sign and stay marked."""
    rows = []
    for o in var[(var.variant == PRIMARY) & var[marked]].itertuples():
        alt = var[(var.pair == o.pair) & (var.decade == o.decade) & (var.variant != PRIMARY)]
        same = np.sign(alt[value]) == np.sign(getattr(o, value))
        rows.append({"pair": o.pair, "decade": o.decade, value: getattr(o, value), "comparison": side(o.pair),
                     "variants": len(alt), "same sign": int(same.sum()),
                     f"same sign, {marked}": int((same & alt[marked]).sum())})
    return pd.DataFrame(rows)


def held_summary(held, marked):
    return held.groupby("comparison").apply(lambda h: pd.Series({
        f"{marked} results": len(h), "same sign under every variant": int((h["same sign"] == h.variants).sum()),
        f"and still {marked} under every variant": int((h[f"same sign, {marked}"] == h.variants).sum())}),
        include_groups=False)


def verdict_counts(checks):
    return (checks.groupby("variant", sort=False).verdict.value_counts().unstack(fill_value=0)
            .reindex(columns=["reproduces", "differs", "too few decades"], fill_value=0)
            .rename(index=VARIANT_NAMES))


def expected_split(df, value, marked):
    """Marked across-side results: how many there are, how many favour socialist/democrat/republican,
    and the exceptions."""
    x = df[(df.pair.map(side) == "across the sides") & df[marked]]
    upper = np.where(x.a.isin(LOWER), x[value] < 0, x[value] > 0)
    return len(x), int(upper.sum()), x[~upper]


def strong_pairs(wt):
    """Part 3's strong pairs: WEAT p < ALPHA in at least STRONG_SHARE of their tested decades, strongest first
    (by that share, then by mean |d|). Returns the (a, b) pairs and a table of their strength."""
    strength = wt.groupby("pair", sort=False).agg(a=("a", "first"), b=("b", "first"),
                                                  share=("significant", "mean"), size=("d", lambda d: d.abs().mean()))
    strong = strength[strength.share >= STRONG_SHARE].sort_values(["share", "size"], ascending=False)
    return list(zip(strong.a, strong.b)), strong


def corpus_comparison(df, value, pairs=HEADLINE):
    """ENGALL against COHA per pair: decades, trends, the share with the same sign, and Pearson's r."""
    out = []
    for a, b in pairs:
        e, c = (pair_rows(df[df.corpus == k], a, b) for k in CORPORA)
        both = e.merge(c, on="decade", suffixes=("_e", "_c"))
        out.append({"pair": f"{a} vs {b}", "comparison": side(f"{a} vs {b}"),
                    "ENGALL decades": len(e), "COHA decades": len(c),
                    "ENGALL trend/century": fmt_or_dash(trend(e, value), "{:+.3f}"),
                    "COHA trend/century": fmt_or_dash(trend(c, value), "{:+.3f}"), "shared decades": len(both),
                    "same sign": f"{(np.sign(both[value + '_e']) == np.sign(both[value + '_c'])).mean():.0%}"
                    if len(both) else "-",
                    "r": f"{np.corrcoef(both[value + '_e'], both[value + '_c'])[0, 1]:+.2f}"
                    if len(both) >= MIN_DECADES else "-",
                    "ENGALL mean": f"{both[value + '_e'].mean():+.3f}" if len(both) else "-",
                    "COHA mean": f"{both[value + '_c'].mean():+.3f}" if len(both) else "-"})
    return pd.DataFrame(out)


# ==================================================================================================
# Output: tables, graphs and the summary log
# ==================================================================================================

class Output:
    def __init__(self, root: Path):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self.summary = root / "summary.txt"
        self.summary.write_text("", encoding="utf-8")

    def log(self, *lines):
        text = "\n".join(str(x) for x in lines)
        print(text, flush=True)
        with open(self.summary, "a", encoding="utf-8") as f:
            f.write(text + "\n")

    def save(self, part: str, stem: str, table=None, fig=None):
        folder = self.root / part
        folder.mkdir(exist_ok=True)
        if table is not None:
            table.to_csv(folder / f"{stem}.csv", index=False, float_format="%.6g", lineterminator="\n")
        if fig is not None:
            fig.savefig(folder / f"{stem}.png", dpi=150, bbox_inches="tight", facecolor=SURFACE)
            plt.close(fig)


OUT: Output  # set in main()


def style(ax, ticks=DECADES, zero=True, vertical_zero=False):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=RULE, lw=0.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(RULE)
    ax.tick_params(colors=INK_SOFT, labelsize=8)
    if ticks is not None:
        ax.set_xticks(ticks)
        ax.tick_params(axis="x", labelrotation=45)
    if zero:
        (ax.axvline if vertical_zero else ax.axhline)(0, color=INK_SOFT, lw=0.8, zorder=1)


def band(ax, ser, lo, hi, color, alpha):
    """An interval band; a decade with no neighbour on either side gets a whisker instead."""
    has = ser.notna().to_numpy()
    ax.fill_between(DECADES, lo, hi, where=has, color=color, alpha=alpha, lw=0, zorder=2, interpolate=False)
    alone = has & ~np.r_[False, has[:-1]] & ~np.r_[has[1:], False]
    if alone.any():
        ax.vlines(np.asarray(DECADES)[alone], np.asarray(lo)[alone], np.asarray(hi)[alone], color=color, lw=4,
                  alpha=min(1.0, 2 * alpha), zorder=2)


def _grid_of_headline(title, legend_keys, ncol, pairs=HEADLINE):
    """One panel per pair, two rows: 2 x 2 for the four headline pairs, wider for more."""
    cols = max(2, -(-len(pairs) // 2))
    fig, axes = plt.subplots(2, cols, figsize=(5 * cols, 6.6), facecolor=SURFACE, sharex=True)
    fig.suptitle(title, fontsize=11, color=INK)
    if legend_keys:
        fig.legend(handles=legend_keys, loc="lower center", ncol=ncol, frameon=False, fontsize=9)
    for ax in axes.flat[len(pairs):]:
        ax.set_visible(False)
    return fig, list(zip(axes.flat, pairs))


def plot_headline(df, value, ylabel, title, part, stem, marked=None, marked_label="", reference=None,
                  reference_label="", with_band=True, pairs=HEADLINE):
    """The four headline pairs (or ``pairs``) on one corpus: the series with its interval band; filled
    markers where ``marked`` is True, hollow where not; an optional reference series dashed in grey."""
    keys = []
    if marked is not None:
        keys = [Line2D([], [], ls="none", marker=MARKER, ms=7, mfc=f, mec=COLOUR, mew=1.4, label=lab)
                for f, lab in ((COLOUR, marked_label), (SURFACE, "not " + marked_label.split(":")[0]))]
    if reference is not None:
        keys.append(Line2D([], [], color=INK_SOFT, lw=1, ls="--", label=reference_label))
    fig, cells = _grid_of_headline(title, keys, 3, pairs)
    for ax, (a, b) in cells:
        part_ = pair_rows(df, a, b)
        style(ax)
        if reference is not None:
            ax.plot(DECADES, series(pair_rows(reference, a, b), value), color=INK_SOFT, lw=1, ls="--", zorder=2)
        if with_band:
            band(ax, series(part_, value), series(part_, "ci_low"), series(part_, "ci_high"), COLOUR, 0.18)
        if marked is None:
            ax.plot(DECADES, series(part_, value), color=COLOUR, marker=MARKER, ms=6, lw=1.6, zorder=3)
        else:
            ax.plot(DECADES, series(part_, value), color=COLOUR, lw=1.2, zorder=3)
            for flag, face in ((True, COLOUR), (False, SURFACE)):
                sub = part_[part_[marked] == flag]
                ax.plot(sub.decade, sub[value], ls="none", marker=MARKER, ms=7, mfc=face, mec=COLOUR, mew=1.4,
                        zorder=4)
        ax.set_title(f"{a} vs {b}", fontsize=10, color=INK)
        ax.set_ylabel(ylabel.format(a=a), fontsize=8, color=INK_SOFT)
    fig.tight_layout(rect=(0, 0.05 if keys else 0, 1, 1))
    OUT.save(part, stem, df[df.pair.isin([f"{a} vs {b}" for a, b in pairs])], fig)


def plot_corpora(df, value, ylabel, title, part, stem, with_band=True, before=None, before_label="",
                 pairs=HEADLINE):
    """The four headline pairs (or ``pairs``) in both corpora, in each corpus's colour; optional earlier
    series dashed."""
    keys = [Line2D([], [], color=CORPUS_STYLE[c][0], marker=CORPUS_STYLE[c][1], ms=6, lw=1.6, label=NAMES[c])
            for c in CORPORA]
    if before is not None:
        keys.append(Line2D([], [], color=INK_SOFT, lw=1, ls="--", label=before_label))
    fig, cells = _grid_of_headline(title, keys, 3, pairs)
    for ax, (a, b) in cells:
        style(ax)
        for c in CORPORA:
            colour, marker = CORPUS_STYLE[c]
            part_ = pair_rows(df[df.corpus == c], a, b)
            if before is not None:
                ax.plot(DECADES, series(pair_rows(before[before.corpus == c], a, b), value), color=colour, lw=1,
                        ls="--", zorder=2)
            if with_band:
                band(ax, series(part_, value), series(part_, "ci_low"), series(part_, "ci_high"), colour, 0.15)
            ax.plot(DECADES, series(part_, value), color=colour, marker=marker, ms=6, lw=1.6, zorder=3)
        ax.set_title(f"{a} vs {b}", fontsize=10, color=INK)
        ax.set_ylabel(ylabel.format(a=a), fontsize=8, color=INK_SOFT)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    OUT.save(part, stem, df, fig)


def plot_heatmap(df, value, fmt, title, cbar_label, part, stem, starred=None):
    """Pairs x decades. Every cell with a value prints it; a hatched cell has none (never drawn as zero)."""
    names = [f"{a} vs {b}" for a, b in PAIRS]
    grid = df.pivot(index="pair", columns="decade", values=value).reindex(index=names, columns=DECADES)
    stars = (df.assign(s=df[starred].astype(float)).pivot(index="pair", columns="decade", values="s")
             .reindex(index=names, columns=DECADES) if starred else None)
    vmax = float(np.nanmax(np.abs(grid.to_numpy(float))))
    fig, ax = plt.subplots(figsize=(12, 6.8), facecolor=SURFACE)
    ax.add_patch(plt.Rectangle((-0.5, -0.5), len(DECADES), len(names), facecolor=SURFACE, edgecolor=RULE,
                               hatch="////", lw=0, zorder=0))
    im = ax.imshow(np.ma.masked_invalid(grid.to_numpy(float)), cmap=LEAN, vmin=-vmax, vmax=vmax, aspect="auto",
                   zorder=1)
    for i, name in enumerate(names):
        for j, d in enumerate(DECADES):
            v = grid.loc[name, d]
            if np.isfinite(v):
                star = "*" if stars is not None and stars.loc[name, d] == 1.0 else ""
                ax.text(j, i, fmt.format(v) + star, ha="center", va="center", fontsize=6.5,
                        color="white" if abs(v) > 0.55 * vmax else INK)
    ax.set_xticks(range(len(DECADES)), DECADES, fontsize=8, color=INK_SOFT)
    ax.set_yticks(range(len(names)), names, fontsize=8, color=INK)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.ax.tick_params(labelsize=8, colors=INK_SOFT)
    cb.set_label(cbar_label, fontsize=8, color=INK_SOFT)
    ax.set_title(title, fontsize=11, color=INK, loc="left")
    fig.tight_layout()
    OUT.save(part, stem, df, fig)


def plot_variants(var, value, ylabel, title, part, stem):
    """The headline pairs: the original labels in colour, every variant that changes the pair in grey."""
    keys = [Line2D([], [], color=COLOUR, marker=MARKER, ms=6, lw=1.8, label=VARIANT_NAMES[PRIMARY]),
            Line2D([], [], color=INK_SOFT, lw=0.9, label="without one label"),
            Line2D([], [], color=INK_SOFT, lw=0.9, ls="--", label=VARIANT_NAMES["singular_only"]),
            Line2D([], [], color=INK_SOFT, lw=0.9, ls=":", label=VARIANT_NAMES["communist_extended"])]
    fig, cells = _grid_of_headline(title, keys, 4)
    for ax, (a, b) in cells:
        style(ax)
        part_ = var[var.pair == f"{a} vs {b}"]
        for v, line in part_.groupby("variant", sort=False):
            if v != PRIMARY:
                ax.plot(DECADES, series(line, value), color=INK_SOFT, lw=0.9, alpha=0.7, ls=VARIANT_LINE.get(v, "-"),
                        zorder=2)
        ax.plot(DECADES, series(part_[part_.variant == PRIMARY], value), color=COLOUR, marker=MARKER, ms=6, lw=1.8,
                zorder=3)
        ax.set_title(f"{a} vs {b}", fontsize=10, color=INK)
        ax.set_ylabel(ylabel.format(a=a), fontsize=8, color=INK_SOFT)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    OUT.save(part, stem, var[var.pair.isin([f"{a} vs {b}" for a, b in HEADLINE])], fig)


def plot_agreement(checks, title, part, stem):
    """Pairs x variants. Colour and top line: share of decades with the original sign; bottom: Spearman rho.
    Outlined in red: the shape over time is not reproduced. Hatched: the variant changes neither group."""
    pairs = [f"{a} vs {b}" for a, b in PAIRS]
    cols = [v for v in VARIANTS if v != PRIMARY]
    grid, rho, verdict = (checks.pivot(index="pair", columns="variant", values=c).reindex(index=pairs, columns=cols)
                          for c in ("same_sign", "spearman", "verdict"))
    fig, ax = plt.subplots(figsize=(13, 7.4), facecolor=SURFACE)
    ax.add_patch(plt.Rectangle((-0.5, -0.5), len(cols), len(pairs), facecolor=SURFACE, edgecolor=RULE,
                               hatch="////", lw=0, zorder=0))
    im = ax.imshow(np.ma.masked_invalid(grid.to_numpy(float)), cmap=SHARE, vmin=0.5, vmax=1, aspect="auto", zorder=1)
    for i, pair in enumerate(pairs):
        for j, v in enumerate(cols):
            share = grid.loc[pair, v]
            if np.isfinite(share):
                r = rho.loc[pair, v]
                ax.text(j, i, f"{share:.0%}\n" + (f"ρ {r:+.2f}" if np.isfinite(r) else "ρ –"), ha="center",
                        va="center", fontsize=6.5, color="white" if share > 0.8 else INK)
                if verdict.loc[pair, v] != "reproduces":
                    ax.add_patch(plt.Rectangle((j - 0.46, i - 0.44), 0.92, 0.88, fill=False, edgecolor=CRITICAL,
                                               lw=1.8, zorder=3))
    ax.set_xticks(range(len(cols)), [VARIANT_NAMES[v] for v in cols], fontsize=8, color=INK, rotation=40, ha="right")
    ax.set_yticks(range(len(pairs)), pairs, fontsize=8, color=INK)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02, format=PercentFormatter(1.0, decimals=0))
    cb.ax.tick_params(labelsize=8, colors=INK_SOFT)
    cb.set_label("decades with the original labels' sign (50% = chance)", fontsize=8, color=INK_SOFT)
    ax.set_title(f"{title}\nTop number and colour: share of decades with the original sign. Bottom: Spearman ρ with "
                 f"the original series.\nOutlined in red: ρ < {MIN_RHO:.2f}, the shape over time is not reproduced. "
                 "Hatched: the variant changes neither group.", fontsize=9, color=INK, loc="left")
    fig.tight_layout()
    OUT.save(part, stem, checks, fig)


# ==================================================================================================
# Part 1: replication of two published measures
# ==================================================================================================

def part1_replication(data: Data):
    OUT.log("", "=" * 100, "PART 1. Replication: two published measures through this loader", "=" * 100)
    sl = data.slices["engall", 1990]
    sets = {name: vectors(sl, words) for name, words in
            (("flowers", FLOWERS), ("insects", INSECTS), ("pleasant", PLEASANT), ("unpleasant", UNPLEASANT))}
    for name, (_, used, missing) in sets.items():
        OUT.log(f"  {name:10} {len(used)} of {len(used) + len(missing)} usable"
                + (f"; missing: {', '.join(missing)}" if missing else ""))
    r = weat(*(sets[n][0] for n in ("flowers", "insects", "pleasant", "unpleasant")), N_PERM, SEED)
    OUT.log(f"WEAT 1 (flowers/insects vs pleasant/unpleasant), ENGALL 1990s: d = {r.effect_size:.2f}, "
            f"p = {r.p_value:.1e} (published on GloVe: d = 1.50, p < 1e-7; smallest p here {1 / (N_PERM + 1):.0e})")

    decades = [d for d in DECADES if d >= 1910]
    women, men, occ = (data.usable_everywhere(ws, ["engall"], decades) for ws in (WOMEN, MEN, OCCUPATIONS))
    OUT.log(f"usable in every decade 1910s-1990s: women {len(women)}, men {len(men)}, occupations {len(occ)}")
    rows = []
    for d in decades:
        s = data.slices["engall", d]
        rows.append({"decade": d, "rnd": float(rnd_terms(vectors(s, occ)[0], vectors(s, women)[0],
                                                          vectors(s, men)[0]).sum())})
    rnd = pd.DataFrame(rows)
    slope = np.polyfit(rnd.decade, rnd.rnd, 1)[0] * 100
    OUT.log("RND, occupations between women's and men's words (below 0: closer to women): "
            + ", ".join(f"{d}s {v:+.2f}" for d, v in zip(rnd.decade, rnd.rnd)),
            f"trend {slope:+.2f} per century: {'toward women' if slope < 0 else 'toward men'}, as Garg et al. report")
    fig, ax = plt.subplots(figsize=(6.4, 3.2), facecolor=SURFACE)
    style(ax, ticks=decades)
    ax.plot(rnd.decade, rnd.rnd, color=COLOUR, marker=MARKER, lw=1.6)
    ax.set_ylabel("relative norm distance\n(below 0: closer to women)", fontsize=9, color=INK_SOFT)
    ax.set_title("Occupations against women's and men's words, ENGALL", fontsize=10, color=INK)
    fig.tight_layout()
    OUT.save("1_replication", "gender_rnd", rnd, fig)


# ==================================================================================================
# Part 2: occupations between two political groups (relative norm distance)
# ==================================================================================================

def occupation_rnd(data, corpus, occupations, pairs, variants=(PRIMARY,)):
    """RND per pair x variant x decade; for the original labels also its bootstrap interval and the terms.
    Poles in the order (b, a), so above 0 means the occupations sit closer to a."""
    rows, terms = [], []
    occ = {d: vectors(data.slices[corpus, d], occupations)[0] for d in DECADES}
    for a, b in pairs:
        for v in variants:
            if not touches(v, a, b):
                continue
            for d in DECADES:
                gv = data.gvecs(corpus, d, v)
                if a not in gv or b not in gv:
                    continue  # a missing row: one group has no vector under these labels
                t = rnd_terms(occ[d], gv[b].vec[None, :], gv[a].vec[None, :])
                row = {"corpus": corpus, "variant": v, "pair": f"{a} vs {b}", "a": a, "b": b, "decade": d,
                       "rnd": float(t.sum()), "labels_a": "+".join(gv[a].labels), "labels_b": "+".join(gv[b].labels)}
                if v == PRIMARY:
                    lo, hi = bootstrap_ci(t, DRAWS, cell_seed("political_rnd", corpus, a, b, d), CI_LEVEL)
                    row.update(ci_low=lo * len(t), ci_high=hi * len(t))
                    terms.append(pd.DataFrame({"pair": f"{a} vs {b}", "a": a, "b": b, "decade": d,
                                               "occupation": occupations, "term": t}))
                rows.append(row)
    return pd.DataFrame(rows), (pd.concat(terms, ignore_index=True) if terms else None)


def part2_occupations(data: Data):
    OUT.log("", "=" * 100, "PART 2. Occupations between two political groups (relative norm distance)", "=" * 100)
    P = "2_occupations"
    occupations = data.usable_everywhere(OCCUPATIONS, ["engall"])
    OUT.log(f"ENGALL: {len(occupations)} of {len(OCCUPATIONS)} occupations usable in all {len(DECADES)} decades")
    var, terms = occupation_rnd(data, "engall", occupations, PAIRS, list(VARIANTS))
    rnd = var[var.variant == PRIMARY].drop(columns="variant")
    OUT.save(P, "rnd_all_pairs", rnd)

    summary = []
    for a, b in PAIRS:
        part_ = pair_rows(rnd, a, b)
        summary.append({"pair": f"{a} vs {b}", "decades": len(part_),
                        "first": f"{part_.decade.iloc[0]}: {part_.rnd.iloc[0]:+.2f}",
                        "last": f"{part_.decade.iloc[-1]}: {part_.rnd.iloc[-1]:+.2f}",
                        "trend/century": fmt_or_dash(trend(part_, "rnd"), "{:+.2f}"),
                        "closer to a (CI > 0)": int((part_.ci_low > 0).sum()),
                        "closer to b (CI < 0)": int((part_.ci_high < 0).sum())})
    OUT.log("Every pair (above 0: the occupations sit closer to the first-named group):",
            pd.DataFrame(summary).to_string(index=False))
    plot_headline(rnd, "rnd", "RND\n(above 0: closer to {a})",
                  f"Occupations between two political groups, ENGALL ({len(occupations)} occupations); "
                  f"band = {CI_LEVEL:.0%} interval", P, "rnd_headline")
    plot_heatmap(rnd, "rnd", "{:+.1f}", f"Occupations between every pair of groups, ENGALL ({len(occupations)} "
                 "occupations)", "RND. Above 0 (teal): closer to the first-named group.\nBelow 0 (brown): closer to "
                 "the second. Hatched: one group has no vector.", P, "rnd_heatmap")

    # which occupations lean which way, against the decade's average occupation, by 30-year era:
    # 1850–1880 holds the 1850s, 1860s and 1870s; the last era ends with the 1990s, where the data ends
    names = [f"{a} vs {b}" for a, b in HEADLINE]
    lean = terms[terms.pair.isin(names)].copy()
    lean["lean"] = lean.term - lean.groupby(["pair", "decade"]).term.transform("mean")
    lean["era"] = lean.decade.map(ERA_OF)
    era_lean = (lean.groupby(["pair", "a", "b", "era", "occupation"], sort=False)
                .agg(lean=("lean", "mean"), decades=("decade", "nunique")).reset_index())
    eras = [f"{lo}–{hi}" for lo, hi in ERAS]
    fig, axes = plt.subplots(len(HEADLINE), len(eras), figsize=(3.3 * len(eras), 13), facecolor=SURFACE,
                             sharex="row")
    for row, (a, b) in zip(axes, HEADLINE):
        for ax, era in zip(row, eras):
            part_ = era_lean[(era_lean.a == a) & (era_lean.b == b) & (era_lean.era == era)].sort_values(
                "lean", ascending=False)
            used = sorted(lean.decade[(lean.pair == f"{a} vs {b}") & (lean.era == era)].unique())
            short = f" ({', '.join(f'{d}s' for d in used)} only)" if 0 < len(used) < ERA_SPAN // 10 else ""
            ax.set_title(f"{a} vs {b}, {era}{short}", fontsize=9, color=INK)
            if part_.empty:
                ax.set_axis_off()
                ax.text(0.5, 0.5, "no decade with a vector\nfor both groups", ha="center", va="center",
                        transform=ax.transAxes, fontsize=8, color=INK_SOFT)
                continue
            style(ax, ticks=None, vertical_zero=True)
            shown = pd.concat([part_.head(5), part_.tail(5)])
            y = np.arange(len(shown))[::-1]
            ax.barh(y, shown.lean, height=0.7, color=[TOWARD_A if v > 0 else TOWARD_B for v in shown.lean], zorder=2)
            ax.set_yticks(y, shown.occupation, fontsize=8, color=INK)
            ax.set_xlabel(f"← closer to {b}   ·   closer to {a} →", fontsize=8, color=INK_SOFT)
    fig.suptitle("The 5 occupations leaning furthest each way, relative to the decade's average occupation, ENGALL\n"
                 f"{ERA_SPAN}-year eras of {ERA_SPAN // 10} decades each: {eras[0]} is the "
                 f"{', '.join(f'{d}s' for d in range(ERAS[0][0], ERAS[0][1], 10))}",
                 fontsize=11, color=INK)
    fig.tight_layout()
    OUT.save(P, "occupation_lean", era_lean, fig)

    # label variants
    checks = variant_checks(var, "rnd")
    OUT.log(f"Label variants: {len(checks)} pair x variant comparisons; "
            f"{int((checks.verdict == 'reproduces').sum())} reproduce the original series",
            verdict_counts(checks).to_string())
    singular = var[var.variant == "singular_only"]
    OUT.log("capitalist's trend per century, one label each against the original labels: "
            + "; ".join(f"vs {b}: {trend(pair_rows(singular, 'capitalist', b), 'rnd'):+.2f} against "
                        f"{trend(pair_rows(rnd, 'capitalist', b), 'rnd'):+.2f}"
                        for b in ("socialist", "communist", "democrat", "republican")))
    plot_variants(var, "rnd", "RND\n(above 0: closer to {a})",
                  "Occupations between two groups, ENGALL: original labels and every label variant", P,
                  "rnd_label_variants")
    plot_agreement(checks, "Occupations between two groups: does each label variant agree with the original labels?",
                   P, "rnd_label_agreement")

    # COHA side check: both corpora on the occupations usable in every decade of both
    shared = data.usable_everywhere(OCCUPATIONS, list(CORPORA))
    side_rnd = pd.concat([occupation_rnd(data, c, shared, HEADLINE)[0] for c in CORPORA], ignore_index=True)
    plot_corpora(side_rnd, "rnd", "RND\n(above 0: closer to {a})",
                 f"Occupations between two groups, both corpora, on the {len(shared)} occupations usable in both; "
                 f"band = {CI_LEVEL:.0%} interval", P, "rnd_coha")
    OUT.log(f"COHA side check on {len(shared)} shared occupations (untested; read for direction):",
            corpus_comparison(side_rnd, "rnd").to_string(index=False))
    return rnd


# ==================================================================================================
# Part 3: WEAT between two groups' labels
# ==================================================================================================

def weat_rows(data, corpus, pleasant, unpleasant, pairs, variants=(PRIMARY,)):
    """WEAT per pair x variant x decade: the pleasant words are X, the unpleasant Y, and each group's labels
    the attributes, so d > 0 means the pleasant words lean toward a. The original labels need two usable
    labels a side (and get a bootstrap interval for d); a variant needs one."""
    rows, skipped = [], []
    xy = {d: (vectors(data.slices[corpus, d], pleasant)[0], vectors(data.slices[corpus, d], unpleasant)[0])
          for d in DECADES}
    for a, b in pairs:
        for v in variants:
            if not touches(v, a, b):
                continue
            labels = {**VARIANTS[PRIMARY], **VARIANTS[v]}
            for d in DECADES:
                if any(d < VALID_FROM.get(g, 0) for g in (a, b)):
                    continue
                sl = data.slices[corpus, d]
                (A, used_a, _), (B, used_b, _) = vectors(sl, labels[a]), vectors(sl, labels[b])
                least = 2 if v == PRIMARY else 1
                if len(A) < least or len(B) < least:
                    if v == PRIMARY:
                        skipped.append(f"{a} vs {b} {d}")
                    continue
                key = ("political_weat", corpus, a, b, d) + (() if v == PRIMARY else (v,))
                r = weat(*xy[d], A, B, N_PERM, cell_seed(*key))
                row = {"corpus": corpus, "variant": v, "pair": f"{a} vs {b}", "a": a, "b": b, "decade": d,
                       "d": r.effect_size, "p": r.p_two_sided, "significant": r.p_two_sided < ALPHA,
                       "labels_a": "+".join(used_a), "labels_b": "+".join(used_b)}
                if v == PRIMARY:
                    row["ci_low"], row["ci_high"] = weat_interval(
                        *xy[d], A, B, DRAWS, cell_seed("political_weat_ci", corpus, a, b, d), CI_LEVEL)
                rows.append(row)
    return pd.DataFrame(rows), skipped


def part3_weat(data: Data):
    OUT.log("", "=" * 100, "PART 3. WEAT: pleasant vs unpleasant words between two groups' labels", "=" * 100)
    P = "3_weat"
    pleasant, unpleasant = (data.usable_everywhere(ws, ["engall"]) for ws in (PLEASANT, UNPLEASANT))
    OUT.log(f"ENGALL, usable in all decades: pleasant {len(pleasant)} of {len(PLEASANT)}, "
            f"unpleasant {len(unpleasant)} of {len(UNPLEASANT)}")
    var, skipped = weat_rows(data, "engall", pleasant, unpleasant, PAIRS, list(VARIANTS))
    wt = var[var.variant == PRIMARY].drop(columns="variant").reset_index(drop=True)
    OUT.save(P, "weat_all_pairs", wt)
    OUT.log(f"{len(wt)} tests with the original labels; {int(wt.significant.sum())} have p < {ALPHA} (two-sided, "
            f"uncorrected; about {len(wt) * ALPHA:.0f} would by chance)",
            f"skipped for want of two usable labels a side: {', '.join(skipped)}")
    across = wt[wt.pair.map(side) == "across the sides"]
    n_sig, n_up, _ = expected_split(wt, "d", "significant")
    within_sig = int((wt.significant & (wt.pair.map(side) == "within a side")).sum())
    OUT.log(f"The split: {len(across)} tests compare one side with the other; {n_sig} have p < {ALPHA}, and {n_up} "
            f"of those favour socialist/democrat/republican. Within a side: {within_sig} of "
            f"{len(wt) - len(across)} have p < {ALPHA}.")
    summary = [{"pair": f"{a} vs {b}", "tests": len(p_ := pair_rows(wt, a, b)), "mean d": f"{p_.d.mean():+.2f}",
                f"p < {ALPHA}, a pleasanter": int((p_.significant & (p_.d > 0)).sum()),
                f"p < {ALPHA}, b pleasanter": int((p_.significant & (p_.d < 0)).sum())} for a, b in PAIRS]
    OUT.log(pd.DataFrame(summary).to_string(index=False))
    plot_headline(wt, "d", "WEAT effect size d\n(above 0: pleasant words closer to {a})",
                  f"Pleasant vs unpleasant words between two groups' labels (WEAT), ENGALL; band = {CI_LEVEL:.0%} "
                  "interval", P, "weat_headline", marked="significant",
                  marked_label=f"p < {ALPHA}: two-sided, uncorrected")
    plot_heatmap(wt, "d", "{:+.2f}", "Pleasant vs unpleasant words between every pair of groups (WEAT), ENGALL",
                 f"WEAT d. Above 0 (teal): pleasant words closer to the first-named group.\nBelow 0 (brown): closer "
                 f"to the second. * p < {ALPHA}, uncorrected. Hatched: not tested.", P, "weat_heatmap",
                 starred="significant")

    # the strong pairs: p < ALPHA in at least STRONG_SHARE of their tested decades, strongest first
    strong, strength = strong_pairs(wt)
    OUT.log(f"Strong pairs (p < {ALPHA} in at least {STRONG_SHARE:.0%} of their tested decades): "
            + "; ".join(f"{p} {s:.0%}, mean |d| {m:.2f}"
                        for p, s, m in zip(strength.index, strength.share, strength["size"])))
    plot_headline(wt, "d", "WEAT effect size d\n(above 0: pleasant words closer to {a})",
                  f"The strong pairs: p < {ALPHA} in at least {STRONG_SHARE:.0%} of their tested decades (WEAT, "
                  f"ENGALL; chosen from these results); band = {CI_LEVEL:.0%} interval", P, "weat_strong_pairs",
                  marked="significant", marked_label=f"p < {ALPHA}: two-sided, uncorrected", pairs=strong)

    # label variants: the real test of the p-values, which treat the labels as fixed
    checks = variant_checks(var, "d")
    held = held_up(var, "d", "significant")
    OUT.save(P, "weat_original_results_held", held)
    OUT.log(f"Label variants: {len(checks)} comparisons; {int((checks.verdict == 'reproduces').sum())} reproduce",
            verdict_counts(checks).to_string(),
            f"The {len(held)} original-label results with p < {ALPHA}, against every variant that changes their pair:",
            held_summary(held, "significant").to_string())
    plot_variants(var, "d", "WEAT effect size d\n(above 0: pleasant words closer to {a})",
                  "WEAT between two groups' labels, ENGALL: original labels and every label variant", P,
                  "weat_label_variants")
    plot_agreement(checks, "WEAT: does each label variant agree with the original labels?", P, "weat_label_agreement")

    # COHA side check
    shared_p, shared_u = (data.usable_everywhere(ws, list(CORPORA)) for ws in (PLEASANT, UNPLEASANT))
    side_weat = pd.concat([weat_rows(data, c, shared_p, shared_u, HEADLINE)[0] for c in CORPORA], ignore_index=True)
    plot_corpora(side_weat, "d", "WEAT effect size d\n(above 0: pleasant words closer to {a})",
                 f"WEAT between two groups' labels, both corpora: {len(shared_p)} pleasant and {len(shared_u)} "
                 "unpleasant words usable in both; untested", P, "weat_coha", with_band=False)
    OUT.log("COHA side check (untested; read for direction):", corpus_comparison(side_weat, "d").to_string(index=False))
    return wt


# ==================================================================================================
# Part 4: SemAxis tone on axes of growing size
# ==================================================================================================

def part4_axis_size(data: Data, wt: pd.DataFrame):
    OUT.log("", "=" * 100, "PART 4. SemAxis: tone on a pleasant-unpleasant axis of growing size", "=" * 100)
    P = "4_axis_size"
    pool = data.pools["engall"]
    leaked = sorted(w for w in data.warriner if w in LABELS or w.startswith(STEMS))
    OUT.log(f"removed from every axis: {len(leaked)} label words and their forms ({', '.join(leaked)}), "
            "and the 50 WEAT words",
            f"ENGALL pool: {len(pool):,} rated words usable in all {len(DECADES)} decades")
    per_pole = {n: (len(pool) // 2 if n == "all" else n) for n in N_SIZES}
    name = {n: f"all ({per_pole[n]:,})" if n == "all" else f"{n:,}" for n in N_SIZES}
    half = len(pool) // 2
    pd.DataFrame({"word": pool, "valence": [data.warriner[w] for w in pool],
                  "pole": ["pleasant"] * half + ["middle"] * (len(pool) - 2 * half) + ["unpleasant"] * half,
                  "rank_in_pole": list(range(1, half + 1)) + [0] * (len(pool) - 2 * half) + list(range(half, 0, -1))}
                 ).pipe(lambda t: OUT.save(P, "axis_words", t))

    # the leakage audit: the rated words nearest each group vector are context words, not label forms
    audit = []
    for g in ORDER:
        seen = pd.Series([pool[i] for d in DECADES if g in data.gvecs("engall", d)
                          for i in np.argsort(-(data.pool_matrix["engall", d].astype(np.float64)
                                                @ data.gvecs("engall", d)[g].vec))[:10]]).value_counts()
        audit.append(f"  {g:11} " + ", ".join(f"{w} ({k})" for w, k in seen.head(8).items()))
    OUT.log("nearest remaining rated words to each group (times in a decade's top 10):", *audit)

    rows = []
    for n in N_SIZES:
        k = per_pole[n]
        for d in DECADES:
            gv = data.gvecs("engall", d)
            groups = [g for g in ORDER if g in gv]
            p, q = data.poles("engall", d, pool, k)
            s, lo, hi = semaxis_scores(p, q, np.stack([gv[g].vec for g in groups]), cell_seed("political_semaxis", n, d))
            rows += [{"n": n, "n_per_pole": k, "decade": d, "group": g, "tone": a, "ci_low": b, "ci_high": c}
                     for g, a, b, c in zip(groups, s, lo, hi)]
    tone = pd.DataFrame(rows)
    tone["width"] = tone.ci_high - tone.ci_low

    def steps(part_):
        s = part_.sort_values("decade")
        return [(x, y) for x, y in zip(s.iloc[:-1].itertuples(), s.iloc[1:].itertuples()) if y.decade - x.decade == 10]

    summary = []
    for n in N_SIZES:
        for g in ORDER:
            part_ = tone[(tone.n == n) & (tone.group == g)]
            largest = tone[(tone.n == "all") & (tone.group == g)].set_index("decade").tone
            st = steps(part_)
            summary.append({"n": n, "n_per_pole": per_pole[n], "group": g, "decades": len(part_),
                            "mean_tone": part_.tone.mean(), "median_width": part_.width.median(),
                            "rho_with_all": spearman(part_.set_index("decade").tone, largest.reindex(part_.decade)),
                            "resolved_changes": sum((y.ci_low > x.ci_high) or (y.ci_high < x.ci_low) for x, y in st),
                            "decade_changes": len(st)})
    summary = pd.DataFrame(summary)
    by_n = summary.groupby("n", sort=False).agg(per_pole=("n_per_pole", "first"),
                                                median_interval_width=("median_width", "median"),
                                                median_rho_with_all=("rho_with_all", "median"),
                                                resolved_changes=("resolved_changes", "sum"),
                                                decade_changes=("decade_changes", "sum"))
    OUT.save(P, "tone_by_axis_size", tone)
    OUT.save(P, "what_a_bigger_axis_buys", summary)
    OUT.log("What a bigger axis buys, over the six groups:", by_n.round(3).to_string(),
            "Mean tone by group (above 0: nearer the pleasant pole):",
            summary.pivot(index="group", columns="n", values="mean_tone").reindex(ORDER)[N_SIZES]
            .rename(columns=name).round(3).to_string())

    colour_of = dict(zip(N_SIZES, BLUE_RAMP[2::2]))
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), facecolor=SURFACE, sharex=True)
    for ax, g in zip(axes.flat, ORDER):
        style(ax)
        for n in N_SIZES:
            ax.plot(DECADES, series(tone[(tone.n == n) & (tone.group == g)], "tone"), color=colour_of[n], lw=1.5,
                    marker="o", ms=4, zorder=3)
        ax.set_title(g, fontsize=10, color=INK)
        ax.set_ylabel("tone (SemAxis score)\n(above 0: nearer pleasant)", fontsize=8, color=INK_SOFT)
    fig.legend(handles=[Line2D([], [], color=colour_of[n], lw=1.5, marker="o", ms=4, label=name[n]) for n in N_SIZES],
               loc="lower center", ncol=len(N_SIZES), frameon=False, fontsize=9, title="words per pole",
               title_fontsize=9)
    fig.suptitle("Tone of each group on a pleasant-unpleasant axis of growing size, ENGALL", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    OUT.save(P, "tone_by_axis_size", fig=fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), facecolor=SURFACE)
    x = list(range(len(N_SIZES)))
    for ax, (col, total, ylabel, title) in zip(axes, [
            ("median_width", "median_interval_width", "median 95% interval width", "Intervals"),
            ("rho_with_all", "median_rho_with_all", "Spearman ρ with the largest axis", "Stability"),
            ("resolved_changes", "resolved_changes", "decade changes with separate intervals", "Changes resolved")]):
        style(ax, ticks=None)
        if col != "resolved_changes":
            for g in ORDER:
                ax.plot(x, summary[summary.group == g][col], color=INK_SOFT, lw=0.8, alpha=0.6, zorder=2)
        ax.plot(x, by_n[total], color=COLOUR, lw=2, marker=MARKER, ms=6, zorder=3)
        ax.set_xticks(x, [name[n] for n in N_SIZES], rotation=45)
        ax.set_xlabel("words per pole", fontsize=8, color=INK_SOFT)
        ax.set_ylabel(ylabel, fontsize=8, color=INK_SOFT)
        ax.set_title(title, fontsize=10, color=INK)
    fig.suptitle("What a bigger axis buys, ENGALL (thick: all six groups; thin: one group)", fontsize=11, color=INK)
    fig.tight_layout()
    OUT.save(P, "what_a_bigger_axis_buys", fig=fig)

    # agreement with WEAT: no words in common, so agreement cannot come from shared words
    wide = tone.pivot_table(index=["n", "decade"], columns="group", values="tone").reset_index()
    rows = []
    for n in N_SIZES:
        t = wide[wide.n == n].set_index("decade")
        for w in wt.itertuples():
            if w.a in t and w.b in t and np.isfinite(t.at[w.decade, w.a]) and np.isfinite(t.at[w.decade, w.b]):
                rows.append({"n": n, "pair": w.pair, "decade": w.decade, "weat_d": w.d, "weat_p": w.p,
                             "weat_significant": w.significant,
                             "tone_difference": t.at[w.decade, w.a] - t.at[w.decade, w.b]})
    compare = pd.DataFrame(rows)
    compare["same_sign"] = np.sign(compare.weat_d) == np.sign(compare.tone_difference)
    agree = compare.groupby("n", sort=False).apply(lambda c: pd.Series({
        "pair_decades": len(c), "spearman": spearman(c.weat_d, c.tone_difference), "same_sign_all": c.same_sign.mean(),
        f"same_sign_where_p < {ALPHA}": c[c.weat_significant].same_sign.mean()}), include_groups=False)
    agree.index = [name[n] for n in agree.index]
    OUT.log("Agreement with WEAT (part 3), pair-decade by pair-decade:", agree.round(3).to_string())

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.6), facecolor=SURFACE, gridspec_kw={"width_ratios": [1.2, 1]})
    style(left, ticks=None)
    left.axvline(0, color=INK_SOFT, lw=0.8, zorder=1)
    big = compare[compare.n == "all"]
    for flag, face in ((True, COLOUR), (False, SURFACE)):
        sub = big[big.weat_significant == flag]
        left.plot(sub.tone_difference, sub.weat_d, ls="none", marker=MARKER, ms=6, mfc=face, mec=COLOUR, mew=1.1,
                  alpha=0.85, zorder=3)
    left.set_xlabel(f"SemAxis tone(a) − tone(b), largest axis ({name['all']} per pole)", fontsize=8, color=INK_SOFT)
    left.set_ylabel("WEAT d (part 3)", fontsize=8, color=INK_SOFT)
    left.set_title(f"Each pair in each decade (filled: WEAT p < {ALPHA})", fontsize=10, color=INK)
    style(right, ticks=None)
    right.plot(x, agree["spearman"], color=COLOUR, lw=2, marker=MARKER, ms=6, zorder=3, label="Spearman ρ")
    right.plot(x, agree[f"same_sign_where_p < {ALPHA}"], color=COLOUR, lw=1.4, ls="--", marker=MARKER, ms=6,
               mfc=SURFACE, zorder=3, label=f"same sign where WEAT p < {ALPHA}")
    right.set_xticks(x, [name[n] for n in N_SIZES], rotation=45)
    right.set_ylim(0, 1)
    right.set_xlabel("words per pole", fontsize=8, color=INK_SOFT)
    right.set_title("Agreement with WEAT by axis size", fontsize=10, color=INK)
    right.legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Does the SemAxis agree with WEAT? ENGALL, no shared words", fontsize=11, color=INK)
    fig.tight_layout()
    OUT.save(P, "agreement_with_weat", compare, fig)


# ==================================================================================================
# Part 5: the anachronism filter (pleasantness drift)
# ==================================================================================================

def part5_drift(data: Data):
    OUT.log("", "=" * 100, "PART 5. Drift: rated words whose pleasantness has changed since the 1850s", "=" * 100)
    P = "5_drift"
    reference = DECADES[-1]  # the 1990s: the decade nearest the 2013 ratings
    implied, drift = {}, {}
    tables = []
    for c in CORPORA:
        pool = data.pools[c]
        rated = np.array([data.warriner[w] for w in pool])
        implied[c] = pd.DataFrame({d: implied_ratings(data.pool_matrix[c, d], rated, NEIGHBOURS) for d in DECADES},
                                  index=pool)
        drift[c] = implied[c].drop(columns=reference).sub(implied[c][reference], axis=0).abs().max(axis=1)
        tables.append(implied[c].add_prefix("implied_").assign(corpus=c, warriner=rated, drift=drift[c],
                                                               kept=drift[c] <= CUTOFF)
                      .rename_axis("word").reset_index())
        kept_n = int((drift[c] <= CUTOFF).sum())
        OUT.log(f"{NAMES[c]}: {kept_n:,} of {len(pool):,} words kept ({kept_n / len(pool):.0%}); median drift "
                f"{drift[c].median():.2f}; 1990s neighbours predict the 2013 rating at r = "
                f"{np.corrcoef(implied[c][reference], rated)[0, 1]:+.2f}")
        for w in MUST_FLAG[c] + MUST_KEEP[c]:
            if w not in drift[c]:
                OUT.log(f"  {w:10} not in the pool")
                continue
            flagged = drift[c][w] > CUTOFF
            ok = flagged if w in MUST_FLAG[c] else not flagged
            OUT.log(f"  {w:10} drift {drift[c][w]:.2f}: {'flagged' if flagged else 'kept'}"
                    f"{'' if ok else '  <-- NOT as fixed in advance'}")
    table = pd.concat(tables, ignore_index=True)
    table = table[["corpus", "word", "warriner", "drift", "kept"] + [f"implied_{d}" for d in DECADES]]
    OUT.save(P, "valence_drift", table)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), facecolor=SURFACE)
    for ax, c in zip(axes, CORPORA):
        style(ax, ticks=None, zero=False)
        ax.hist(drift[c], bins=np.arange(0, drift[c].max() + 0.1, 0.1), color=CORPUS_STYLE[c][0], alpha=0.8, zorder=2)
        ax.axvline(CUTOFF, color=INK, lw=1.2, ls="--", zorder=3)
        top = ax.get_ylim()[1]
        ax.text(CUTOFF + 0.03, top * 0.95, f"cutoff {CUTOFF} point:\n{(drift[c] > CUTOFF).mean():.0%} dropped",
                fontsize=8, color=INK, va="top")
        for i, w in enumerate(w for w in MUST_FLAG[c] + MUST_KEEP[c] if w in drift[c]):
            ax.annotate(w, (drift[c][w], 0), xytext=(drift[c][w], top * (0.55 - 0.1 * i)), fontsize=8, color=INK,
                        ha="center", arrowprops={"arrowstyle": "-", "color": INK_SOFT, "lw": 0.8})
        ax.set_xlabel("drift: largest gap between a decade's implied rating and the 1990s' (rating points)",
                      fontsize=8, color=INK_SOFT)
        ax.set_ylabel("rated words", fontsize=8, color=INK_SOFT)
        ax.set_title(f"{NAMES[c]}: {len(drift[c]):,} rated words", fontsize=10, color=INK)
    fig.suptitle("How far each word's pleasantness drifts from the 1990s, judged by its neighbours", fontsize=11,
                 color=INK)
    fig.tight_layout()
    OUT.save(P, "drift", fig=fig)

    check_words = list(dict.fromkeys(MUST_FLAG["engall"] + MUST_KEEP["engall"]))
    fig, axes = plt.subplots(1, len(check_words), figsize=(15, 3.6), facecolor=SURFACE, sharey=True)
    rows = []
    for ax, w in zip(axes, check_words):
        style(ax, ticks=DECADES[::2], zero=False)
        for c in CORPORA:
            if w in implied[c].index:
                ax.plot(DECADES, implied[c].loc[w, DECADES], color=CORPUS_STYLE[c][0], marker=CORPUS_STYLE[c][1],
                        ms=4, lw=1.4, zorder=3)
                rows += [{"corpus": c, "word": w, "decade": d, "implied": implied[c].at[w, d]} for d in DECADES]
        ax.axhline(data.warriner[w], color=INK, lw=1, ls="--", zorder=2)
        ax.set_title(f"{w} (2013 rating {data.warriner[w]:.2f})", fontsize=10, color=INK)
    axes[0].set_ylabel(f"rating implied by its {NEIGHBOURS}\nnearest rated words", fontsize=8, color=INK_SOFT)
    fig.legend(handles=[*(Line2D([], [], color=CORPUS_STYLE[c][0], marker=CORPUS_STYLE[c][1], ms=4, lw=1.4,
                                 label=NAMES[c]) for c in CORPORA),
                        Line2D([], [], color=INK, lw=1, ls="--", label="2013 rating")],
               loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle("What each decade's neighbours say about the words fixed in advance", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    OUT.save(P, "check_words", pd.DataFrame(rows), fig)

    # the filtered ENGALL pools, one per cutoff; and the shared pool (kept in both corpora)
    pools = {cut: [w for w in data.pools["engall"] if cut is None or drift["engall"][w] <= cut] for cut in CUTOFFS}
    unfixed, fixed = pools[None], pools[CUTOFF]
    for pole, words in (("pleasant", unfixed[:N]), ("unpleasant", unfixed[-N:][::-1])):
        gone = [w for w in words if drift["engall"][w] > CUTOFF]
        OUT.log(f"{pole} pole of the unfiltered {N:,}-word axis: {len(gone)} of {N:,} words dropped; most extreme: "
                + ", ".join(gone[:12]))
    in_coha = {w for w in data.pools["coha"] if drift["coha"][w] <= CUTOFF}
    shared_pool = [w for w in fixed if w in in_coha]
    OUT.log(f"shared pool: {len(shared_pool):,} words usable and stable in both corpora")

    # axis quality: how well each axis ranks stable words it was not built from
    on_axes = {w for pool in pools.values() for w in pool[:N] + pool[-N:]}
    judges = [w for w in pools[min(c for c in CUTOFFS if c is not None)] if w not in on_axes]
    judge_rows = [data.pool_rows["engall"][w] for w in judges]
    judge_ratings = np.array([data.warriner[w] for w in judges])
    quality = []
    for cut, pool in pools.items():
        for d in DECADES:
            p, q = data.poles("engall", d, pool, N)
            axis = p.mean(axis=0) - q.mean(axis=0)
            proj = data.pool_matrix["engall", d][judge_rows].astype(np.float64) @ (axis / np.linalg.norm(axis))
            quality.append({"cutoff": "no filter" if cut is None else f"{cut} point", "decade": d,
                            "rho": spearman(proj, judge_ratings)})
    quality = pd.DataFrame(quality)
    q = quality.pivot(index="decade", columns="cutoff", values="rho")
    OUT.log(f"Axis quality (Spearman rho of {len(judges):,} stable judge words' position against rating):",
            q[["no filter", f"{CUTOFF} point"]].round(3).T.to_string())
    fig, ax = plt.subplots(figsize=(9, 4), facecolor=SURFACE)
    style(ax, zero=False)
    ax.plot(DECADES, q[f"{CUTOFF} point"], color=COLOUR, marker=MARKER, ms=6, lw=1.8, zorder=3,
            label=f"filtered: drift ≤ {CUTOFF} point")
    ax.plot(DECADES, q["no filter"], color=INK_SOFT, marker="o", ms=5, lw=1.2, ls="--", mfc=SURFACE, zorder=2,
            label="unfiltered")
    ax.set_ylabel("axis quality: Spearman ρ between\njudged words' position and rating", fontsize=8, color=INK_SOFT)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title(f"How well each decade's {N:,}-word axis ranks {len(judges):,} stable words it was not built from, "
                 "ENGALL", fontsize=10, color=INK)
    fig.tight_layout()
    OUT.save(P, "axis_quality", quality, fig)

    # each group's tone on the filtered and unfiltered axis
    def tones(pool):
        rows_ = []
        for d in DECADES:
            gv = data.gvecs("engall", d)
            p, q_ = data.poles("engall", d, pool, N)
            s, lo, hi = semaxis_scores(p, q_, np.stack([gv[g].vec for g in gv]), cell_seed("political_semaxis", N, d))
            rows_ += [{"decade": d, "group": g, "tone": a, "ci_low": b, "ci_high": e}
                      for g, a, b, e in zip(gv, s, lo, hi)]
        return pd.DataFrame(rows_)

    both = tones(fixed).merge(tones(unfixed), on=["decade", "group"], suffixes=("_fixed", "_unfixed"))
    both["change"] = both.tone_fixed - both.tone_unfixed
    inside = ((both.tone_unfixed >= both.ci_low_fixed) & (both.tone_unfixed <= both.ci_high_fixed)).sum()
    OUT.log(f"The filter moves group tones by {both.change.abs().mean():.4f} on average; the unfiltered tone lies "
            f"inside the filtered interval in {inside} of {len(both)} group-decades")
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), facecolor=SURFACE, sharex=True)
    for ax, g in zip(axes.flat, ORDER):
        style(ax)
        part_ = both[both.group == g]
        ax.plot(DECADES, series(part_, "tone_unfixed"), color=INK_SOFT, lw=1, ls="--", zorder=2)
        band(ax, series(part_, "tone_fixed"), series(part_, "ci_low_fixed"), series(part_, "ci_high_fixed"), COLOUR,
             0.18)
        ax.plot(DECADES, series(part_, "tone_fixed"), color=COLOUR, marker=MARKER, ms=6, lw=1.6, zorder=3)
        ax.set_title(g, fontsize=10, color=INK)
        ax.set_ylabel("tone (SemAxis score)\n(above 0: nearer pleasant)", fontsize=8, color=INK_SOFT)
    fig.legend(handles=[Line2D([], [], color=COLOUR, marker=MARKER, ms=6, lw=1.6,
                               label=f"filtered axis (drift ≤ {CUTOFF} point)"),
                        Line2D([], [], color=INK_SOFT, lw=1, ls="--", label="unfiltered axis")],
               loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.suptitle(f"Each group's tone on the filtered and unfiltered {N:,}-word axis, ENGALL; band = {CI_LEVEL:.0%} "
                 "interval", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    OUT.save(P, "tone_filtered_vs_unfiltered", both, fig)
    return {"implied": implied, "drift": drift, "pools": pools, "shared_pool": shared_pool, "quality": quality}


# ==================================================================================================
# Part 6: pairwise tone on the 1,500-word axis
# ==================================================================================================

def tone_differences(data, corpus, words, n, pairs, key, variant=PRIMARY):
    """tone(a) - tone(b) per pair and decade on the axis of ``words``' n highest- and n lowest-rated words,
    with the difference's 95% interval. The same seed per decade for every variant and word list, so a
    difference between two runs comes from the labels or the words alone."""
    rows = []
    for d in DECADES:
        gv = data.gvecs(corpus, d, variant)
        index = {g: i for i, g in enumerate(gv)}
        todo = [(a, b) for a, b in pairs if a in index and b in index]  # otherwise a missing row
        if not todo:
            continue
        p, q = data.poles(corpus, d, words, n)
        diff, lo, hi = semaxis_differences(p, q, np.stack([gv[g].vec for g in gv]),
                                           [(index[a], index[b]) for a, b in todo], cell_seed(*key, d))
        rows += [{"corpus": corpus, "variant": variant, "pair": f"{a} vs {b}", "a": a, "b": b, "decade": d,
                  "difference": x, "ci_low": l_, "ci_high": h_, "labels_a": "+".join(gv[a].labels),
                  "labels_b": "+".join(gv[b].labels)} for (a, b), x, l_, h_ in zip(todo, diff, lo, hi)]
    out = pd.DataFrame(rows)
    out["clear"] = (out.ci_low > 0) | (out.ci_high < 0)
    return out


def part6_pairwise_tone(data: Data, wt: pd.DataFrame, drift_result: dict):
    OUT.log("", "=" * 100, f"PART 6. Pairwise tone on the {N:,}-word-a-pole axis, ENGALL", "=" * 100)
    P = "6_pairwise_tone"
    key = ("political_semaxis", N)
    pools, quality = drift_result["pools"], drift_result["quality"]
    runs = {}
    for cut in CUTOFFS:  # every cutoff with every label variant: the main result is the 1.0-point run
        var = pd.concat([tone_differences(data, "engall", pools[cut], N, PAIRS if v == PRIMARY else
                                          [(a, b) for a, b in PAIRS if a in VARIANTS[v] or b in VARIANTS[v]], key, v)
                         for v in VARIANTS], ignore_index=True)
        runs[cut] = var
    var, var_unfixed = runs[CUTOFF], runs[None]
    diffs = var[var.variant == PRIMARY].drop(columns="variant").reset_index(drop=True)
    diffs_unfixed = var_unfixed[var_unfixed.variant == PRIMARY].drop(columns="variant").reset_index(drop=True)
    OUT.save(P, "tone_difference_all_pairs", diffs)
    OUT.save(P, "tone_difference_all_pairs_unfiltered", diffs_unfixed)

    n_clear, n_up, rest = expected_split(diffs, "difference", "clear")
    OUT.log(f"{len(diffs)} pair-decades; {int(diffs.clear.sum())} clear (95% interval excludes 0)",
            f"The split: {n_up} of {n_clear} clear across-side differences favour socialist/democrat/republican; "
            "exceptions: " + ", ".join(f"{r.pair} {r.decade}" for r in rest.itertuples()))
    summary = [{"pair": f"{a} vs {b}", "decades": len(p_ := pair_rows(diffs, a, b)),
                "mean difference": f"{p_.difference.mean():+.3f}",
                "clear, a pleasanter": int((p_.clear & (p_.difference > 0)).sum()),
                "clear, b pleasanter": int((p_.clear & (p_.difference < 0)).sum())} for a, b in PAIRS]
    OUT.log(pd.DataFrame(summary).to_string(index=False))
    cmp = diffs.merge(diffs_unfixed, on=["pair", "decade"], suffixes=("", "_unfixed"))
    flips = cmp[np.sign(cmp.difference) != np.sign(cmp.difference_unfixed)]
    OUT.log(f"Against the unfiltered axis: {len(flips)} of {len(cmp)} change sign ("
            + ", ".join(f"{r.pair} {r.decade}: {r.difference_unfixed:+.3f} -> {r.difference:+.3f}"
                        for r in flips.itertuples()) + f"); clear on both {int((cmp.clear & cmp.clear_unfixed).sum())}")
    w = diffs.merge(wt[["pair", "decade", "d", "significant"]], on=["pair", "decade"])
    same = np.sign(w.difference) == np.sign(w.d)
    OUT.log(f"Against WEAT (part 3): Spearman rho {spearman(w.difference, w.d):+.3f}; same sign {int(same.sum())} "
            f"of {len(w)}; where WEAT p < {ALPHA}: {int(same[w.significant].sum())} of {int(w.significant.sum())}")

    yl = "tone({a}) − tone(b)\n(above 0: {a} nearer pleasant)"
    plot_headline(diffs, "difference", yl, f"Tone difference between two groups on the filtered {N:,}-word axis, "
                  f"ENGALL; band = {CI_LEVEL:.0%} interval", P, "tone_difference_headline", marked="clear",
                  marked_label=f"clear: the {CI_LEVEL:.0%} interval excludes 0", reference=diffs_unfixed,
                  reference_label="unfiltered axis")
    plot_heatmap(diffs, "difference", "{:+.3f}", f"Tone difference between every pair of groups on the filtered "
                 f"{N:,}-word axis, ENGALL", "tone(a) − tone(b). Above 0 (teal): the first-named group nearer "
                 "pleasant.\nBelow 0 (brown): the second. * clear. Hatched: no value.", P, "tone_difference_heatmap",
                 starred="clear")

    # label variants on the main axis
    checks = variant_checks(var, "difference")
    held = held_up(var, "difference", "clear")
    OUT.save(P, "clear_results_held", held)
    OUT.log(f"Label variants: {int((checks.verdict == 'reproduces').sum())} of {len(checks)} comparisons reproduce",
            f"The {len(held)} clear original-label differences, against every variant that changes their pair:",
            held_summary(held, "clear").to_string())
    plot_variants(var, "difference", yl, f"Tone difference on the filtered {N:,}-word axis, ENGALL: original labels "
                  "and every variant", P, "label_variants")
    plot_agreement(checks, f"Tone difference on the filtered {N:,}-word axis: does each label variant agree with the "
                   "original labels?", P, "label_agreement")

    # how much the results depend on the drift cutoff
    rows = []
    for cut in CUTOFFS:
        v_ = runs[cut]
        d_ = v_[v_.variant == PRIMARY]
        nc, nu, _ = expected_split(d_, "difference", "clear")
        h_ = held_up(v_, "difference", "clear")
        across = h_[h_.comparison == "across the sides"]
        w_ = d_.merge(wt[["pair", "decade", "d"]], on=["pair", "decade"])
        label = "no filter" if cut is None else f"{cut} point"
        rows.append({"cutoff": label, "words kept": len(pools[cut]), "clear across-side": nc,
                     "share with the expected side pleasanter": nu / nc,
                     "rho with WEAT d": spearman(w_.difference, w_.d),
                     "variants reproducing": int((variant_checks(v_, "difference").verdict == "reproduces").sum()),
                     "across-side, clear under every variant": int((across["same sign, clear"] == across.variants).sum()),
                     "median axis quality before 1900":
                         quality[(quality.cutoff == label) & (quality.decade < 1900)].rho.median()})
    sens = pd.DataFrame(rows)
    OUT.log("How much the results depend on the drift cutoff:", sens.round(3).to_string(index=False))
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), facecolor=SURFACE)
    x = list(range(len(CUTOFFS)))
    for ax, (col, title, fmt) in zip(axes, [
            ("share with the expected side pleasanter", "Clear across-side results\nwith the expected side", "{:.1%}"),
            ("rho with WEAT d", "Spearman ρ with WEAT's d", "{:+.3f}"),
            ("across-side, clear under every variant", "Across-side results clear\nunder every label variant",
             "{:.0f}"),
            ("median axis quality before 1900", "Median axis quality\nbefore 1900", "{:.3f}")]):
        style(ax, ticks=None, zero=False)
        ax.plot(x, sens[col], color=COLOUR, marker=MARKER, ms=7, lw=1.8, zorder=3)
        for xi, v in zip(x, sens[col]):
            ax.annotate(fmt.format(v), (xi, v), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8,
                        color=INK)
        lo, hi = sens[col].min(), sens[col].max()
        if col.startswith("across"):
            ax.set_ylim(0, hi * 1.2)  # a count: from zero
        else:
            ax.set_ylim(lo - (hi - lo) * 0.3, hi + (hi - lo) * 0.45)
        ax.plot([CUTOFFS.index(CUTOFF)], [sens[col].iloc[CUTOFFS.index(CUTOFF)]], ls="none", marker=MARKER, ms=12,
                mfc="none", mec=INK, mew=1.4, zorder=4)
        ax.set_xticks(x, sens.cutoff, rotation=30)
        ax.set_xlim(-0.5, len(x) - 0.5)
        ax.set_xlabel("drift cutoff (looser → stricter)", fontsize=8, color=INK_SOFT)
        ax.set_title(title, fontsize=9, color=INK)
    fig.suptitle(f"How much the results depend on the drift cutoff, ENGALL, {N:,} words a pole (ringed: the "
                 f"{CUTOFF}-point cutoff used)", fontsize=11, color=INK)
    fig.tight_layout()
    OUT.save(P, "cutoff_sensitivity", sens, fig)
    return diffs


# ==================================================================================================
# Part 7: ENGALL against COHA, on poles balanced the same way
# ==================================================================================================

def part7_collections(data: Data, drift_result: dict, diffs_engall: pd.DataFrame, wt: pd.DataFrame):
    OUT.log("", "=" * 100, "PART 7. ENGALL against COHA, each on poles balanced the same way", "=" * 100)
    P = "7_collections"
    implied, drift, pools = drift_result["implied"], drift_result["drift"], drift_result["pools"]
    kept = {c: [w for w in data.pools[c] if drift[c][w] <= CUTOFF] for c in CORPORA}
    shared_pool = drift_result["shared_pool"]
    n_shared = len(shared_pool) // 2

    # rule 1: thin each collection's kept words to one mean; rule 2: each pole takes a share of them
    balanced, n_pole = {}, {}
    for c in CORPORA:
        balanced[c] = [w for w, s in zip(kept[c], thin([data.warriner[w] for w in kept[c]], TARGET_MEAN)) if s]
        reached = np.mean([data.warriner[w] for w in balanced[c]])
        assert abs(reached - TARGET_MEAN) <= MEAN_TOL, f"{c}: thinning reaches a mean of {reached:.3f}"
        n_pole[c] = min(round(POLE_SHARE * len(balanced[c])), len(balanced[c]) // 2)

    axes_compared = [("ENGALL, unfiltered", pools[None], N, None), ("ENGALL, filtered", kept["engall"], N, None),
                     ("shared pool, both corpora", shared_pool, n_shared, None),
                     *[(f"{NAMES[c]}, balanced", balanced[c], n_pole[c], len(kept[c]) - len(balanced[c]))
                       for c in CORPORA]]
    below, above, dist = f"below {MIDPOINT:g}", f"above {MIDPOINT:g}", f"mean distance from {MIDPOINT:g}"
    rows = []
    for name, words, n, dropped in axes_compared:
        r = np.array([data.warriner[w] for w in words])
        pl, un = r[:n], r[-n:]
        rows.append({"axis": name, "words": len(r), "dropped to reach the mean": dropped, "mean": r.mean(),
                     below: (r < MIDPOINT).mean(), above: (r > MIDPOINT).mean(), "words a pole": n,
                     "pleasant pole": f"{pl.min():.2f}-{pl.max():.2f}", f"pleasant: {dist}": (pl - MIDPOINT).mean(),
                     "unpleasant pole": f"{un.min():.2f}-{un.max():.2f}", f"unpleasant: {dist}": (MIDPOINT - un).mean(),
                     f"unpleasant: words {above}": int((un > MIDPOINT).sum()),
                     "midpoint of the two poles": (pl.mean() + un.mean()) / 2})
    balance = pd.DataFrame(rows)
    OUT.save(P, "axis_balance_summary", balance)
    OUT.log("The words behind each axis, and the poles taken from them:",
            balance.round(3).set_index("axis").T.to_string())
    on_axis = {c: set(balanced[c][:n_pole[c]] + balanced[c][-n_pole[c]:]) for c in CORPORA}
    OUT.log(f"balanced axis words: ENGALL {len(on_axis['engall']):,}, COHA {len(on_axis['coha']):,}; "
            f"{len(on_axis['engall'] & on_axis['coha']):,} on both")

    # the company each pole keeps, decade by decade (implied rating minus neutral)
    company = pd.DataFrame([{"corpus": c, "words": name, "decade": d, "gap": implied[c].loc[words, d].mean() - MIDPOINT}
                            for c in CORPORA
                            for name, words in (("pleasant pole", balanced[c][:n_pole[c]]),
                                                ("unpleasant pole", balanced[c][-n_pole[c]:]),
                                                ("all rated words", data.pools[c]))
                            for d in DECADES])
    OUT.log(f"Mean implied rating minus {MIDPOINT:g}, by {ERA_SPAN}-year era (above 0: pleasant company):",
            company.assign(era=company.decade.map(ERA_OF)).pivot_table(index=["corpus", "words"], columns="era",
                                                                         values="gap").round(3).to_string())

    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 5), facecolor=SURFACE, gridspec_kw={"width_ratios": [1.15, 1]})
    style(left, ticks=None, zero=False)
    left.axhline(MIDPOINT, color=INK, lw=0.9, zorder=1)
    left.text(99, MIDPOINT - 0.08, f"neutral ({MIDPOINT:g})", fontsize=8, color=INK, va="top", ha="right")
    left.axhline(TARGET_MEAN, color=INK, lw=0.9, ls="--", zorder=1)
    left.text(1, TARGET_MEAN + 0.08, f"target mean ({TARGET_MEAN:g})", fontsize=8, color=INK, va="bottom")
    plotted = [("all Warriner words", sorted(data.warriner, key=lambda w: (-data.warriner[w], w)), None, "#aeb2b9", 3.2),
               *[(NAMES[c], balanced[c], n_pole[c], CORPUS_STYLE[c][0], 5.5 - 3 * i) for i, c in enumerate(CORPORA)]]
    keys, words_rows = [], []
    for name, words, n, colour, pole_lw in plotted:
        r = np.array([data.warriner[w] for w in words])[::-1]  # most unpleasant first
        x = (np.arange(len(r)) + 0.5) / len(r) * 100
        roles = np.full(len(r), "middle", dtype=object)
        left.plot(x, r, color=colour, lw=1, zorder=2)
        if n is not None:
            roles[:n], roles[-n:] = "unpleasant pole", "pleasant pole"
            for sl in (slice(0, n), slice(len(r) - n, len(r))):
                left.plot(x[sl], r[sl], color=colour, lw=pole_lw, solid_capstyle="butt", zorder=3)
            for i in (n - 1, len(r) - n):
                left.plot([x[i]], [r[i]], ls="none", marker="|", ms=16, mew=2.2, color=colour, zorder=5)
        words_rows.append(pd.DataFrame({"pool": name, "word": list(words)[::-1], "rating": r, "position_pct": x,
                                        "role": roles}))
        keys.append(Line2D([], [], color=colour, lw=2, label=f"{name}: {len(r):,} words, mean {r.mean():.2f}, "
                                                             f"{(r < MIDPOINT).mean():.1%} unpleasant"))
    left.set_ylim(1, 9)
    left.set_xlim(0, 100)
    left.set_xlabel("most unpleasant (0%) to most pleasant (100%)", fontsize=8, color=INK_SOFT)
    left.set_ylabel("Warriner 2013 rating (1-9)", fontsize=8, color=INK_SOFT)
    left.set_title("Every rated word, most unpleasant to most pleasant (thick: pole words)", fontsize=10, color=INK)
    left.legend(handles=keys, loc="upper left", frameon=False, fontsize=8)
    style(right)
    for c in CORPORA:
        for name in ("pleasant pole", "unpleasant pole"):
            part_ = company[(company.corpus == c) & (company.words == name)]
            right.plot(part_.decade, part_.gap, color=CORPUS_STYLE[c][0], marker=CORPUS_STYLE[c][1], ms=6, lw=1.6,
                       zorder=3)
        part_ = company[(company.corpus == c) & (company.words == "all rated words")]
        right.plot(part_.decade, part_.gap, color=CORPUS_STYLE[c][0], lw=1.4, ls=":", zorder=2)
    lim = company.gap.abs().max() * 1.25
    right.set_ylim(-lim, lim)
    right.set_ylabel(f"mean implied rating − {MIDPOINT:g}\n(above 0: pleasant company)", fontsize=8, color=INK_SOFT)
    right.set_title("How pleasant each pole's company is (dotted: all rated words)", fontsize=10, color=INK)
    right.legend(handles=[Line2D([], [], color=CORPUS_STYLE[c][0], marker=CORPUS_STYLE[c][1], ms=6, lw=1.6,
                                 label=f"{NAMES[c]} ({n_pole[c]:,} words a pole)") for c in CORPORA],
                 loc="lower right", frameon=False, fontsize=9)
    fig.suptitle(f"Balanced poles: both collections thinned to a mean of {TARGET_MEAN:g}, {POLE_SHARE:.1%} of the "
                 "words at each pole", fontsize=11, color=INK)
    fig.tight_layout()
    OUT.save(P, "axis_balance", pd.concat(words_rows, ignore_index=True), fig)
    OUT.save(P, "axis_balance_by_decade", company)

    # both corpora: first on one shared word list (the earlier side check), then each on its balanced axis
    before = pd.concat([tone_differences(data, c, shared_pool, n_shared, HEADLINE,
                                         ("political_anachronism_shared", c, n_shared)) for c in CORPORA],
                       ignore_index=True)
    diffs = pd.concat([tone_differences(data, c, balanced[c], n_pole[c], PAIRS, ("political_anachronism_fix2", c))
                       for c in CORPORA], ignore_index=True)
    OUT.save(P, "tone_difference_all_pairs_balanced", diffs)
    OUT.save(P, "tone_difference_headline_shared_pool", before)
    for c in CORPORA:
        part_ = diffs[diffs.corpus == c]
        nc, nu, rest = expected_split(part_, "difference", "clear")
        OUT.log(f"{NAMES[c]}, balanced ({n_pole[c]:,} words a pole): {int(part_.clear.sum())} of {len(part_)} clear; "
                f"the split holds in {nu} of {nc} clear across-side results; exceptions: "
                + ", ".join(f"{r.pair} {r.decade}" for r in rest.itertuples()))
    comp_before, comp_after = corpus_comparison(before, "difference"), corpus_comparison(diffs, "difference", PAIRS)
    OUT.log("ENGALL against COHA, headline pairs: on one shared word list (before) and on balanced axes (after):",
            comp_before[["pair", "shared decades", "same sign", "r"]].merge(
                comp_after[["pair", "same sign", "r"]], on="pair", suffixes=(", before", ", balanced"))
            .to_string(index=False),
            "ENGALL against COHA on the balanced axes, every pair:",
            comp_after.drop(columns=["ENGALL trend/century", "COHA trend/century"]).to_string(index=False))
    e, c_ = (diffs[diffs.corpus == k] for k in CORPORA)
    paired = e.merge(c_, on=["pair", "decade"], suffixes=("_e", "_c"))
    OUT.log(f"all 15 pairs: {len(paired)} shared pair-decades; same sign in "
            f"{(np.sign(paired.difference_e) == np.sign(paired.difference_c)).mean():.0%}; Spearman rho "
            f"{spearman(paired.difference_e, paired.difference_c):+.2f}")
    cmp = e.merge(diffs_engall, on=["pair", "decade"], suffixes=("", "_before"))
    flips = cmp[np.sign(cmp.difference) != np.sign(cmp.difference_before)]
    OUT.log(f"ENGALL balanced against the filtered {N:,}-word axis (part 6): Spearman rho "
            f"{spearman(cmp.difference, cmp.difference_before):+.3f}; {len(flips)} of {len(cmp)} change sign, "
            f"{int((flips.clear | flips.clear_before).sum())} of them clear on either axis")
    plot_corpora(diffs[diffs.pair.isin([f"{a} vs {b}" for a, b in HEADLINE])], "difference",
                 "tone({a}) − tone(b)\n(above 0: {a} nearer pleasant)",
                 f"Tone difference, both collections, each on its balanced axis (mean {TARGET_MEAN:g}, {POLE_SHARE:.1%} "
                 f"a pole); band = {CI_LEVEL:.0%} interval", P, "coha_side_check", before=before,
                 before_label=f"one shared word list ({n_shared:,} a pole), in each collection's colour")

    # part 3's strong pairs, in both corpora on their balanced axes
    strong, _ = strong_pairs(wt)
    comp_strong = corpus_comparison(diffs, "difference", strong)
    OUT.log(f"Part 3's strong pairs (WEAT p < {ALPHA} in at least {STRONG_SHARE:.0%} of their decades), ENGALL "
            "against COHA on the balanced axes:",
            comp_strong[["pair", "shared decades", "same sign", "r", "ENGALL mean", "COHA mean"]].to_string(index=False))
    plot_corpora(diffs[diffs.pair.isin([f"{a} vs {b}" for a, b in strong])], "difference",
                 "tone({a}) − tone(b)\n(above 0: {a} nearer pleasant)",
                 f"Part 3's strong WEAT pairs: tone difference, both collections, each on its balanced axis (mean "
                 f"{TARGET_MEAN:g}, {POLE_SHARE:.1%} a pole); band = {CI_LEVEL:.0%} interval", P,
                 "coha_side_check_strong_pairs", pairs=strong)


# ==================================================================================================

def main():
    global OUT
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=Path, default=HERE / "data",
                    help="data folder holding raw/eng-all/, raw/coha-word/ and external/warriner.csv")
    ap.add_argument("--out", type=Path, default=HERE / "output", help="where tables, graphs and summary.txt go")
    args = ap.parse_args()
    raw, warriner = args.data / "raw", args.data / "external" / "warriner.csv"
    needed = [warriner]
    for folder in CORPORA.values():
        needed.append(raw / folder / "freqs.pkl")
        needed += [raw / folder / "sgns" / f"{d}-{kind}" for d in DECADES for kind in ("w.npy", "vocab.pkl")]
    missing = [p for p in needed if not p.is_file()]
    if missing:
        raise SystemExit("missing input files:\n  " + "\n  ".join(map(str, missing[:10]))
                         + ("\n  ..." if len(missing) > 10 else "") + "\nsee README.md for the data layout")
    OUT = Output(args.out)
    start = time.time()
    OUT.log(f"Political Parallax 1: reading {args.data.resolve()}")
    data = Data(raw, warriner)
    OUT.log(f"loaded {len(data.slices)} slices and {len(data.warriner):,} rated words in {time.time() - start:.0f}s; "
            f"rated pools: " + ", ".join(f"{NAMES[c]} {len(data.pools[c]):,}" for c in CORPORA))
    part1_replication(data)
    part2_occupations(data)
    wt = part3_weat(data)
    part4_axis_size(data, wt)
    drift_result = part5_drift(data)
    diffs = part6_pairwise_tone(data, wt, drift_result)
    part7_collections(data, drift_result, diffs, wt)
    OUT.log("", f"done in {(time.time() - start) / 60:.1f} min; outputs in {args.out}")


if __name__ == "__main__":
    main()
