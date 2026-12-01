# resolvr

**Entity resolution for messy business records.** Given a pile of listings from different
sources (`Sharma Traders Pvt. Ltd.`, `SHARMA TRADRES PRIVATE LIMITED`, `Sharma Traders & Co`),
resolvr works out which rows are the same real business and groups them.

Built after competing in the **Amazon ML Challenge 2026** (team Shadow Protocol, rank 456 of
9,555), whose task was large-scale business entity resolution. This is a clean, tested,
from-scratch version of the core ideas.

## Results

Train on one synthetic dataset, resolve a *different* one (no overlap), seeded and reproducible:

| Records | All possible pairs | Pairs actually scored | Precision | Recall | F1 | Time |
|--------:|-------------------:|----------------------:|----------:|-------:|---:|-----:|
| 6,198 | 19.2 M | 41 k (0.22%) | 0.990 | 0.973 | **0.981** | 1.5 s |
| 40,830 | 833.5 M | 642 k (0.08%) | 0.993 | 0.930 | **0.960** | 16.5 s |

Reproduce with `python -m resolvr demo --entities 3000` / `--entities 20000`.

## How it works

```
CSV ─► normalize ─► blocking ─► pair features ─► logistic regression ─► constrained union-find ─► entities
        (once per    (candidate    (8 similarity     (probability per       (most-confident first,
         record)      pairs only)   scores)           pair, tuned thresh)    no conflicting phones)
```

1. **Normalize** (`normalize.py`): lowercase, strip accents and punctuation, expand
   abbreviations (`pvt`→`private`, `rd`→`road`), drop legal boilerplate to get a *core name*
   (`Sharma Traders Pvt. Ltd.` → `sharma traders`), reduce phones to their last 10 digits.
2. **Blocking** (`blocking.py`): comparing every pair is O(n²), or 833 million pairs at 40k
   records. Each record gets cheap keys (core-name words, adjacent word pairs, a 4-letter
   prefix, sorted initials + city, phone). Only records sharing a key are compared. Oversized
   blocks (very common words) are skipped. This removes **99.9%** of the work.
3. **Features** (`features.py`): Jaro-Winkler and character-trigram similarity on the core name,
   token Jaccard on the full name, trigram on address, exact city/phone, plus "field missing"
   flags so the model can tell *different* from *unknown*.
4. **Matcher** (`matcher.py`): logistic regression with balanced class weights (non-matches
   outnumber matches about 10:1 even after blocking). The decision threshold is tuned for F1 on
   a held-out 25% of pairs. Saved as readable JSON, not pickle.
5. **Clustering** (`cluster.py`): union-find with path compression and union by size. Plain
   union-find chains A~B~C into one entity even if A≠C, so pairs are merged
   most-confident-first and a merge is refused if it would put two different phone numbers in
   one cluster. That constraint lifted precision from 0.937 to 0.990.

## Quick start

```bash
pip install -e ".[dev]"
python -m resolvr generate --entities 2000 --out data.csv     # labelled synthetic data
python -m resolvr train    --input data.csv --model model.json
python -m resolvr resolve  --input data.csv --model model.json --out clusters.csv
pytest --cov=resolvr                                          # 38 tests, 98% coverage
```

Input CSV columns: `record_id, name, address, city, phone, entity_id` (`entity_id` is optional
ground truth; when present, `resolve` also prints precision/recall/F1).

## Design decisions

| Decision | Why |
|---|---|
| Similarity functions written by hand | Small, testable, no heavy dependency; Jaro-Winkler is checked against Winkler's textbook value |
| Logistic regression, not a deep model | Eight dense features, needs to be explainable: `train` prints each feature's weight |
| JSON model file | Loading a pickle can execute code; JSON is safe, readable and versionable |
| Feature-set check on load | A model trained on old features fails loudly instead of silently scoring garbage |
| Frozen dataclasses everywhere | Records are never mutated mid-pipeline, so every stage is easy to test in isolation |
| Synthetic generator with hard negatives | 12% of entities copy another's name in a different city, so a name-only matcher scores badly |

## Known limits and next steps

- Recall drops at scale (0.97 → 0.93) because more blocks hit the size cap. Next: sorted-
  neighbourhood blocking or MinHash LSH on trigrams.
- Cannot-link uses phone only. GST/PAN numbers or websites would make it much stronger.
- Synthetic data is cleaner than reality; the next step is a labelled sample of real listings.

## Project layout

```
resolvr/
  normalize.py  similarity.py  prepared.py  blocking.py  features.py
  matcher.py    cluster.py     evaluate.py  pipeline.py  synth.py  __main__.py
tests/
  test_text.py  test_pipeline.py
```

MIT licensed.
