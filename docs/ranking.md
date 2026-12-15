# Product ranking: TF-IDF + cosine similarity (proposal 3.6.4)

Code: `skiniq/recommender.py`. Tests: `tests/test_recommender.py`. Evaluation: `training/evaluate_ranking.py`.

## Method

The USCE describes the **user** (36 numeric features) while TF-IDF vectors describe **ingredients**, so the two
cannot be compared directly. Both are expressed in one vocabulary taken from the ingredient-function mapping table
(`docs/ingredients.md`):

| Side | Document | Example tokens |
|---|---|---|
| Product | For each active mapped ingredient: the ingredient, its functions, the concerns it addresses. Formulation-only ingredients (water, thickeners, preservatives, pH adjusters, emulsifiers, chelators) are left out. Each token is weighted by list position, `1 / (1 + position / 10)`, since earlier ingredients are usually at higher concentration. | `ing:Niacinamide`, `fn:brightening`, `concern:hyperpigmentation` |
| User (query) | Built from the USCE: each concern (scaled by its score) with the functions that address it; skin type needs; goals; sensitivity; weather (high UV, dry/cold air, humid/hot). | `concern:acne` ×0.9, `fn:acne_control`, `fn:uv_filter` |

1. `TfidfVectorizer` (scikit-learn; sublinear tf, smoothed idf) is fitted on all 1,676 product documents
   (83-term vocabulary).
2. The query is weighted with the same idf and L2-normalised; **cosine similarity** scores every product.
3. Products excluded by a knowledge-base rule (3.6.3) are removed.
4. `score = similarity + 0.5 × rule score`, ranked within each routine step (first cleanser, cleanser,
   exfoliator, toner, essence, serum/treatment, moisturizer, sunscreen, sheet mask, eye mask, wash-off mask,
   sleeping mask).
5. The shared tokens contributing most to each product's similarity are kept for the explanations (3.6.5).

**Design choices:** position decay (10), rule weight (0.5) and query term weights are heuristic.

## Sanity evaluation

There are no ground-truth "correct products" for a user. As an independent check, the dataset's `afterUse` tags
(from an external ingredient checker, **not used by the TF-IDF similarity**) serve as weak relevance labels: for
single-concern users, precision@k is the share of the top-k essences, serums and moisturizers carrying the matching tag;
the base rate is the share among all of them (a random pick). Only the similarity is evaluated, since the rules also
read these tags.

| Profile | Relevant tag(s) | Base rate | P@5 | P@10 | P@20 | Lift@10 |
|---|---|---:|---:|---:|---:|---:|
| acne | Acne Fighting | 43% | 80% | 80% | 85% | 1.86× |
| hyperpigmentation | Brightening, Dark Spots | 70% | 100% | 100% | 100% | 1.42× |
| redness | Redness Reducing | 65% | 40% | 50% | 45% | 0.76× |
| wrinkles | Anti-Aging | 54% | 40% | 60% | 65% | 1.12× |
| enlarged pores | Reduces Large Pores | 16% | 100% | 70% | 60% | 4.27× |
| blackheads | Reduces Large Pores | 16% | 100% | 90% | 75% | 5.49× |
| dry skin | Hydrating | 16% | 0% | 10% | 5% | 0.63× |
| oily skin | Good For Oily Skin | 54% | 100% | 100% | 100% | 1.84× |
| mean |  | 42% | 70% | 70% | 67% | 2.17× |

On average the top 10 products are relevant **70%** of the time against a
**42%** base rate (2.17× lift).

**Limitation (dry skin, wrinkles):** the "Hydrating" tag follows a few specific ingredients (e.g. sorbitol,
*Chondrus crispus* extract, ferments): only 137 of 902 products with hyaluronic acid carry it. The ranking picks
barrier creams with ceramides, humectants and emollients for dry skin, which fit the need but often lack the tag,
so precision for dry skin understates the ranking. The same applies, to a lesser degree, to "Anti-Aging". For redness, the top products are aloe soothing gels (aloe, allantoin, propolis, green tea),
which address redness but are rarely tagged "Redness Reducing", so redness also scores below the base rate. A user
study or expert rating of the top products would be a stronger evaluation (future work).
