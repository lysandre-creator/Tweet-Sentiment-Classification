# Tweet Sentiment Classification with BERT Embeddings

Small school project: classify tweets as **negative / neutral / positive**. The main goal was not
to build the best possible model, but to get hands-on practice comparing several standard
supervised and unsupervised ML techniques on the same features (embeddings, KNN, SVM, Naive Bayes,
Random Forest, MLP, K-Means, a small PyTorch classifier, and a zero-shot LLM as a fun extra).

Made by Lysandre RENAULT and Cyriac SALIGNAT, as part of an academic assignment.

## Idea

Each tweet is turned into a 768-dimensional vector using a pretrained, frozen `bert-base-uncased`
model (the `[CLS]` token embedding). These vectors are then used as input features for several
classic ML models, which are compared on a shared validation set.

Full pipeline: load data → clean text → BERT embeddings → PCA/K-Means (do the classes look
separable at all?) → train & compare classifiers → pick the best one → evaluate once on the test set.

## Results

Validation error rate for every model tried (lower is better):

| Model | Validation error rate |
|---|---|
| **Linear SVM** | **35.68%** |
| Logistic Regression | 35.76% |
| Linear classifier (PyTorch, on BERT embeddings) | 38.18% |
| MLP (best config) | 37.76% |
| Random Forest | 46.23% |
| KNN (best k) | 50.79% |
| Gaussian Naive Bayes | 62.74% |
| Flan-T5, zero-shot (100 samples) | 66.00% |

**Final model: Logistic Regression**, evaluated once on the test set → **34.47% error rate**
(≈66% accuracy). It's not the single lowest validation error (Linear SVM is marginally better,
by 0.08 points — basically noise), but it trains in seconds instead of minutes, so it was the more
sensible pick.

## What we take away from this

- With BERT embeddings, **linear models are enough** — Logistic Regression and a linear SVM both
  land around 35% error, ahead of Random Forest, KNN, and even a small neural net (MLP). More
  "powerful" models did not do better here.
- Test error (34.47%) is basically the same as validation error (35.76%), so we're not overfitting
  from tuning on the validation set.
- **Naive Bayes is clearly the worst model** (62.74% error) — expected, since it assumes features
  are independent and roughly Gaussian, which is not remotely true for BERT embeddings (768
  correlated dimensions). It's included mainly as a sanity-check baseline, not a serious contender.
- The zero-shot LLM (Flan-T5, no training at all) does *worse* than every trained model, including
  Naive Bayes. This isn't surprising — it's a general-purpose model with no exposure to this
  specific dataset — but it's a useful reference point for how much the supervised training
  actually buys us.
- PCA/K-Means (unsupervised, no labels used) don't recover the 3 sentiment classes cleanly — the
  classes overlap a lot in embedding space. This matches the ~35% error rate we get even with the
  best supervised models: this is a genuinely hard dataset (short, informal text), not just a
  weak-model problem.

## Known shortcuts (and why)

This was a class project with a limited time budget, run on Colab's free GPU tier. Here are the trade-offs made to fit this project within its constraints :

- **Logistic Regression capped at `max_iter=100`, no tuning of `C`.** On 768-dimensional embeddings
  and ~20k training tweets, letting it fully converge and sweeping `C` would have taken
  significantly longer for a gain we judged not worth the extra runtime.
- **SVM: linear kernel only, default `C`, no grid search.** A kernel SVM (RBF) is much slower to
  train at this scale (tens of minutes+ in our tests), so we stuck to `LinearSVC` to keep the
  notebook runnable end-to-end in reasonable time.
- **Random Forest: single fixed `n_estimators=100`, not swept.** Same reasoning — sweeping this
  properly (e.g. 100/200/500 trees) multiplies training time, and Random Forest was already
  clearly behind the linear models at 100 trees, so we didn't see the point of pushing further.
- **No k-fold cross-validation, single train/val split.** Cross-validation gives more reliable
  error estimates but multiplies every training run above by *k*. Also adds real code complexity
  (re-running every model in a loop, aggregating results) that felt out of scope for the time we had.
- **Flan-T5 zero-shot tested on 100 samples only**, not the full validation set. Generation is slow
  (one forward pass per tweet, no batching in our loop), and this was meant as a rough reference
  point, not the main result of the project.
- **BERT is used strictly as a frozen feature extractor**, never fine-tuned. Fine-tuning BERT
  end-to-end would very likely lower the error rate further, but it means backpropagating through
  the whole transformer instead of a small classifier — a different, heavier project than what we
  had time for here.

None of these would be acceptable in a rigorous research setting, but for the purpose of this
project (compare techniques, get a feel for the trade-offs) they were reasonable calls given the
constraints.

## How to run it

- Open `sentiment_analysis.ipynb` in Google Colab (GPU runtime recommended — the BERT embedding
  step is slow on CPU).
- Run all cells top to bottom.

## References

- Dataset: [Sentiment Analysis Dataset](https://www.kaggle.com/datasets/abhi8923shriv/sentiment-analysis-dataset) (Kaggle)
