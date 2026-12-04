# AIML_labs

# AIML Labs (CS 240)

All the labs from my AI/ML course this semester: classical regression and classification written from scratch in NumPy, kernel methods, then neural networks in PyTorch (FFNN → CNN → RNN → Transformer), plus reinforcement learning and ensembles. Parts of this work are mentioned in my resume.

Each lab had an **in-lab** (timed, in the lab session) and an **out-lab** (take-home). Five out-labs were graded (**1, 2, 4, 7, 11**) and the rest were ungraded practice.

---

## Repository layout

```
AIML_labs/
├── Inlabs/
│   ├── lab0/    EDA with pandas
│   ├── lab1/    OLS, polynomial regression + CV
│   ├── lab2/    Ridge, CV, grid/random search
│   ├── lab3/    Least-squares classification, logistic regression
│   ├── lab4/    Importance-weighted OvR, spam filter, GDA
│   ├── lab5/    LDA warm-start, CART from scratch
│   ├── lab6/    SMO for SVM, SVM dual as a QP
│   ├── lab7/    SVM internals + kernels, FFNN
│   ├── lab8/    PyTorch tutorial (tensors → autograd → nn.Module)
│   ├── lab9/    1D CNN for motif detection
│   ├── lab10/   RNNs (bug-hunt, redesigns, attention)
│   └── lab11/   Transformers (bug-hunt, custom attention, block-recurrent)
└── Outlabs/
    ├── lab1_outlab/    Normalisation, ridge/lasso case studies
    ├── lab2_outlab/    Optimisation: GD, SGD, Kaczmarz, SVRG, Newton
    ├── lab3_outlab/    Instrument classification (multi-class)
    ├── lab4_outlab/    Large-scale generative classifiers (IS, NCE)
    ├── lab5_outlab/    Regression trees
    ├── lab6_outlab/    Weighted-RBF kernel ridge regression
    ├── lab10_outlab/   Tabular Q-learning (Frozen Lake)
    └── lab11_outlab/   Ensemble methods
```

Each problem statement is included as a PDF in its lab folder.

---

## In-labs

| Lab | Topic | What I built |
|-----|-------|--------------|
| 0 | Exploratory data analysis | Pandas cleaning (missing/invalid values), normalisation, histograms and scatter plots on a tree-survey dataset, and a data-driven test of which leaf part grows first. |
| 1 | Linear regression | Closed-form OLS with and without intercept, MSE / correlation / R², effect of extreme outliers, polynomial features with k-fold CV to pick the degree. NumPy only. |
| 2 | Ridge + hyperparameter tuning | Ridge from scratch with feature standardisation and an unpenalised bias, hand-written k-fold CV, grid search vs random search for λ. |
| 3 | Classification via regression | Least-squares classification by gradient descent (no closed form) and logistic regression with its loss and gradient, compared on convergence. Also covers the thyroid class-imbalance analysis (confusion matrix, ROC/AUC, thresholds, class weights, SMOTE). |
| 4 | Prior shift, Naive Bayes, GDA | Importance-weighted one-vs-rest logistic regression with precision/recall/F1, a Bayesian SMS spam filter (Laplace / m-estimate smoothing, log-space combination), LDA vs QDA on Landsat satellite data. |
| 5 | Generative ↔ discriminative, trees | LDA closed form used to warm-start logistic regression, and a CART classifier from scratch (Gini impurity, O(N) sorted threshold search, recursion) visualised on Moons and Circles. |
| 6 | SVM optimisation | SMO from scratch (KKT checks, L/H bounds, η, error cache, second-multiplier heuristic) and the SVM dual solved as a QP with `cvxopt`. |
| 7 | SVM internals + FFNN | `violates_kkt`, decision function, bias from free support vectors; linear, polynomial, RBF and normalised-RBF kernels; a learnable feature-weighted kernel trained with a contrastive hinge loss; and a modular FFNN with backprop in NumPy. |
| 8 | PyTorch tutorial | NumPy→PyTorch tensor fluency, autograd, raw training loops, `nn.Module`, polynomial logistic regression, and a graded exoplanet classifier (standardise → logits → `BCEWithLogitsLoss`). |
| 9 | 1D CNNs | Manual 1D cross-correlation, input-batch prep, `ShallowCNN1D`, `BetterCNN1D` (BatchNorm + global average pooling), and a training loop with validation tracking for motif detection. |
| 10 | RNNs | Fixing a buggy RNN, redesigning RNNs for specific tasks (e.g. `y = 2x + K`, windowed sums), and an encoder–decoder RNN with additive attention. |
| 11 | Transformers | Fixing a buggy Transformer, custom attention (right-to-left, windowed, one-hot, symmetric), and a block-recurrent Transformer (RNN block summaries → Transformer → context injection). |

## Out-labs

| Lab | Graded? | Topic | What I built |
|-----|---------|-------|--------------|
| 1 | ✅ | Regularisation and normalisation | Ridge and lasso regularisation paths on raw vs standardised air-quality data, outlier handling (removal vs robust scaling), and diagnostic case studies on housing, gene and sensor datasets. |
| 2 | ✅ | Optimisation | Exact pseudoinverse solve vs gradient descent, then iterative least-squares solvers, including an SVRG-style coordinate method with importance sampling (randomised Kaczmarz flavour). Analysed through condition number and stable rank. |
| 3 | – | Multi-class classification | One-vs-rest, one-vs-one and softmax regression on audio features extracted from instrument recordings. |
| 4 | ✅ | Large-scale generative classifiers | Softmax generative classifier, importance-sampling estimate of the normaliser, and Noise Contrastive Estimation, with custom samplers and per-class metrics. |
| 5 | – | Regression trees | Regression CART from scratch (MSE impurity), R²/RMSE, hyperparameter sweeps on Ames and Boston housing. |
| 6 | – | Kernel ridge regression | Weighted RBF kernel with the feature weights learned by gradient descent on validation loss, with the gradient derived by hand. |
| 10 | – | Q-learning | Tabular Q-learning on a slippery 5×5 Frozen Lake: ε-greedy with decay, α = 0.1, γ = 0.99, ε decayed by 0.99995 per episode over 30k episodes, greedy policy extraction. |
| 11 | ✅ | Ensemble methods | Gradient boosting with Huber loss, KNORA-U dynamic ensemble selection (with bootstrapping for duplicate architectures), and a fusion task meant to beat both baselines. |

> The out-labs for labs 7 (Mixture of Experts), 8 (CNNs) and 9 (RNN/Transformer prefix-sum) aren't in this repo.

---

## What I learned

- **Generalisation:** training error always falls with model complexity. Held-out and CV error are what matter, and preprocessing must be fit inside each fold to avoid leakage.
- **Regularisation:** ridge shrinks smoothly, while lasso selects features. Both are scale-sensitive, so standardise first. Raw-scale lasso can make large-unit features look more important than they are.
- **Optimisation:** convergence is governed by conditioning (κ, stable rank). The best algorithm depends on the data and the compute budget, and wall-clock time can matter more than iteration count.
- **Classification:** squared loss fits classification poorly and logistic loss fits it well. Accuracy hides minority-class failure, so confusion matrices, ROC and thresholds matter. Importance weights correct for prior shift.
- **Generative vs discriminative:** LDA/QDA/Naive Bayes are data-efficient but biased, logistic regression is more robust, and LDA initialisation combines the two. QDA overtakes LDA only with enough data.
- **Trees:** greedy CART gives axis-aligned "staircase" boundaries, overfits with depth, and is high-variance. A sorted scan makes split search O(N).
- **SVMs and kernels:** the dual view gives sparsity (support vectors). SMO shows how a QP can be solved two variables at a time, and kernels can be learned instead of fixed.
- **Neural nets:** backprop is the chain rule with a good delta. Autograd removes hand-derived gradients. BatchNorm, skip connections and global pooling make deeper models trainable.
- **Sequence models:** RNNs are sequential, attention is parallel, and masks define attention's structure. Hybrids such as block-recurrent Transformers trade the two off.
- **Reinforcement learning:** Q-learning is off-policy and converges to Q*, but sparse rewards need slow exploration decay and many episodes.
- **Ensembles:** diversity plus local competence beats a global average.

## Running

Most labs are self-contained scripts or notebooks:

```bash
pip install numpy pandas matplotlib scikit-learn torch cvxopt
python <script>.py            # or open the .ipynb in Jupyter
```

Datasets and starter code came from the course.

## Note

This repo is a record of my own learning. If you're taking the course, use it as reference and follow your course's collaboration policy.
