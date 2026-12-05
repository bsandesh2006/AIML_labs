# AIML Labs (CS 240)

All the labs from my AI/ML course this semester, in order. The course starts with regression and classification written from scratch in NumPy, moves through probabilistic models, trees and kernel methods, then neural networks in PyTorch (FFNN → CNN → RNN → Transformer), and ends with reinforcement learning and ensembles. Parts of this work are mentioned in my resume.

Every lab had an **in-lab** (timed, in the lab session) and an **out-lab** (take-home, with more open-ended and exploratory questions).

## Contents

| Lab | Theme | In-lab | Out-lab |
|-----|-------|--------|---------|
| [0](#lab-0--exploratory-data-analysis) | EDA | Pandas EDA | – |
| [1](#lab-1--linear-regression) | Linear regression | OLS, CV | Normalisation, ridge/lasso case studies |
| [2](#lab-2--ridge-regression-and-optimisation) | Ridge + optimisation | Ridge, CV, search | Least-squares solvers |
| [3](#lab-3--classification-from-regression-to-logistic) | Logistic regression | LS classification, imbalance | Multi-class instruments |
| [4](#lab-4--prior-shift-naive-bayes-gda) | Generative classifiers | Weighted OvR, NB, GDA | Importance sampling, NCE |
| [5](#lab-5--generative-meets-discriminative-trees) | Trees | LDA warm-start, CART | Regression trees |
| [6](#lab-6--svms-smo-and-kernel-regression) | SVMs | SMO, QP | SVR, weighted-RBF KRR |
| [7](#lab-7--kernels-ffnn-mixture-of-experts) | Kernels + NNs | Kernels, FFNN | Mixture of Experts |
| [8](#lab-8--pytorch-and-cnns) | PyTorch + CNNs | PyTorch tutorial | Convolution, CIFAR-10 CNNs |
| [9](#lab-9--1d-cnns-and-sequence-models) | Sequence models | 1D CNN motif detector | RNN / Transformer prefix-sum |
| [10](#lab-10--rnns-and-q-learning) | RNNs + RL | RNNs, attention | Q-learning |
| [11](#lab-11--transformers-and-ensembles) | Transformers + ensembles | Transformers | Ensemble methods |

## Repository layout

```
AIML_labs/
├── Inlabs/
│   └── lab0 … lab11/
└── Outlabs/
    ├── lab1_outlab/   lab2_outlab/   lab3_outlab/   lab4_outlab/
    ├── lab5_outlab/   lab6_outlab/   lab10_outlab/  lab11_outlab/
    └── (outlabs for labs 7, 8 and 9 are summarised below; code not yet added)
```

Problem statements are included as PDFs next to the code.

---

## Lab 0 · Exploratory data analysis
- **In-lab:** pandas workflow on a tree-survey dataset. Loading, spotting missing and physically invalid values, deciding what to drop, normalisation so rows are comparable, then histograms and scatter plots. Finished with a data-driven test of which of three leaf parts grows first and the other two copy.

## Lab 1 · Linear regression
- **In-lab:** OLS from scratch with the closed form (with and without intercept), MSE / correlation / R², and the effect of extreme outliers. Polynomial features with k-fold cross-validation to pick the degree.
- **Out-lab:** normalisation and regularisation on air-quality data. Ridge and lasso shrink features unevenly when units differ, so raw-scale lasso can mislead about which pollutant matters. Compared outlier removal with robust scaling. Case studies on housing, gene and sensor datasets covered when plain OLS is enough, when collinearity needs ridge, when sparsity needs lasso, and the bias of lasso coefficients.

## Lab 2 · Ridge regression and optimisation
- **In-lab:** ridge from scratch with standardised features and an unpenalised bias, hand-written k-fold CV, and grid search vs random search for λ.
- **Out-lab:** the spectral view of optimisation (SVD, Hessian eigenvalues, condition number, stable rank) and how it controls convergence. Gradient descent on Rosenbrock and a rotated anisotropic quadratic. Then a least-squares solver comparison: pseudoinverse vs GD, SGD, randomised Kaczmarz, and an SVRG-style coordinate method with importance sampling, judged on wall-clock time as well as iterations.

## Lab 3 · Classification: from regression to logistic
- **In-lab:** least-squares classification by gradient descent (no closed form), then logistic loss with its gradient, comparing optimisation behaviour and loss curves. Also a class-imbalance study on thyroid data: confusion matrices, ROC/AUC, threshold selection (Youden's index, fixed sensitivity, cost-minimising), class-weighted loss, undersampling, oversampling and SMOTE, with preprocessing done per CV fold to avoid leakage.
- **Out-lab:** multi-class classification of instruments from audio features, using one-vs-rest, one-vs-one and softmax regression.

## Lab 4 · Prior shift, Naive Bayes, GDA
- **In-lab:**
  - Importance-weighted one-vs-rest logistic regression for prior probability shift, with precision / recall / F1 written by hand.
  - A Bayesian SMS spam filter with preprocessing, Laplace and m-estimate smoothing, and log-space combination to avoid underflow.
  - LDA vs QDA on Landsat satellite data: Euclidean vs Mahalanobis distance, pixel-subset experiments, the curse of dimensionality, and the sample-size crossover between LDA and QDA.
- **Out-lab:** softmax generative classifiers for very large label sets. Importance-sampling estimates of the normaliser and Noise Contrastive Estimation, with custom samplers and per-class metrics.

## Lab 5 · Generative meets discriminative, trees
- **In-lab:** LDA closed-form weights used to warm-start logistic regression (Iris, Breast Cancer, Sonar), which converges faster than a random start. A CART classifier from scratch with Gini impurity, an O(N) sorted threshold scan and recursive growth, visualised on Moons and Circles.
- **Out-lab:** regression CART from scratch (MSE impurity) on Ames and Boston housing, with R² / RMSE and `max_depth` / `min_samples_split` sweeps.

## Lab 6 · SVMs, SMO and kernel regression
- **In-lab:** SMO from scratch (KKT checks, L/H bounds, η, error cache, second-multiplier heuristic), and the SVM dual solved as a QP with `cvxopt`.
- **Out-lab:** ε-SVR experiments on noisy data (effect of ε, C, γ), and kernel ridge regression with a weighted RBF kernel whose feature weights are learned by gradient descent on validation loss, with the gradient derived by hand.

## Lab 7 · Kernels, FFNN, Mixture of Experts
- **In-lab:**
  - SMO components: `violates_kkt`, decision function, and bias from free support vectors.
  - Linear, polynomial, RBF and normalised-RBF kernels.
  - A learnable feature-weighted kernel trained with a contrastive hinge loss and graded on hidden-test accuracy.
  - A modular FFNN with backprop in NumPy, plus experiments on non-linearity, vanishing gradients, symmetry breaking and learning rate.
- **Out-lab: Mixture of Experts.** A softmax router `p(z|x)` weights several expert networks, `ŷ = Σ g_k(x) f_k(x)`. The FFNN was extended to backprop from a precomputed upstream gradient, with the softmax shortcut `∂L/∂z = s ⊙ (g − sᵀg)`. Entropy regularisation on the router made experts specialise. Compared parameters, convergence and error against a plain FFNN, with and without the regulariser. *(Code not yet in this repo.)*

## Lab 8 · PyTorch and CNNs
- **In-lab (PyTorch tutorial):** NumPy-to-PyTorch tensor fluency, autograd, raw training loops, `nn.Module`, polynomial logistic regression, and a graded exoplanet classifier (standardise → logits → `BCEWithLogitsLoss`, mini-batches).
- **Out-lab: CNNs.** 2D convolution (stride, padding, multi-channel) and max/avg pooling from scratch in NumPy, with hand-crafted kernels (Laplacian, Sobel, Gaussian, sharpen, emboss). Then CIFAR-10 in PyTorch, built up in stages: shallow CNN → + BatchNorm → deeper plain CNN → ResNet-style skip connections, with augmentation and learning-curve analysis. *(Code not yet in this repo.)*

## Lab 9 · 1D CNNs and sequence models
- **In-lab:** a 1D CNN motif detector. Manual 1D cross-correlation, input-batch preparation, `ShallowCNN1D`, `BetterCNN1D` (BatchNorm + global average pooling) and a training loop with validation tracking.
- **Out-lab: learning prefix-sum with sequence models.** An RNN and a Transformer (sinusoidal positions, multi-head causal attention) implemented from scratch. Advanced tasks covered a linear RNN computed as a convolution (the idea behind state-space models) and attention that behaves like a 1D convolution. *(Code not yet in this repo.)*

## Lab 10 · RNNs and Q-learning
- **In-lab:** fixing a buggy RNN, redesigning RNNs for specific tasks (`y = 2x + K` needs no recurrence, windowed sums need future information), and an encoder–decoder RNN with additive attention.
- **Out-lab: tabular Q-learning** on a slippery 5×5 Frozen Lake. ε-greedy with decay (α = 0.1, γ = 0.99, ε × 0.99995 per episode, 30k episodes) and greedy policy extraction. Experiments covered γ, decay rate and a step-penalty reward, and the contrast with SARSA.

## Lab 11 · Transformers and ensembles
- **In-lab:** fixing a buggy Transformer, custom attention (right-to-left, windowed, one-hot, symmetric), and a block-recurrent Transformer where an RNN summarises each block, a Transformer mixes the summaries, and the context is added back to the RNN outputs.
- **Out-lab: ensemble methods.** Gradient boosting with Huber loss, KNORA-U dynamic ensemble selection (with bootstrapping for duplicate architectures), and a fusion task meant to beat both baselines.

---

## What I learned

- **Generalisation:** training error always falls with model complexity. Held-out and CV error are what matter, and preprocessing must be fit inside each fold.
- **Regularisation:** ridge shrinks smoothly and lasso selects features. Both are scale-sensitive, so standardise first.
- **Optimisation:** convergence is governed by conditioning. The best algorithm depends on the data and the compute budget.
- **Classification:** squared loss fits poorly and logistic loss fits well. Accuracy hides minority-class failure, so confusion matrices, ROC and thresholds matter. Importance weights correct prior shift.
- **Generative vs discriminative:** LDA/QDA/Naive Bayes are data-efficient but biased, logistic regression is more robust, and LDA initialisation combines the two.
- **Trees:** greedy CART gives axis-aligned staircase boundaries, overfits with depth and is high-variance.
- **SVMs and kernels:** the dual view gives sparsity, SMO solves a QP two variables at a time, and kernels can be learned.
- **Neural nets:** backprop is the chain rule with a good delta, and the softmax gradient has a clean shortcut. BatchNorm, skip connections and global pooling make deeper models trainable.
- **Mixture of experts:** a router plus entropy regularisation lets specialised experts split a piecewise problem.
- **Sequence models:** RNNs are sequential, attention is parallel, masks define attention's structure, and linear recurrences can be run as convolutions.
- **Reinforcement learning:** Q-learning is off-policy and converges to Q*, but sparse rewards need slow exploration decay and many episodes.
- **Ensembles:** diversity plus local competence beats a global average.

## Running

```bash
pip install numpy pandas matplotlib scikit-learn torch cvxopt
python <script>.py            # or open the .ipynb in Jupyter
```

Datasets and starter code came from the course.

## Note

This repo is a record of my own learning. If you're taking the course, use it as reference and follow your course's collaboration policy.
