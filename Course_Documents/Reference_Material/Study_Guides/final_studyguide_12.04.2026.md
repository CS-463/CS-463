# Final Study Guide

**Final: Wednesday, December 9.** It is **cumulative**. This guide covers the material **after the
midterm**: trees and ensembles, ridge and lasso, neural networks, and regularizing networks. For
Chapters 3–5, use the [midterm study guide](midterm_studyguide_10.24.2026.md) you already have.

## What to expect

- **Format:** on paper, with devices put away. **A calculator is allowed**, and so is **your
  standard notecard with formulas only** (no words, diagrams, or plots).
- **About 30% of the exam covers Chapters 3–5, and about 70% covers the material after the
  midterm.**
- **Extra credit:** a few optional questions drawn from Week 11's word-embeddings and
  large-language-model material. They can raise your score and can't lower it.
- **No surprises:** every question is a close sibling of a practice question or demo you've
  already seen. The best way to study is to reread the sections suggested below and work the
  matching practice questions **on paper**, before you open their answers.


## How to use this guide

The material after the midterm falls into the topics below. Each topic lists what you should be
able to do, then a table of where to look: which notebook, which **sections** to reread, and which
**practice questions** to work.

### Finding things

All the demo notebooks are in your copy of the course repo, in `Course_Documents/Slides/`:

| Short name | File |
|---|---|
| [Trees notebook](../../Slides/Ch_6_and_8/ch_6_and_8_01_trees_and_regularization.ipynb) | `Ch_6_and_8/ch_6_and_8_01_trees_and_regularization.ipynb` |
| [Ensembles notebook](../../Slides/Ch_6_and_8/ch_6_and_8_02_ensembles.ipynb) | `Ch_6_and_8/ch_6_and_8_02_ensembles.ipynb` |
| [Ridge and lasso notebook](../../Slides/Ch_6_and_10/ch_6_and_10_01_ridge_and_lasso.ipynb) | `Ch_6_and_10/ch_6_and_10_01_ridge_and_lasso.ipynb` |
| [Linear algebra refresher](../../Slides/Ch_6_and_10/ch_6_and_10_01b_linear_algebra_refresher.ipynb) (optional) | `Ch_6_and_10/ch_6_and_10_01b_linear_algebra_refresher.ipynb` |
| [Neurons notebook](../../Slides/Ch_6_and_10/ch_6_and_10_02_neurons_to_networks.ipynb) | `Ch_6_and_10/ch_6_and_10_02_neurons_to_networks.ipynb` |
| [Training notebook](../../Slides/Ch_6_and_10/ch_6_and_10_03_training_networks.ipynb) | `Ch_6_and_10/ch_6_and_10_03_training_networks.ipynb` |
| [Softmax notebook](../../Slides/Ch_6_and_10/ch_6_and_10_04_softmax_and_cross_entropy.ipynb) | `Ch_6_and_10/ch_6_and_10_04_softmax_and_cross_entropy.ipynb` |
| [Deeper networks notebook](../../Slides/Ch_6_and_10/ch_6_and_10_05_deeper_networks.ipynb) | `Ch_6_and_10/ch_6_and_10_05_deeper_networks.ipynb` |
| [Regularizing networks notebook](../../Slides/final_week/final_week_01_regularizing_networks.ipynb) | `final_week/final_week_01_regularizing_networks.ipynb` |

Each notebook name links to the file in your copy of the repo. Run `git pull` first so your copy is
up to date. The file opens at the top; the section names in the tables are the notebooks' own
headings, so you can jump straight to them:

- **VS Code or Cursor:** use the **Outline** view (in the Explorer sidebar) to click a heading.
- **JupyterLab** or **Colab:** use the **Table of Contents** panel in the left sidebar.
- **Anywhere:** search the page (Ctrl+F or Cmd+F) for the heading text or the question title.

Practice questions are listed by their block heading (*Practice Questions*), then by question
number.

---

## 1. Decision trees: how a tree predicts, and how it is grown

You should be able to:

- Follow a tree's splits to a leaf, and give its prediction: the leaf's average (regression) or its
  majority class (classification).
- Describe recursive binary splitting: for every feature, try every split point, keep the split
  with the lowest score, then repeat in each box. Explain why this is called **greedy**, and why it
  doesn't try every possible tree.
- Given the scores of candidate splits, say which split the tree chooses.
- Compute a box's **Gini index** by hand, and say which of two boxes is purer.

| Notebook | Reread | Practice |
|---|---|---|
| [Trees notebook](../../Slides/Ch_6_and_8/ch_6_and_8_01_trees_and_regularization.ipynb) | 1 · How a tree predicts · 2 · How a tree is grown: the best split, greedily · 3 · Classification trees: same idea, a different score | Practice Questions: 1, 4, 5, 6 |


## 2. Overfitting and regularizing a tree

You should be able to:

- Explain why a tree grown until every leaf is pure reaches 0% training error, why its test error is
  poor, and which Chapter 5 model behaves the same way (KNN with $K = 1$).
- State the broad definition of **regularization**: a change to a learning method meant to reduce
  its error on new data, not its training error. Label a change as a **limit**, a **penalty**, or
  not regularization.
- Say whether changing a tree setting (`max_depth`, `min_samples_leaf`, `max_leaf_nodes`) makes the
  tree more or less flexible.

| Notebook | Reread | Practice |
|---|---|---|
| [Trees notebook](../../Slides/Ch_6_and_8/ch_6_and_8_01_trees_and_regularization.ipynb) | 4 · Overfitting a Tree · 5 · Regularization, kind 1: limits | Practice Questions: 7, 8, 9 (skip the parts about `ccp_alpha`: 8(b) and 9(c)) |


## 3. Ensembles: bagging and random forests

The most important thing in this topic is one story, in four steps. You should be able to tell it
on paper, from memory:

1. **The problem:** what goes wrong when one deep tree is your model? What do limits such as `max_depth` cost?
2. **Bagging:** How does bagging address that problem, and why does it help?
3. **Bagging's weakness:** why do bagged trees often make the same mistakes as each other, and why can't adding more trees fix that?
4. **Random forests:** how do they address that weakness, and what does it cost?

You should also be able to:

- Say what a **bootstrap sample** is ($n$ rows drawn at random, with replacement, from the $n$ training rows) and what *bagging* is short for (**b**ootstrap **agg**regat**ing**). Contrast
  bagging's use of bootstrap samples with Chapter 5's, which measured how much an estimate varies.

**Boosting (Section 4) won't be on the final.**

| Notebook | Reread | Practice |
|---|---|---|
| [Ensembles notebook](../../Slides/Ch_6_and_8/ch_6_and_8_02_ensembles.ipynb) | 1 · The problem: one deep tree is high variance · 2 · Bagging: average many trees · 3 · Random forests: make the trees less alike | Practice Questions: **0** (the story), 5, 10 |


## 4. Ridge and lasso

The most important thing in this topic is one story, in four steps. You should be able to tell it on paper, from memory:

1. **The problem:** a high-degree polynomial passes close to almost every training point. What are the two signs that it is overfitting?
2. **The cause:** what do an overfitted, high-degree curve's coefficients look like, and why?
3. **Ridge:** what does it add to the loss, and why does that reduce overfitting while keeping every feature?
4. **The dial:** what happens as $\lambda$ grows, in terms of bias and variance, and how is $\lambda$ chosen?

You should also be able to:

- Read the ridge loss, RSS $+ \lambda \sum_{j=1}^{p} \beta_j^2$: which term rewards fitting the
  training points, which charges for big coefficients, and what ridge gives at $\lambda = 0$ and at a huge $\lambda$.
- Say how the lasso regularization method differs from ridge: it adds $\lambda \sum_{j=1}^{p} \lvert \beta_j \rvert$ to the loss,
  and it sets some coefficients **exactly** to zero, so unlike ridge, it also selects features: the ones whose coefficients are not forced to zero.
- Explain why features must be standardized before ridge or lasso, and why trees don't need it.
- Choose $\lambda$ from a table of cross-validation errors, then refit on all the training data.

| Notebook | Reread | Practice |
|---|---|---|
| [Ridge and lasso notebook](../../Slides/Ch_6_and_10/ch_6_and_10_01_ridge_and_lasso.ipynb) | 2 · Overfitting, again · 3 · Charging for big coefficients: ridge · 4 · Turning the dial · 5 · Real Data: Standardize first · 8 · The lasso: a different charge · 9 · Choosing $\lambda$ by cross-validation | Practice Questions: **0** (the story), 3, 4, 8 (a,b), 10 |


## 5. From one neuron to a network

You should be able to:

- Write one neuron: a score $z = \mathbf w \cdot \mathbf x + b$, then an activation. Compute the output with a step, ReLU, and a sigmoid.
- Explain why one neuron's decision boundary is a line, and why no single neuron can classify XOR.
- Give the shapes of a network's weight matrices and bias vectors, and count its parameters.
- Given a neural network diagram, label the diagram with various mathematical symbols (the ones you're asked to explain in question 3 from the table below).
- Explain what happens during a forward pass, that is, how a neural network makes a prediction.

| Notebook | Reread | Practice |
|---|---|---|
| [Neurons notebook](../../Slides/Ch_6_and_10/ch_6_and_10_02_neurons_to_networks.ipynb) | 1 · You've already built a neuron · 2 · One neuron's decision boundary is a line · 3 · What one neuron can't do: XOR · *Notation: the whole network in four lines* · *Why the activation can't be left out* | Practice Questions: 1–3, 6, 10, 15 |

*Optional:* if dot products feel rusty, reread sections 3 and 4 of the
[Linear algebra refresher](../../Slides/Ch_6_and_10/ch_6_and_10_01b_linear_algebra_refresher.ipynb)
(*The dot product* and *A line from a dot product*) and work its Practice Question 4.


## 6. Training a network

The most important thing in this topic is one story, in three steps. You should be able to tell it on paper, from memory:

1. **The goal:** what loss does a network with one sigmoid output minimize, and what does gradient descent need from it at every step?
2. **Backpropagation:** what does it compute for gradient descent, and why is it called *back*propagation?
3. **The training run:** why can a network's loss crawl along on a plateau or get stuck, when logistic regression's loss can't? What changes with minibatches?

You should also be able to:

- Explain the gradient descent update, $\theta^{(t+1)} = \theta^{(t)} - \eta \, \nabla L\big(\theta^{(t)}\big)$, piece by piece: what $\theta$, $\eta$, $\nabla L(\theta)$, and the minus sign each mean, and where a network's $\nabla L(\theta)$ comes from.
- *Possible extra credit:* given a chain rule for one weight's slope, written out factor by factor, say which factors are values the forward pass already computed, and explain how storing (caching) them makes the backward pass fast.
- Say what a **minibatch** and an **epoch** are, and count the gradient descent steps in one epoch, given the number of data points and the batch size.

You won't be asked to derive slope formulas or to compute slopes by hand.

| Notebook | Reread | Practice |
|---|---|---|
| [Training notebook](../../Slides/Ch_6_and_10/ch_6_and_10_03_training_networks.ipynb) | 2 · The network and its loss · 3 · Review: gradient descent on a loss · 5 · The slopes from calculus: backpropagation (*Step 2* and *Step 3*) · 6 · Training · 7 · Minibatches · 8 · Summary | Practice Questions: **0** (the story), 1, 2, 3, 4; 5 is a possible extra credit question |

*Optional refresher on gradient descent:* in Chapter 4's [Gradient descent demos](../../Slides/ch_4/gradient_descent_demos.ipynb), Learning Check Practice Questions 2(c), 5, and 6.


# Sections 7 through 9: Coming soon!

## 7. Softmax and cross-entropy


## 8. Deeper networks


## 9. Regularizing networks


## Extra credit: Week 11's word embeddings and large language models

