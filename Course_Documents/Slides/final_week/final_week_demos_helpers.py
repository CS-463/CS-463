"""Plotting and widget helpers for the final week's notebooks (Week 11).

final_week_01_regularizing_networks.ipynb, word_embeddings_deep_dive.ipynb, and the
notebooks still to be built use this module. The notebooks stay focused on ideas; the
matplotlib and ipywidgets details live here. The shared styling pieces (colors, big fonts,
the figure-redraw helper) are copied from ../Ch_6_and_10/ch_6_and_10_demos_helpers.py (not
imported), so this folder works on its own, for example on Colab.

Plan: instructor/week_11_plan.md.
"""
from io import BytesIO

import ipywidgets as widgets
import numpy as np
from IPython.display import display
from matplotlib import get_backend, rc_context
from matplotlib.colors import to_rgb
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.pyplot import close, subplots, switch_backend

# Load the backend now, outside any rc_context. Loading Jupyter's inline backend
# turns on interactive mode; if that first happens inside rc_context, exiting the
# context turns it back off, and later figures stop displaying automatically.
switch_backend(get_backend())

BIG_FONTS = {'font.size': 14, 'axes.titlesize': 16, 'axes.labelsize': 15,
             'xtick.labelsize': 14, 'ytick.labelsize': 14, 'legend.fontsize': 13}
HTML_STYLE = 'font-size: 18px; line-height: 1.5;'

# Okabe-Ito colors, which stay distinguishable under common color blindness.
OKABE_ITO = ['#0072B2', '#E69F00', '#009E73', '#CC79A7', '#56B4E9', '#D55E00', '#F0E442',
             '#000000']
CURVE_COLORS = {'training': '#0072B2', 'test': '#D55E00'}


def _light(color, amount=0.3):
    """The color mixed with white: amount = 1 is the color itself, 0 is white."""
    return tuple(amount * c + (1 - amount) for c in to_rgb(color))


def _figure_area():
    return widgets.Image(format='png', layout=widgets.Layout(max_width='100%'))


def _show(out, draw, size_percent=100):
    """Redraw a matplotlib figure into a _figure_area() Image widget.

    size_percent shrinks the displayed image to that percent of its full size; it
    still never grows past the width of the cell.

    Deliberately avoids ipywidgets.Output: some notebook frontends (VS Code, Cursor)
    also echo Output-captured figures into the cell, so the demo appears twice."""
    with rc_context(BIG_FONTS):
        fig = draw()
    buffer = BytesIO()
    fig.savefig(buffer, format='png', bbox_inches='tight')
    close(fig)
    png = buffer.getvalue()
    if size_percent != 100:
        width = int.from_bytes(png[16:20], 'big')   # PNG header: IHDR width in pixels
        out.layout.width = f'{round(width * size_percent / 100)}px'
    out.value = png


def _html(text):
    return f'<div style="{HTML_STYLE}">{text}</div>'


# ---------------------------------------------------------------------------
# Word embeddings (final_week_02)
# ---------------------------------------------------------------------------


INPUT_COLOR = '#0072B2'     # input (embedding) vectors, W_in
OUTPUT_COLOR = '#D55E00'    # output vectors, W_out
WINDOW_COLOR = '#E69F00'


def plot_cosine_examples():
    """Four pairs of 2-D vectors and their cosine similarities: the same direction with
    different lengths, a small angle, a right angle, and nearly opposite directions."""
    cases = [('same direction,\ndifferent lengths', 30, 30, 2.0, 0.9),
             ('30° apart', 15, 45, 1.6, 1.6),
             ('90° apart', 0, 90, 1.6, 1.6),
             ('150° apart', 15, 165, 1.6, 1.6)]
    with rc_context(BIG_FONTS):
        fig, axes = subplots(1, 4, figsize=(15, 3.7))
        for ax, (title, deg_a, deg_b, len_a, len_b) in zip(axes, cases):
            a = len_a * np.array([np.cos(np.radians(deg_a)), np.sin(np.radians(deg_a))])
            b = len_b * np.array([np.cos(np.radians(deg_b)), np.sin(np.radians(deg_b))])
            for vec, color, name in ((a, INPUT_COLOR, 'a'), (b, OUTPUT_COLOR, 'b')):
                ax.add_patch(FancyArrowPatch((0, 0), vec, arrowstyle='-|>', mutation_scale=20,
                                             lw=2.4, color=color))
                ax.annotate(f'$\\mathbf{{{name}}}$', vec, xytext=(6, 4),
                            textcoords='offset points', fontsize=16, color=color)
            cos = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
            ax.set_title(f'{title}\ncosine similarity = {cos:.2f}', fontsize=14)
            ax.set_xlim(-2.1, 2.1)
            ax.set_ylim(-0.6, 2.1)
            ax.set_aspect('equal')
            ax.axhline(0, color='#cccccc', lw=0.8, zorder=0)
            ax.axvline(0, color='#cccccc', lw=0.8, zorder=0)
            ax.set_xticks([])
            ax.set_yticks([])
        fig.tight_layout()
    return fig


def plot_context_window(sentence, center, window=2):
    """One sentence as a row of word boxes. The center word is highlighted, the words
    within `window` positions of it are shaded, and the (center, context) training
    pairs it produces are listed underneath."""
    words = sentence.split()
    with rc_context(BIG_FONTS):
        fig, ax = subplots(figsize=(1.45 * len(words) + 1, 3.4))
        lo, hi = max(0, center - window), min(len(words) - 1, center + window)
        for i, w in enumerate(words):
            if i == center:
                face, edge = INPUT_COLOR, INPUT_COLOR
            elif lo <= i <= hi:
                face, edge = _light(WINDOW_COLOR, 0.45), WINDOW_COLOR
            else:
                face, edge = 'white', '#999999'
            ax.add_patch(Rectangle((i * 1.45, 1.6), 1.3, 0.8, facecolor=face, edgecolor=edge, lw=2))
            ax.text(i * 1.45 + 0.65, 2.0, w, ha='center', va='center', fontsize=15,
                    color='white' if i == center else 'black')
        ax.text(lo * 1.45 - 0.1, 2.65, f'window: {window} words on each side', fontsize=13,
                color=WINDOW_COLOR, va='bottom')
        pairs = [f'({words[center]}, {words[j]})' for j in range(lo, hi + 1) if j != center]
        ax.text(0, 0.9, 'training pairs (center word, context word):', fontsize=14)
        ax.text(0, 0.3, '   '.join(pairs), fontsize=14, family='monospace')
        ax.set_xlim(-0.3, len(words) * 1.45)
        ax.set_ylim(0, 3.2)
        ax.axis('off')
        fig.tight_layout()
    return fig


def _node_column(ax, x, labels, color, highlight=None, values=None):
    """Draw a column of labeled circles; return their y positions."""
    n = len(labels)
    ys = np.linspace(0.92, 0.08, n) if n > 1 else np.array([0.5])
    for i, (y, label) in enumerate(zip(ys, labels)):
        if label == '⋮':
            ax.text(x, y, '⋮', ha='center', va='center', fontsize=20)
            continue
        on = highlight is not None and i == highlight
        ax.scatter([x], [y], s=520, facecolor=color if on else 'white', edgecolor=color, lw=2,
                   zorder=3)
        if values is not None and values[i] is not None:
            ax.text(x, y, values[i], ha='center', va='center', fontsize=11, zorder=4,
                    color='white' if on else 'black')
    return ys


def plot_skipgram_architecture(mystery_output=False):
    """The skip-gram network: a one-hot input over the vocabulary, a d-unit hidden layer
    with no activation (the embedding), and a softmax over the vocabulary. With
    mystery_output=True, the output layer's purpose is left as a question mark."""
    vocab = ['king', 'queen', 'man', '⋮', 'crown', 'he']
    with rc_context(BIG_FONTS):
        fig, ax = subplots(figsize=(13, 6.2))
        xin, xh, xout = 0.12, 0.5, 0.88
        yin = _node_column(ax, xin, vocab, INPUT_COLOR, highlight=0,
                           values=['1', '0', '0', None, '0', '0'])
        hidden = ['', '⋮', '']
        yh = _node_column(ax, xh, hidden, INPUT_COLOR, highlight=None)
        probs = [0.01, 0.02, 0.03, None, 0.31, 0.22]
        out_values = (['?' if p is not None else None for p in probs] if mystery_output
                      else [f'{p:.2f}' if p is not None else None for p in probs])
        yout = _node_column(ax, xout, vocab, OUTPUT_COLOR, highlight=None, values=out_values)
        for y0, lab in zip(yin, vocab):
            if lab != '⋮':
                ax.text(xin - 0.05, y0, lab, ha='right', va='center', fontsize=14)
        if not mystery_output:
            for y0, lab in zip(yout, vocab):
                if lab != '⋮':
                    ax.text(xout + 0.05, y0, lab, ha='left', va='center', fontsize=14)
        for a, ya in ((xin, yin), (xh, yh)):
            b, yb = (xh, yh) if a == xin else (xout, yout)
            for i, y0 in enumerate(ya):
                targets = hidden if a == xin else vocab
                for j, y1 in enumerate(yb):
                    if (a == xin and vocab[i] == '⋮') or (a == xh and hidden[i] == '⋮') \
                            or targets[j] == '⋮':
                        continue
                    strong = a == xin and i == 0
                    ax.plot([a, b], [y0, y1], color=INPUT_COLOR if a == xin else OUTPUT_COLOR,
                            lw=1.6 if strong else 0.5, alpha=0.8 if strong else 0.25, zorder=1)
        ax.text(xin, 1.04, 'input: one-hot\ncenter word\n($V$ entries)', ha='center', va='bottom')
        ax.text(xh, 1.04, 'hidden layer, no activation:\nthe embedding $\\mathbf{v}_w$\n($d$ entries)',
                ha='center', va='bottom')
        ax.text(xout, 1.04, 'output layer: ?' if mystery_output
                else 'output: softmax,\nP(context word | center)\n($V$ entries)',
                ha='center', va='bottom', fontsize=20 if mystery_output else None)
        ax.text((xin + xh) / 2, -0.06, '$W_{\\mathrm{in}}$  ($V \\times d$)\nrow $w$ = embedding of word $w$',
                ha='center', va='top', color=INPUT_COLOR)
        ax.text((xh + xout) / 2, -0.06, '$W_{\\mathrm{out}}$: ?' if mystery_output else
                '$W_{\\mathrm{out}}$  ($V \\times d$)\nrow $c$ = output vector $\\mathbf{u}_c$',
                ha='center', va='top', color=OUTPUT_COLOR)
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.25, 1.3)
        ax.axis('off')
        fig.tight_layout()
    return fig


def plot_toy_embedding(E_in, vocab, people=('king', 'queen', 'man', 'woman')):
    """The four people words' input vectors (rows of W_in), drawn in the plane that best
    fits them (found with PCA), with the man→king and woman→queen difference vectors.
    Four points that form a parallelogram lie in one plane, so this view loses little."""
    idx = {w: i for i, w in enumerate(vocab)}
    X = np.array([E_in[idx[w]] for w in people])
    Xc = X - X.mean(axis=0)
    _, sing, Vt = np.linalg.svd(Xc, full_matrices=False)
    P = Xc @ Vt[:2].T
    kept = (sing[:2] ** 2).sum() / (sing ** 2).sum()
    pos = dict(zip(people, P))
    with rc_context(BIG_FONTS):
        fig, ax = subplots(figsize=(8.5, 7.5))
        for w in people:
            ax.scatter(*pos[w], s=130, color=INPUT_COLOR, zorder=3)
            ax.annotate(w, pos[w], xytext=(9, 9), textcoords='offset points', fontsize=17,
                        fontweight='bold', color=INPUT_COLOR)
        for a, b in (('man', 'king'), ('woman', 'queen')):
            ax.add_patch(FancyArrowPatch(pos[a], pos[b], arrowstyle='-|>', mutation_scale=24,
                                         lw=2.4, color='black', zorder=2, shrinkA=6, shrinkB=6))
        for a, b in (('man', 'woman'), ('king', 'queen')):
            ax.add_patch(FancyArrowPatch(pos[a], pos[b], arrowstyle='-|>', mutation_scale=18,
                                         lw=1.6, color='#888888', ls='--', zorder=1, shrinkA=6,
                                         shrinkB=6))
        ax.set_aspect('equal', adjustable='datalim')
        ax.margins(0.2)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f'Toy skip-gram: the four people words\' embeddings\n'
                     f'({E_in.shape[1]}-D vectors, drawn in their best-fitting plane, '
                     f'which keeps {kept:.0%} of their spread)', fontsize=14)
        fig.tight_layout()
    return fig


class WordVectors:
    """Pretrained word vectors: `words` (most frequent first) and their unit-length vectors."""

    def __init__(self, path):
        data = np.load(path)
        self.words = [str(w) for w in data['words']]
        vectors = data['vectors'].astype(np.float32)
        self.unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        self.index = {w: i for i, w in enumerate(self.words)}

    def __len__(self):
        return len(self.words)

    def __getitem__(self, word):
        return self.unit[self.index[word]]

    def __contains__(self, word):
        return word in self.index

    def key(self, word):
        """The vocabulary entry for `word`: as typed, else capitalized, else lowercase.
        (word2vec's vocabulary is case-sensitive: proper nouns are stored capitalized.)"""
        for form in (word, word.capitalize(), word.lower()):
            if form in self.index:
                return form
        raise KeyError(f'"{word}" is not among the {len(self.words):,} words in this vocabulary')

    def nearest(self, vector, k=10, exclude=()):
        """The k words whose vectors have the largest cosine similarity with `vector`."""
        scores = self.unit @ (vector / np.linalg.norm(vector))
        order = np.argsort(-scores)
        out = [(self.words[i], float(scores[i])) for i in order[:k + len(exclude)]
               if self.words[i] not in exclude]
        return out[:k]


def plot_offsets(wv, pairs, title='GloVe vectors projected to 2-D (PCA):\n'
                                  'each line goes from a country to its capital'):
    """Project the words in `pairs` to 2-D with PCA and draw each pair's difference vector."""
    words = [w for pair in pairs for w in pair]
    X = np.array([wv[w] for w in words])
    Xc = X - X.mean(axis=0)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    P = Xc @ Vt[:2].T
    with rc_context(BIG_FONTS):
        fig, ax = subplots(figsize=(9, 7.5))
        for k, (a, b) in enumerate(pairs):
            pa, pb = P[2 * k], P[2 * k + 1]
            ax.add_patch(FancyArrowPatch(pa, pb, arrowstyle='-|>', mutation_scale=18, lw=1.6,
                                         color='#555555'))
            ax.scatter(*pa, color=INPUT_COLOR, s=50, zorder=3)
            ax.scatter(*pb, color=OUTPUT_COLOR, s=50, zorder=3)
            ax.annotate(a, pa, xytext=(-6, -4), textcoords='offset points', ha='right', fontsize=13,
                        color=INPUT_COLOR)
            ax.annotate(b, pb, xytext=(6, 2), textcoords='offset points', fontsize=13,
                        color=OUTPUT_COLOR)
        ax.set_xlabel('principal component 1')
        ax.set_ylabel('principal component 2')
        ax.set_title(title)
        ax.margins(0.12)
        fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Regularizing networks (final_week_01)
# ---------------------------------------------------------------------------

CLASS_COLORS = ('#0072B2', '#E69F00')   # class 0, class 1
TRAIN_COLOR = '#0072B2'
TEST_COLOR = '#D55E00'


def moons_data(n_train=60, n_test=2000, noise=0.35):
    """A small noisy two-moons training set and a large test set from the same source."""
    from sklearn.datasets import make_moons
    X_train, y_train = make_moons(n_train, noise=noise, random_state=1)
    X_test, y_test = make_moons(n_test, noise=noise, random_state=2)
    return X_train, y_train, X_test, y_test


def fit_network(X, y, alpha, seed=0):
    """scikit-learn's MLPClassifier with two hidden layers of 100 units, trained to
    convergence (as in Lab 7). alpha is the weight penalty."""
    import warnings
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.neural_network import MLPClassifier
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', ConvergenceWarning)
        return MLPClassifier(hidden_layer_sizes=(100, 100), alpha=alpha, max_iter=3000,
                             tol=1e-6, random_state=seed).fit(X, y)


def network_scores(model, X_train, y_train, X_test, y_test):
    from sklearn.metrics import log_loss
    return {'training accuracy': model.score(X_train, y_train),
            'test accuracy': model.score(X_test, y_test),
            'test log-loss': log_loss(y_test, model.predict_proba(X_test))}


def _draw_boundary(ax, model, X, y, title):
    """Shade P(class 1) over the plane, draw the 0.5 boundary, and plot the points."""
    from matplotlib.colors import LinearSegmentedColormap
    gx, gy = np.meshgrid(np.linspace(-2.2, 3.2, 300), np.linspace(-1.8, 2.3, 300))
    prob = model.predict_proba(np.c_[gx.ravel(), gy.ravel()])[:, 1].reshape(gx.shape)
    cmap = LinearSegmentedColormap.from_list('classes', [_light(CLASS_COLORS[0], 0.55), 'white',
                                                          _light(CLASS_COLORS[1], 0.55)])
    ax.contourf(gx, gy, prob, levels=np.linspace(0, 1, 11), cmap=cmap)
    ax.contour(gx, gy, prob, levels=[0.5], colors='black', linewidths=2.5)
    for k in (0, 1):
        ax.scatter(*X[y == k].T, s=55, color=CLASS_COLORS[k], edgecolor='black', lw=0.6,
                   label=f'class {k}')
    ax.set_xlabel('$x_1$')
    ax.set_ylabel('$x_2$')
    ax.set_title(title)
    ax.set_aspect('equal')


def plot_overfit_boundary(model, X_train, y_train):
    """The unregularized network's decision boundary over its training points."""
    with rc_context(BIG_FONTS):
        fig, ax = subplots(figsize=(8.5, 6.5))
        _draw_boundary(ax, model, X_train, y_train,
                       'No penalty: the decision boundary over the 60 training points\n'
                       '(shading: the predicted probability of class 1)')
        ax.legend(loc='lower left')
        fig.tight_layout()
    return fig


def weight_decay_demo(X_train, y_train, X_test, y_test, alphas=(0.0, 0.1, 1.0), seed=0,
                      scale=0.75):
    """A toggle over the weight penalty alpha: the decision boundary, plus the training and
    test scores. All networks are fit once, up front (a few seconds). scale shrinks the
    displayed figure to that fraction of its full size."""
    models = {a: fit_network(X_train, y_train, a, seed) for a in alphas}
    scores = {a: network_scores(m, X_train, y_train, X_test, y_test) for a, m in models.items()}
    out = _figure_area()
    readout = widgets.HTML()
    alpha = widgets.ToggleButtons(options=[(f'{a:g}', a) for a in alphas], value=alphas[0],
                                  description='alpha:')

    def draw():
        fig, ax = subplots(figsize=(8.5, 6.5))
        _draw_boundary(ax, models[alpha.value], X_train, y_train,
                       f'Weight penalty alpha = {alpha.value:g}')
        ax.legend(loc='lower left')
        fig.tight_layout()
        return fig

    def update(_=None):
        _show(out, draw, size_percent=round(100 * scale))
        rows = ''.join(f'<tr><td style="padding-right:24px">{name}</td>'
                       f'<td><b>{value:.2f}</b></td></tr>'
                       for name, value in scores[alpha.value].items())
        readout.value = _html(f'<table>{rows}</table>')

    alpha.observe(update, names='value')
    update()
    display(widgets.VBox([alpha, out, readout]))


def train_curves(network, X_train, y_train, X_test, y_test, steps=3000, every=25, seed=0):
    """Train a PyTorch network (one output score) with Adam on log-loss, using the whole
    training set every step. Every `every` steps, record the training and test log-loss,
    measured with dropout switched off (eval mode)."""
    import torch
    from torch import nn
    torch.manual_seed(seed)
    for layer in network:
        if hasattr(layer, 'reset_parameters'):
            layer.reset_parameters()
    Xtr = torch.tensor(X_train, dtype=torch.float32)
    ytr = torch.tensor(y_train, dtype=torch.float32)
    Xte = torch.tensor(X_test, dtype=torch.float32)
    yte = torch.tensor(y_test, dtype=torch.float32)
    loss_fn = nn.functional.binary_cross_entropy_with_logits
    optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)
    record = {'step': [], 'training': [], 'test': []}
    for step in range(1, steps + 1):
        network.train()                      # dropout on
        optimizer.zero_grad()
        loss = loss_fn(network(Xtr).squeeze(1), ytr)
        loss.backward()
        optimizer.step()
        if step % every == 0:
            network.eval()                   # dropout off
            with torch.no_grad():
                record['step'].append(step)
                record['training'].append(loss_fn(network(Xtr).squeeze(1), ytr).item())
                record['test'].append(loss_fn(network(Xte).squeeze(1), yte).item())
    return {k: np.array(v) for k, v in record.items()}


def plot_loss_curves(curves):
    """One panel per network: training and test log-loss against the training step, with the
    step where the test loss is lowest marked."""
    with rc_context(BIG_FONTS):
        fig, axes = subplots(1, len(curves), figsize=(7 * len(curves), 5), sharey=True)
        axes = np.atleast_1d(axes)
        for ax, (title, c) in zip(axes, curves.items()):
            ax.plot(c['step'], c['training'], color=TRAIN_COLOR, lw=2.5, label='training loss')
            ax.plot(c['step'], c['test'], color=TEST_COLOR, lw=2.5, label='test loss')
            best = int(np.argmin(c['test']))
            ax.scatter([c['step'][best]], [c['test'][best]], s=110, color=TEST_COLOR,
                       edgecolor='black', zorder=3,
                       label=f"lowest test loss: {c['test'][best]:.2f} (step {c['step'][best]:,})")
            ax.set_title(title)
            ax.set_xlabel('training step')
            ax.legend(loc='upper left')
            ax.set_ylim(bottom=0)
        axes[0].set_ylabel('log-loss')
        fig.tight_layout()
    return fig


def plot_dropout_steps(sizes=(2, 6, 6, 1), p=0.5, seed=90):
    """A small network drawn three times: one training example on two different occasions in
    training, each with its own random set of hidden units switched off (gray, with their
    connections removed), and prediction time, with every unit in use."""
    rng = np.random.default_rng(seed)
    masks = []
    for _ in range(2):
        mask = []
        for k, n in enumerate(sizes):
            if 0 < k < len(sizes) - 1:
                keep = rng.random(n) >= p
                if not keep.any():
                    keep[rng.integers(n)] = True
            else:
                keep = np.ones(n, bool)
            mask.append(keep)
        masks.append(mask)
    masks.append([np.ones(n, bool) for n in sizes])
    titles = ['Training: one example,\nthe first time it is used', 'Training: the same example,\nthe next time it is used',
              'Prediction: dropout\nswitched off']
    n_hidden = sum(sizes[1:-1])
    scale = 1 / (1 - p)
    captions = [f'kept {sum(int(m.sum()) for m in mask[1:-1])} of {n_hidden} hidden units,\n'
                f'their outputs multiplied by {scale:g}' for mask in masks[:2]]
    captions.append(f'all {n_hidden} hidden units used,\nno scaling')
    with rc_context(BIG_FONTS):
        fig, axes = subplots(1, 3, figsize=(15, 5.2))
        for ax, mask, title, caption in zip(axes, masks, titles, captions):
            xs = np.linspace(0, 1, len(sizes))
            ys = [np.linspace(0.9, 0.1, n) if n > 1 else np.array([0.5]) for n in sizes]
            for k in range(len(sizes) - 1):
                for i, y0 in enumerate(ys[k]):
                    for j, y1 in enumerate(ys[k + 1]):
                        if mask[k][i] and mask[k + 1][j]:
                            ax.plot([xs[k], xs[k + 1]], [y0, y1], color='#555555', lw=0.9,
                                    alpha=0.7, zorder=1)
            for k, n in enumerate(sizes):
                for i, y in enumerate(ys[k]):
                    on = mask[k][i]
                    hidden = 0 < k < len(sizes) - 1
                    color = OKABE_ITO[0] if hidden else '#333333'
                    ax.scatter([xs[k]], [y], s=380, zorder=3,
                               facecolor=color if on else 'white',
                               edgecolor=color if on else '#bbbbbb', lw=2,
                               linestyle='-' if on else '--')
                    if not on:
                        ax.text(xs[k], y, '×', ha='center', va='center', fontsize=16,
                                color='#999999', zorder=4)
            ax.set_title(title, fontsize=14)
            ax.text(0.5, -0.02, caption, ha='center', va='top', fontsize=13)
            ax.set_xlim(-0.12, 1.12)
            ax.set_ylim(-0.2, 1.0)
            ax.axis('off')
        fig.tight_layout()
    return fig


def neighbors_widget(wv, k=10):
    """Type a word; see the k words whose vectors have the largest cosine similarity with it."""
    box = widgets.Text(placeholder='type a word, then press Enter', description='word:',
                       continuous_update=False, layout=widgets.Layout(width='360px'))
    readout = widgets.HTML()

    def update(_=None):
        word = box.value.strip()
        if not word:
            readout.value = ''
            return
        try:
            key = wv.key(word)
        except KeyError as err:
            readout.value = _html(str(err).strip('\'"'))
            return
        rows = ''.join(f'<tr><td style="padding-right:24px">{w}</td><td>{sim:.2f}</td></tr>'
                       for w, sim in wv.nearest(wv[key], k=k, exclude=(key,)))
        readout.value = _html(f'<b>{key}</b>: nearest {k} words (cosine similarity)'
                              f'<table>{rows}</table>')

    box.observe(update, names='value')
    display(widgets.VBox([box, readout]))


def analogy_widget(analogy, k=5):
    """Three text boxes, "a is to b as c is to ?", answered by analogy(a, b, c, k)."""
    boxes = [widgets.Text(description=label, layout=widgets.Layout(width='220px'),
                          continuous_update=False)
             for label in ('a:', 'b:', 'c:')]
    button = widgets.Button(description='a is to b as c is to ?', button_style='info',
                            layout=widgets.Layout(width='220px'))
    readout = widgets.HTML()

    def update(_=None):
        a, b, c = (box.value.strip() for box in boxes)
        if not (a and b and c):
            readout.value = _html('Fill in all three words.')
            return
        try:
            answers = analogy(a, b, c, k=k)
        except KeyError as err:
            readout.value = _html(str(err).strip('\'"'))
            return
        rows = ''.join(f'<tr><td style="padding-right:24px">{w}</td><td>{sim:.2f}</td></tr>'
                       for w, sim in answers)
        readout.value = _html(f'{a} is to {b} as {c} is to ...<table>{rows}</table>')

    button.on_click(update)
    display(widgets.VBox([widgets.HBox(boxes), button, readout]))


def plot_bag_histograms(counts, words, reviews, highlight=('excellent', 'superb')):
    """One bar chart per review: the count of every vocabulary word (a bag of words drawn as a
    histogram). Bars for the highlighted words get their own colors."""
    counts = np.asarray(counts)
    colors = {w: c for w, c in zip(highlight, (OKABE_ITO[1], OKABE_ITO[3]))}
    with rc_context(BIG_FONTS):
        fig, axes = subplots(1, len(reviews), figsize=(6.5 * len(reviews), 4.2), sharey=True)
        axes = np.atleast_1d(axes)
        for ax, row, review in zip(axes, counts, reviews):
            ax.bar(range(len(words)), row, color=[colors.get(w, '#999999') for w in words],
                   edgecolor='black', linewidth=0.6)
            ax.set_xticks(range(len(words)))
            ax.set_xticklabels(words, rotation=45, ha='right')
            ax.set_title(f'"{review}"', fontsize=13)
            ax.set_yticks(range(int(counts.max()) + 1))
        axes[0].set_ylabel('count in the review')
        fig.tight_layout()
    return fig


def plot_pair_alignment(wv, pairs, highlight=()):
    """For each (a, b) pair, the cosine similarity between its difference vector b - a and the
    average difference vector of all the other pairs, computed in the full embedding space.
    Pairs listed in `highlight` (by their first word) get their own color."""
    diffs = np.array([wv[b] - wv[a] for a, b in pairs])
    diffs /= np.linalg.norm(diffs, axis=1, keepdims=True)
    scores = []
    for k in range(len(pairs)):
        others = np.delete(diffs, k, axis=0).mean(axis=0)
        scores.append(float(diffs[k] @ others / np.linalg.norm(others)))
    labels = [f'{a} → {b}' for a, b in pairs]
    colors = [OKABE_ITO[5] if a in highlight else OKABE_ITO[0] for a, _ in pairs]
    with rc_context(BIG_FONTS):
        fig, ax = subplots(figsize=(9, 0.45 * len(pairs) + 1.6))
        y = np.arange(len(pairs))[::-1]
        ax.barh(y, scores, color=colors, edgecolor='black', linewidth=0.6)
        for yi, s in zip(y, scores):
            ax.text(s + 0.01, yi, f'{s:.2f}', va='center', fontsize=12)
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.axvline(0, color='black', lw=0.8)
        ax.set_xlim(min(0, min(scores)) - 0.05, 1)
        ax.set_xlabel('cosine similarity with the average of the other pairs')
        ax.set_title('How well each singular → plural vector lines up\n(all 300 dimensions)')
        fig.tight_layout()
    return fig


def _softmax_step(v, U, c, lr):
    """One gradient-descent step on -log softmax(U v)[c]. Returns the new v and U."""
    z = U @ v
    p = np.exp(z - z.max())
    p /= p.sum()
    err = p - np.eye(len(U))[c]                 # NB04's p - y
    return v - lr * (U.T @ err), U - lr * np.outer(err, v)


def plot_shared_output_relay(lr=0.5):
    """Two softmax skip-gram training steps in a 2-D toy space, computed exactly: a step on
    the pair (king, throne), then a step on (queen, throne). Each step moves the center
    word's embedding and u_throne toward each other. The second panel also shows where
    queen's step would have ended if the first step had not moved u_throne."""
    out_words = ['throne', 'he', 'she', 'the']
    U0 = np.array([[0.2, -1.0], [1.0, 0.4], [-0.8, -0.5], [0.0, 0.9]])
    v_king, v_queen = np.array([1.1, 0.5]), np.array([-0.6, 1.1])
    throne = out_words.index('throne')
    v_king1, U1 = _softmax_step(v_king, U0, throne, lr)
    v_queen1, U2 = _softmax_step(v_queen, U1, throne, lr)
    v_queen_without, _ = _softmax_step(v_queen, U0, throne, lr)

    def arrow(ax, tip, color, lw=2.6, ls='-', start=(0, 0), z=3):
        ax.add_patch(FancyArrowPatch(start, tip, arrowstyle='-|>', mutation_scale=20, lw=lw,
                                     color=color, ls=ls, shrinkA=0, shrinkB=0, zorder=z))

    def label(ax, tip, text, color, dx=0.06, dy=0.06, size=15):
        ax.text(tip[0] + dx, tip[1] + dy, text, color=color, fontsize=size, fontweight='bold')

    def background(ax, U):
        for k, word in enumerate(out_words):
            if k != throne:
                arrow(ax, U[k], _light(OUTPUT_COLOR, 0.35), lw=1.4, z=1)
                label(ax, U[k], f'$u_{{{word}}}$', _light(OUTPUT_COLOR, 0.6), dx=0.03, dy=0.03,
                      size=13)

    with rc_context(BIG_FONTS):
        fig, axes = subplots(1, 2, figsize=(15, 7.4))

        ax = axes[0]
        background(ax, U1)
        arrow(ax, v_king, _light(INPUT_COLOR, 0.4), ls='--', lw=1.8)
        arrow(ax, U0[throne], _light(OUTPUT_COLOR, 0.4), ls='--', lw=1.8)
        arrow(ax, v_king1, INPUT_COLOR)
        arrow(ax, U1[throne], OUTPUT_COLOR)
        arrow(ax, v_queen, INPUT_COLOR)
        for old, new in ((v_king, v_king1), (U0[throne], U1[throne])):
            arrow(ax, new, 'black', lw=1.4, start=old, z=4)
        label(ax, v_king1, r'$v_{king}$', INPUT_COLOR, dy=-0.2)
        label(ax, v_king, 'before', _light(INPUT_COLOR, 0.7))
        label(ax, U1[throne], r'$u_{throne}$', OUTPUT_COLOR, dy=-0.06)
        label(ax, U0[throne], 'before', _light(OUTPUT_COLOR, 0.7), dx=-0.3, dy=-0.17)
        label(ax, v_queen, r'$v_{queen}$ (not changed)', INPUT_COLOR, dx=-0.5, dy=0.07)
        ax.set_title('Step 1: training pair (king, throne)\n'
                     r'$v_{king}$ moves toward $u_{throne}$, and $u_{throne}$ toward $v_{king}$')

        ax = axes[1]
        background(ax, U2)
        arrow(ax, v_queen, _light(INPUT_COLOR, 0.4), ls='--', lw=1.8)
        arrow(ax, v_king1, INPUT_COLOR)
        arrow(ax, U1[throne], _light(OUTPUT_COLOR, 0.4), ls='--', lw=1.8)
        arrow(ax, U2[throne], OUTPUT_COLOR)
        arrow(ax, U2[throne], 'black', lw=1.4, start=U1[throne], z=4)
        arrow(ax, v_queen_without, '#888888', lw=1.8, ls=':')
        arrow(ax, v_queen1, INPUT_COLOR)
        arrow(ax, v_queen_without, '#888888', lw=1.4, start=v_queen, z=4)
        arrow(ax, v_queen1, 'black', lw=1.4, start=v_queen, z=4)
        label(ax, v_queen, 'before', _light(INPUT_COLOR, 0.7))
        label(ax, v_queen1, r'$v_{queen}$', INPUT_COLOR, dx=0.06, dy=-0.12)
        label(ax, v_queen_without, 'if step 1 had\nnot happened', '#777777', dx=-0.62,
              dy=-0.32, size=13)
        label(ax, v_king1, r'$v_{king}$', INPUT_COLOR, dy=-0.2)
        label(ax, U2[throne], r'$u_{throne}$', OUTPUT_COLOR, dx=0.08, dy=-0.12)
        label(ax, U1[throne], 'before', _light(OUTPUT_COLOR, 0.7), dx=0.06, dy=-0.12)
        ax.set_title('Step 2, later: training pair (queen, throne)\n'
                     r'$v_{queen}$ and $u_{throne}$ move toward each other')

        for ax in axes:
            ax.axhline(0, color='#cccccc', lw=0.8, zorder=0)
            ax.axvline(0, color='#cccccc', lw=0.8, zorder=0)
            ax.set_xlim(-1.5, 1.7)
            ax.set_ylim(-1.3, 1.35)
            ax.set_aspect('equal')
            ax.set_xticks([])
            ax.set_yticks([])
        fig.suptitle(f'Two softmax training steps in a 2-D toy space (learning rate {lr}, '
                     'large so that the moves are visible)', fontsize=14, y=0.995)
        fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Large language models (Wednesday's notebook)
# ---------------------------------------------------------------------------


STEER_COLOR = '#D55E00'     # the added steering vector
STREAM_COLOR = '#555555'    # the residual stream


def plot_steering_diagram():
    """Schematic: a transformer as a residual stream that each block reads from and adds to,
    with steering adding c·v to the stream after one middle layer, at every token position.
    Right panel: the same addition as vector geometry for one token."""
    with rc_context(BIG_FONTS):
        fig, (ax, gx) = subplots(1, 2, figsize=(15, 5.4), gridspec_kw={'width_ratios': [2.6, 1]})

        y = 0.0
        ax.annotate('', (10.6, y), (-0.4, y), arrowprops=dict(arrowstyle='-|>', lw=5,
                                                              color=STREAM_COLOR, mutation_scale=30))
        ax.text(-0.5, y - 0.55, 'token\nembedding', ha='left', va='top', fontsize=13)
        ax.text(10.7, y, 'softmax over\nthe next token', ha='left', va='center', fontsize=13)
        ax.text(2.7, y - 0.25, 'residual stream\n(one vector per token)', ha='center', va='top',
                fontsize=13, color=STREAM_COLOR)

        def block(x, label):
            ax.add_patch(Rectangle((x - 0.45, 0.9), 0.9, 0.8, facecolor=_light(INPUT_COLOR, 0.2),
                                   edgecolor=INPUT_COLOR, lw=1.8, zorder=3))
            ax.text(x, 1.3, label, ha='center', va='center', fontsize=11, zorder=4)
            ax.annotate('', (x - 0.25, 0.9), (x - 0.25, y + 0.08),
                        arrowprops=dict(arrowstyle='-|>', color=INPUT_COLOR, lw=1.4))
            ax.annotate('', (x + 0.25, y + 0.08), (x + 0.25, 0.9),
                        arrowprops=dict(arrowstyle='-|>', color=INPUT_COLOR, lw=1.4))
            ax.text(x + 0.25, y + 0.02, '+', ha='center', va='center', fontsize=16,
                    fontweight='bold', color=INPUT_COLOR, zorder=5,
                    bbox=dict(boxstyle='circle,pad=0.05', facecolor='white', edgecolor=INPUT_COLOR))

        for x0, name in ((0.6, 'layer 1'), (4.2, 'layer ℓ'), (7.8, 'layer N')):
            block(x0, 'attn')
            block(x0 + 1.1, 'MLP')
            ax.text(x0 + 0.55, 1.95, name, ha='center', va='bottom', fontsize=13)
        for x in (3.2, 6.8):
            ax.text(x, 1.3, '⋯', ha='center', va='center', fontsize=22)

        xs = 6.15
        ax.annotate('', (xs, y - 0.08), (xs, -1.85 + 0.5),
                    arrowprops=dict(arrowstyle='-|>', color=STEER_COLOR, lw=3, mutation_scale=22))
        ax.text(xs, -1.45, r'$+\,c\,\mathbf{v}$', ha='center', va='top', fontsize=18,
                color=STEER_COLOR, fontweight='bold')
        ax.text(xs + 0.35, -1.95, 'steering: added after layer ℓ,\nat every token, on every step',
                ha='left', va='top', fontsize=12, color=STEER_COLOR)
        ax.set_xlim(-0.7, 12.4)
        ax.set_ylim(-2.8, 2.5)
        ax.axis('off')
        ax.set_title('A transformer is a residual stream that every block reads from and adds to',
                     fontsize=15)

        h = np.array([2.2, 0.7])
        cv = np.array([0.5, 1.6])
        for start, tip, color, lw, label, off in (
                ((0, 0), h, STREAM_COLOR, 2.6, r'$\mathbf{h}$', (0.05, -0.32)),
                (h, h + cv, STEER_COLOR, 2.6, r'$c\,\mathbf{v}$', (0.1, -0.1)),
                ((0, 0), h + cv, 'black', 2.2, r'$\mathbf{h} + c\,\mathbf{v}$', (-1.25, 0.05))):
            gx.add_patch(FancyArrowPatch(start, tip, arrowstyle='-|>', mutation_scale=20, lw=lw,
                                         color=color, shrinkA=0, shrinkB=0))
            mid = (np.array(start) + np.array(tip)) / 2
            gx.text(mid[0] + off[0], mid[1] + off[1], label, color=color, fontsize=16)
        gx.set_xlim(-0.3, 3.2)
        gx.set_ylim(-0.6, 2.7)
        gx.set_aspect('equal')
        gx.axis('off')
        gx.set_title('One token\'s vector after layer ℓ\n(schematic, 2 of d dimensions)',
                     fontsize=14)
        fig.tight_layout()
    return fig


def plot_steering_sweep(path='steering_qwen3_examples.json'):
    """The measured steering example: for each steering strength c, the fraction of 20
    continuations (5 prompts × 4 seeds) with a positive sentiment score, and their median
    perplexity under the unsteered model."""
    import json
    result = json.loads(open(path).read())
    rows = result['rows']
    c = [r['strength'] for r in rows]
    with rc_context(BIG_FONTS):
        fig, (a1, a2) = subplots(1, 2, figsize=(13, 4.6))
        a1.bar(c, [r['fraction_positive'] for r in rows], width=1.2, color=STEER_COLOR,
               edgecolor='black', lw=0.6)
        for x, r in zip(c, rows):
            a1.text(x, r['fraction_positive'] + 0.03, f"{round(r['fraction_positive'] * r['n'])} of {r['n']}",
                    ha='center', fontsize=12)
        a1.set_ylim(0, 1.15)
        a1.set_ylabel('fraction of continuations\nwith positive sentiment')
        a1.set_title('Effect: more positive')
        a2.plot(c, [r['median_perplexity'] for r in rows], 'o-', color=STREAM_COLOR, lw=2.2, ms=8)
        for x, r in zip(c, rows):
            a2.text(x, r['median_perplexity'] * 1.12, f"{r['median_perplexity']:.0f}", ha='center',
                    fontsize=12)
        a2.set_yscale('log')
        a2.set_ylim(2, 120)
        a2.set_ylabel('median perplexity\n(unsteered model; log scale)')
        a2.set_title('Cost: less fluent')
        for ax in (a1, a2):
            ax.set_xticks(c)
            ax.set_xlabel('steering strength $c$')
        fig.suptitle(f"Steering {result['model'].split('/')[-1]} toward positive sentiment, "
                     f"after layer {result['layer']} of {result['layers_total']}", fontsize=15)
        fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Building a transformer (final_week_03, Sections 1-8)
# ---------------------------------------------------------------------------


SKIP_COLOR = '#009E73'      # skip connections
BLOCK_COLOR = INPUT_COLOR   # blocks that read from and add to the stream
ATTN_COLOR = '#CC79A7'      # attention: connections between positions
POS_COLOR = '#E69F00'       # position vectors
HIGHLIGHT = '#D55E00'

# The session's example sentence, one token per word.
SENTENCE = ['the', 'dog', 'bit', 'the', 'man', 'so', 'the', 'one', 'who', 'got', 'hurt', 'was',
            'the']
SWAPPED = ['the', 'man', 'bit', 'the', 'dog', 'so', 'the', 'one', 'who', 'got', 'hurt', 'was',
           'the']
SHOWN = [0, 1, 2, 3, 4, None, 12]    # columns drawn in the grid figures (None = the ⋯ gap)


def _box(ax, x, y, w, h, text='', color=BLOCK_COLOR, fill=0.2, fontsize=12, dashed=False,
         lw=1.8, zorder=3, textcolor='black'):
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, facecolor=_light(color, fill),
                           edgecolor=color, lw=lw, linestyle='--' if dashed else '-',
                           zorder=zorder))
    if text:
        ax.text(x, y, text, ha='center', va='center', fontsize=fontsize, zorder=zorder + 1,
                color=textcolor)


def _arrow(ax, start, end, color='#555555', lw=1.6, style='-|>', scale=16, rad=0.0, alpha=1.0,
           zorder=2, ls='-'):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=scale, lw=lw,
                                 color=color, alpha=alpha, zorder=zorder, linestyle=ls,
                                 connectionstyle=f'arc3,rad={rad}', shrinkA=0, shrinkB=0))


def _plus(ax, x, y, color=BLOCK_COLOR, fontsize=15):
    ax.text(x, y, '+', ha='center', va='center', fontsize=fontsize, fontweight='bold',
            color=color, zorder=6,
            bbox=dict(boxstyle='circle,pad=0.08', facecolor='white', edgecolor=color))


# --- Section 1: skip connections ---------------------------------------------


def plot_skip_connection_network():
    """A tiny network, too shallow to need a skip connection: 2 inputs, two hidden layers of 2
    units, and 2 outputs, plus a skip connection that adds each input to the matching output:
    y = x + F(x)."""
    with rc_context(BIG_FONTS):
        fig, ax = subplots(figsize=(11, 5.2))
        cols = [0, 1.6, 3.2, 4.8]
        ys = [0.72, 0.28]
        names = [['$x_1$', '$x_2$'], ['', ''], ['', ''], ['$F_1$', '$F_2$']]
        for a, b in zip(cols[:-1], cols[1:]):
            for y0 in ys:
                for y1 in ys:
                    ax.plot([a, b], [y0, y1], color='#777777', lw=1.2, zorder=1)
        for c, labels in zip(cols, names):
            for y, lab in zip(ys, labels):
                ax.scatter([c], [y], s=900, facecolor='white', edgecolor='#333333', lw=2,
                           zorder=3)
                ax.text(c, y, lab, ha='center', va='center', fontsize=15, zorder=4)
        xp, xo = 6.0, 7.1
        for y, lab in zip(ys, ['$y_1$', '$y_2$']):
            _arrow(ax, (cols[-1] + 0.2, y), (xp - 0.17, y), color='#777777', lw=1.4)
            _plus(ax, xp, y, color=SKIP_COLOR, fontsize=17)
            _arrow(ax, (xp + 0.17, y), (xo - 0.2, y), color='#333333', lw=1.4)
            ax.scatter([xo], [y], s=900, facecolor='white', edgecolor='#333333', lw=2, zorder=3)
            ax.text(xo, y, lab, ha='center', va='center', fontsize=15, zorder=4)
        _arrow(ax, (cols[0], ys[0] + 0.07), (xp, ys[0] + 0.06), color=SKIP_COLOR, lw=2.6,
               rad=-0.25, scale=20)
        _arrow(ax, (cols[0], ys[1] - 0.07), (xp, ys[1] - 0.06), color=SKIP_COLOR, lw=2.6,
               rad=0.25, scale=20)
        ax.text(3.0, 1.33, 'skip connection: $x_1$ is added to $F_1$ (local derivative 1)',
                ha='center', va='bottom', color=SKIP_COLOR, fontsize=14)
        ax.text(3.0, -0.38, 'skip connection: $x_2$ is added to $F_2$', ha='center', va='top',
                color=SKIP_COLOR, fontsize=14)
        ax.text(2.4, 0.5, '$F(\\mathbf{x})$: the usual layers', ha='center', va='center',
                fontsize=13, color='#555555',
                bbox=dict(facecolor='white', edgecolor='none', alpha=0.85))
        ax.set_title('$\\mathbf{y} = \\mathbf{x} + F(\\mathbf{x})$: a network with a skip connection',
                     fontsize=16)
        ax.set_xlim(-0.6, 7.7)
        ax.set_ylim(-0.6, 1.55)
        ax.axis('off')
        fig.tight_layout()
    return fig


def _bus(ax, x, y, n, vertical=False, color='#333333'):
    """The bus-width mark: a short slash across a line that carries a vector, with its size."""
    d = 0.09
    if vertical:
        ax.plot([x - d, x + d], [y - d * 0.6, y + d * 0.6], color=color, lw=1.8, zorder=5)
        ax.text(x - 0.12, y + 0.02, n, ha='right', va='center', fontsize=13, color=color)
    else:
        ax.plot([x - d * 0.6, x + d * 0.6], [y - d, y + d], color=color, lw=1.8, zorder=5)
        ax.text(x, y + 0.14, n, ha='center', va='bottom', fontsize=13, color=color)


def plot_skip_connection_compact():
    """Section 1: the network of plot_skip_connection_network, drawn the compact way (left), and
    the same picture rotated to the vertical style of transformer diagrams (right). One line
    carries a whole vector; a dot is a copy; the + adds two vectors coordinate by coordinate."""
    with rc_context(BIG_FONTS):
        fig, (ax, bx) = subplots(1, 2, figsize=(15, 6.2), width_ratios=[2.15, 1])

        # Left: the same network as the figure above, compact.
        y = 0.0
        x_in, x_fork, x_box, x_plus, x_out = 0.0, 1.0, 3.3, 5.6, 6.7
        ax.text(x_in - 0.1, y, '$\\mathbf{x}$', ha='right', va='center', fontsize=18)
        ax.plot([x_in, x_fork], [y, y], color='#333333', lw=2.4, zorder=2)
        _bus(ax, 0.5, y, '2')
        ax.scatter([x_fork], [y], s=70, color=SKIP_COLOR, zorder=6)
        _arrow(ax, (x_fork, y), (x_box - 0.9, y), color='#333333', lw=2.4)
        _box(ax, x_box, y, 1.8, 0.62, '$F(\\mathbf{x})$\nthe usual layers', fontsize=13)
        _arrow(ax, (x_box + 0.9, y), (x_plus - 0.17, y), color='#333333', lw=2.4)
        _bus(ax, 4.7, y, '2')
        _plus(ax, x_plus, y, color=SKIP_COLOR, fontsize=17)
        _arrow(ax, (x_plus + 0.17, y), (x_out, y), color='#333333', lw=2.4)
        _bus(ax, 6.2, y, '2')
        ax.text(x_out + 0.1, y, '$\\mathbf{y}$', ha='left', va='center', fontsize=18)
        # the skip path: up from the fork, across, down into the +
        top = 0.95
        ax.plot([x_fork, x_fork, x_plus], [y, top, top], color=SKIP_COLOR, lw=2.8, zorder=2)
        _arrow(ax, (x_plus, top), (x_plus, y + 0.17), color=SKIP_COLOR, lw=2.8, scale=20)
        ax.text((x_fork + x_plus) / 2, top + 0.08, 'skip connection: a copy of $\\mathbf{x}$, '
                'no weights', ha='center', va='bottom', color=SKIP_COLOR, fontsize=14)
        # how each mark maps onto the figure above
        ax.text(x_fork - 0.12, 0.5, 'the dot = a copy:\n$\\mathbf{x}$ goes both ways',
                ha='right', va='center', fontsize=12.5, color='#555555')
        notes = [(0.4, y - 0.1, 'one line = a whole vector\n($x_1$ and $x_2$ above);\n'
                                '"/2" = 2 numbers'),
                 (x_box, y - 0.36, 'the box = all the\nlayers of units above'),
                 (x_plus, y - 0.2, '+ adds coordinate by coordinate:\n'
                                   '$y_1 = x_1 + F_1$,  $y_2 = x_2 + F_2$')]
        for xn, yn, txt in notes:
            ax.annotate(txt, xy=(xn, yn), xytext=(xn, -1.05), ha='center', va='top',
                        fontsize=12.5, color='#555555',
                        arrowprops=dict(arrowstyle='-', color='#999999', lw=1))
        ax.set_title('The same network, drawn compactly', fontsize=16)
        ax.set_xlim(-0.6, 7.3)
        ax.set_ylim(-2.0, 1.4)
        ax.axis('off')

        # Right: rotated to the vertical, transformer style.
        x = 0.0
        y_in, y_fork, y_plus, y_out = 0.0, 0.7, 3.0, 3.75
        bx.text(x, y_in - 0.1, '$\\mathbf{h}^{(\\ell)}$', ha='center', va='top', fontsize=17)
        bx.plot([x, x], [y_in, y_plus - 0.17], color=SKIP_COLOR, lw=5, zorder=2)
        _bus(bx, x, 0.35, '$d$', vertical=True)
        bx.scatter([x], [y_fork], s=90, color=SKIP_COLOR, zorder=6)
        _plus(bx, x, y_plus, color=SKIP_COLOR, fontsize=17)
        _arrow(bx, (x, y_plus + 0.17), (x, y_out), color=SKIP_COLOR, lw=5, scale=22)
        bx.text(x, y_out + 0.08, '$\\mathbf{h}^{(\\ell+1)}$', ha='center', va='bottom',
                fontsize=17)
        xb = 1.25
        bx.plot([x, xb], [y_fork, y_fork], color='#333333', lw=2.2, zorder=2)
        _arrow(bx, (xb, y_fork), (xb, 1.45), color='#333333', lw=2.2)
        _box(bx, xb, 1.85, 1.5, 0.8, '$F$: attention\nor MLP', fontsize=13)
        bx.plot([xb, xb], [2.25, y_plus], color='#333333', lw=2.2, zorder=2)
        _arrow(bx, (xb, y_plus), (x + 0.17, y_plus), color='#333333', lw=2.2)
        bx.text(xb + 0.1, y_fork - 0.12, 'read: a copy\n(normalized first)', ha='left', va='top', fontsize=12.5,
                color='#555555')
        bx.text(xb + 0.1, y_plus + 0.12, 'write: add back,\ncoordinate by\ncoordinate',
                ha='left', va='bottom', fontsize=12.5, color='#555555')
        bx.text(-0.2, 1.85, 'the residual\nstream:\nthe skip path', ha='right', va='center',
                fontsize=12.5, color=SKIP_COLOR)
        bx.set_title('Rotated: how transformer\ndiagrams draw it', fontsize=16)
        bx.set_xlim(-1.5, 2.9)
        bx.set_ylim(-0.75, 4.5)
        bx.axis('off')
        fig.tight_layout()
    return fig


DEPTH, WIDTH = 30, 8


def plain_network(depth):
    """Section 1's plain network, as in the notebook's code cell: 2 inputs, depth sigmoid layers
    of WIDTH units, one output score."""
    from torch import nn
    layers = [nn.Linear(2, WIDTH), nn.Sigmoid()]       # layer 1
    for _ in range(depth - 1):                         # layers 2 to depth, all alike
        layers += [nn.Linear(WIDTH, WIDTH), nn.Sigmoid()]
    layers.append(nn.Linear(WIDTH, 1))                 # output
    return nn.Sequential(*layers)


def skip_network(depth):
    """Section 1's network with skip connections: the same layers, but layers 2 to depth are
    ResidualBlocks, h + f(h)."""
    from torch import nn
    from final_week_transformer import ResidualBlock
    layers = [nn.Linear(2, WIDTH), nn.Sigmoid()]       # layer 1
    for _ in range(depth - 1):                         # layers 2 to depth: h + f(h)
        layers.append(ResidualBlock(WIDTH))
    layers.append(nn.Linear(WIDTH, 1))                 # output
    return nn.Sequential(*layers)


def depth_experiment(seed=0):
    """One backward pass through each of Section 1's 30-layer networks, plain and with skip
    connections, from the same starting weights and the same 200 training points (a sign
    pattern of two features, labels 0 and 1). Returns, for each network, the largest |slope|
    among each layer's weights, layers 1 to 30."""
    import torch
    from torch import nn
    from torch.nn.functional import binary_cross_entropy_with_logits
    g = torch.Generator().manual_seed(1)
    X = torch.randn(200, 2, generator=g)
    y = (X[:, 0] * X[:, 1] > 0).float()
    result = {}
    for name, build in (('plain', plain_network), ('with skips', skip_network)):
        torch.manual_seed(seed)                # the same starting weights for both
        net = build(DEPTH)
        loss = binary_cross_entropy_with_logits(net(X).squeeze(1), y)
        loss.backward()                        # backpropagation
        linears = [m for m in net.modules() if isinstance(m, nn.Linear)][:-1]   # layers 1-30
        result[name] = np.array([layer.weight.grad.abs().max().item() for layer in linears])
    return result


def plot_depth_demo_networks(show='both'):
    """Section 1's two 30-layer networks, drawn with layers 4-27 left out: plain (left) and
    with a skip connection around each hidden layer from layer 2 on (right). show='plain'
    draws only the left one."""
    panels = ['plain'] if show == 'plain' else ['plain', 'with skips']
    labels = ['in', '1', '2', '3', '⋯', '28', '29', '30', 'out']
    sizes = [2, WIDTH, WIDTH, WIDTH, 0, WIDTH, WIDTH, WIDTH, 1]
    with rc_context(BIG_FONTS):
        fig, axes = subplots(1, len(panels), figsize=(8.5 * len(panels), 5.6), squeeze=False)
        for ax, name in zip(axes[0], panels):
            xs = np.arange(len(labels), dtype=float)
            ys = [np.linspace(0.85, 0.15, n) if n > 1 else np.array([0.5]) for n in sizes]
            for k in range(len(labels) - 1):
                if sizes[k] == 0 or sizes[k + 1] == 0:
                    for y in ys[k] if sizes[k] else ys[k + 1]:
                        x0 = xs[k] if sizes[k] else xs[k + 1]
                        ax.plot([x0, x0 + (0.3 if sizes[k] else -0.3)], [y, y], color='#999999',
                                lw=0.8, ls=':')
                    continue
                for y0 in ys[k]:
                    for y1 in ys[k + 1]:
                        ax.plot([xs[k], xs[k + 1]], [y0, y1], color='#999999', lw=0.4, alpha=0.6,
                                zorder=1)
            for k, n in enumerate(sizes):
                if n == 0:
                    ax.text(xs[k], 0.5, '⋯', ha='center', va='center', fontsize=26)
                    continue
                ax.scatter(np.full(n, xs[k]), ys[k], s=70, facecolor='white', edgecolor='#333333',
                           lw=1.4, zorder=3)
                ax.text(xs[k], 0.03, labels[k], ha='center', va='top', fontsize=13)
            ax.text(xs[4], 0.03, '4–27', ha='center', va='top', fontsize=11, color='#555555')
            _box(ax, xs[-1] + 0.9, 0.5, 0.7, 0.16, 'loss', color='#555555', fontsize=13)
            _arrow(ax, (xs[-1] + 0.1, 0.5), (xs[-1] + 0.55, 0.5), color='#555555', lw=1.2)
            if name == 'with skips':
                for k in (2, 3, 5, 6, 7):
                    start = xs[k - 1] if sizes[k - 1] else xs[k - 1] + 0.3
                    _arrow(ax, (start, 0.88), (xs[k] + 0.28, 0.955), color=SKIP_COLOR, lw=2,
                           rad=-0.45, scale=13)
                    _plus(ax, xs[k] + 0.32, 0.955, color=SKIP_COLOR, fontsize=11)
                ax.text(xs[4], 1.13, 'each hidden layer from 2 on: $\\mathbf{h} + \\sigma(W\\mathbf{h} + \\mathbf{b})$',
                        ha='center', va='bottom', fontsize=13, color=SKIP_COLOR)
            ax.text(xs[4], -0.1, 'hidden layer number', ha='center', va='top', fontsize=12,
                    color='#555555')
            ax.text(xs[4], -0.2, '←  backpropagation carries slopes this way', ha='center',
                    va='top', fontsize=13, color='#555555')
            ax.set_title(f'{name.capitalize()}: 30 sigmoid layers of 8 units', fontsize=15,
                         pad=28 if name == 'with skips' else 6)
            ax.set_xlim(-0.6, xs[-1] + 1.5)
            ax.set_ylim(-0.33, 1.2)
            ax.axis('off')
        fig.tight_layout()
    return fig


def plot_depth_demo_stacks():
    """Section 1's two 30-layer networks in the compact, vertical style of
    plot_skip_connection_compact's right panel: plain (left) and with a skip connection around
    every layer from 2 on (right). Each box is a whole layer of WIDTH sigmoid units; layers
    3-28 are left out."""
    rows = ['1', '2', None, '29', '30']      # None = the gap for layers 3-28
    ys = {lab: k + 1.0 for k, lab in enumerate(rows)}   # row height 1; 'in' at 0
    y_out, y_top = len(rows) + 1.0, len(rows) + 1.75
    bw, bh = 1.05, 0.42
    with rc_context(BIG_FONTS):
        fig, axes = subplots(1, 2, figsize=(14, 8.2))
        for ax, skips in zip(axes, [False, True]):
            xl = 0.0                                    # the main line
            ax.text(xl, -0.1, 'in', ha='center', va='top', fontsize=15)
            _arrow(ax, (xl, 0.0), (xl, ys['1'] - bh / 2), color='#333333', lw=2.2)
            _bus(ax, xl, 0.5, '2', vertical=True)
            _box(ax, xl, ys['1'], bw, bh, 'layer 1', fontsize=12.5)
            if skips:
                ax.text(xl - bw / 2 - 0.15, ys['1'], '2 → 8 numbers:\nno skip (sizes differ)',
                        ha='right', va='center', fontsize=11.5, color='#555555')
            prev = ys['1'] + bh / 2                     # top of the last thing drawn
            line = SKIP_COLOR if skips else '#333333'
            lw = 4.5 if skips else 2.2
            for lab in rows[1:]:
                if lab is None:                         # the gap
                    y = ys[None]
                    ax.plot([xl, xl], [prev, y - 0.3], color=line, lw=lw, zorder=2)
                    ax.text(xl, y, '⋮', ha='center', va='center', fontsize=22)
                    ax.text(xl + 0.35, y, 'layers 3–28', ha='left', va='center', fontsize=12,
                            color='#777777')
                    prev = y + 0.3
                    continue
                y = ys[lab]
                if not skips:
                    _arrow(ax, (xl, prev), (xl, y - bh / 2), color='#333333', lw=2.2)
                    _box(ax, xl, y, bw, bh, f'layer {lab}', fontsize=12.5)
                    prev = y + bh / 2
                else:
                    xb = 1.3                             # the layer sits beside the stream
                    y_fork, y_plus = y - 0.32, y + 0.32
                    ax.plot([xl, xl], [prev, y_plus - 0.15], color=SKIP_COLOR, lw=lw, zorder=2)
                    ax.scatter([xl], [y_fork], s=60, color=SKIP_COLOR, zorder=6)
                    ax.plot([xl, xb], [y_fork, y_fork], color='#333333', lw=1.8, zorder=2)
                    _arrow(ax, (xb, y_fork), (xb, y - bh / 2), color='#333333', lw=1.8,
                           scale=13)
                    _box(ax, xb, y, bw, bh, f'layer {lab}', fontsize=12.5)
                    ax.plot([xb, xb], [y + bh / 2, y_plus], color='#333333', lw=1.8, zorder=2)
                    _arrow(ax, (xb, y_plus), (xl + 0.13, y_plus), color='#333333', lw=1.8,
                           scale=13)
                    _plus(ax, xl, y_plus, color=SKIP_COLOR, fontsize=14)
                    prev = y_plus + 0.15
            _arrow(ax, (xl, prev), (xl, y_out - 0.2), color=line, lw=lw, scale=18)
            _bus(ax, xl, ys[None] + 0.45, '8', vertical=True)
            _box(ax, xl, y_out, 0.8, 0.4, 'out', color='#777777', fontsize=12.5)
            _arrow(ax, (xl + 0.4, y_out), (xl + 1.0, y_out), color='#555555', lw=1.6)
            _box(ax, xl + 1.4, y_out, 0.75, 0.4, 'loss', color='#777777', fontsize=12.5)
            # backpropagation runs from the loss down to layer 1
            ax.annotate('', xy=(-2.1, ys['1']), xytext=(-2.1, y_out),
                        arrowprops=dict(arrowstyle='-|>', color='#999999', lw=1.5))
            ax.text(-2.25, (ys['1'] + y_out) / 2, 'backpropagation carries slopes this way',
                    rotation=90, ha='right', va='center', fontsize=12, color='#777777')
            if skips:
                ax.text(xl - 0.25, ys['30'], 'the skip path:\na copy, no weights',
                        ha='right', va='center', fontsize=12, color=SKIP_COLOR)
                ax.text(xb + bw / 2 + 0.12, ys['2'], 'box: $\\sigma(W\\mathbf{h} + '
                        '\\mathbf{b})$\n+: adds $\\mathbf{h}$ back', ha='left', va='center',
                        fontsize=12, color='#555555')
            ax.set_title('With skips: 30 sigmoid layers of 8 units' if skips
                         else 'Plain: 30 sigmoid layers of 8 units', fontsize=15)
            ax.set_xlim(-3.3, 3.4)
            ax.set_ylim(-0.6, y_top)
            ax.axis('off')
        fig.tight_layout()
    return fig


def plot_gradient_norm_by_depth(show='both', seed=0):
    """Bar chart of depth_experiment(): the largest |slope| among each layer's weights after
    one backward pass, layers 1 to 30, on a log scale. show='plain' draws only the plain
    network."""
    result = depth_experiment(seed)
    names = ['plain'] if show == 'plain' else ['plain', 'with skips']
    colors = {'plain': '#555555', 'with skips': SKIP_COLOR}
    layers = np.arange(1, DEPTH + 1)
    width = 0.8 / len(names)
    with rc_context(BIG_FONTS):
        fig, ax = subplots(figsize=(14, 5))
        for k, name in enumerate(names):
            offset = (k - (len(names) - 1) / 2) * width
            ax.bar(layers + offset, result[name], width=width, color=colors[name],
                   label=name, edgecolor='none')
        ax.set_yscale('log')
        ax.set_xlabel('layer (1 = nearest the input, 30 = nearest the output)')
        ax.set_ylabel("largest |slope| among\nthe layer's weights (log scale)")
        ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
        ax.set_xlim(0.3, DEPTH + 0.7)
        ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1.0))
        firsts = ', '.join(f'{result[n][0]:.0e} ({n})' for n in names)
        ax.set_title('One backward pass: how large are the slopes that reach each layer?\n'
                     f'layer 1: {firsts}', fontsize=15)
        ax.grid(axis='y', alpha=0.3)
        fig.tight_layout()
    return fig


# --- Section 2: the residual stream ------------------------------------------


def _stream(ax, x0, x1, y=0.0, lw=5):
    ax.annotate('', (x1, y), (x0, y), arrowprops=dict(arrowstyle='-|>', lw=lw, color=STREAM_COLOR,
                                                      mutation_scale=28))


def _stream_block(ax, x, label, y=0.0, norm=True, color=BLOCK_COLOR, top=1.3):
    """A block above the stream at x: reads (through a normalization box) and adds back."""
    _box(ax, x, top, 1.0, 0.7, label, color=color, fontsize=13)
    if norm:
        _box(ax, x - 0.28, (y + top - 0.35) / 2 + 0.05, 0.42, 0.28, 'norm', color='#777777',
             fill=0.12, fontsize=9)
        _arrow(ax, (x - 0.28, y + 0.08), (x - 0.28, (y + top - 0.35) / 2 - 0.09), color=color,
               lw=1.4, scale=12)
        _arrow(ax, (x - 0.28, (y + top - 0.35) / 2 + 0.19), (x - 0.28, top - 0.35), color=color,
               lw=1.4, scale=12)
    else:
        _arrow(ax, (x - 0.28, y + 0.08), (x - 0.28, top - 0.35), color=color, lw=1.4, scale=12)
    _arrow(ax, (x + 0.28, top - 0.35), (x + 0.28, y + 0.12), color=color, lw=1.4, scale=12)
    _plus(ax, x + 0.28, y, color=color)


def plot_residual_stream_build():
    """Section 2: a network made of residual blocks, redrawn as one channel (the residual
    stream) that each block reads from, through a normalization, and adds its output to."""
    with rc_context(BIG_FONTS):
        fig, ax = subplots(figsize=(14, 4.6))
        _stream(ax, -0.3, 10.2)
        xs = [1.6, 4.0, 8.0]
        for x, lab in zip(xs, ['$F^{(1)}$', '$F^{(2)}$', '$F^{(L)}$']):
            _stream_block(ax, x, lab)
        ax.text(6.0, 1.3, '⋯', ha='center', va='center', fontsize=26)
        for x, lab in zip([0.3, 2.9, 5.3, 9.3], ['$\\mathbf{h}^{(0)}$', '$\\mathbf{h}^{(1)}$',
                                                 '$\\mathbf{h}^{(2)}$', '$\\mathbf{h}^{(L)}$']):
            ax.text(x, -0.28, lab, ha='center', va='top', fontsize=17)
        ax.text(-0.3, 0.45, 'input', ha='left', fontsize=13)
        ax.text(10.3, 0.0, 'output', ha='left', va='center', fontsize=13)
        ax.text(5.0, -1.15, '$\\mathbf{h}^{(L)} = \\mathbf{h}^{(0)} + F^{(1)}(\\cdot) + F^{(2)}(\\cdot) + \\cdots + F^{(L)}(\\cdot)$',
                ha='center', va='top', fontsize=17)
        ax.text(5.0, -0.62, 'the residual stream: every block reads it and adds to it',
                ha='center', va='top', fontsize=13, color=STREAM_COLOR)
        ax.set_xlim(-0.5, 11.3)
        ax.set_ylim(-1.75, 1.9)
        ax.axis('off')
        fig.tight_layout()
    return fig


# --- Section 3: what surrounds the stack --------------------------------------


def plot_predictor_skeleton(show='unknown'):
    """Section 3: the residual stream from Section 2, with both ends open (show='unknown') or
    filled in with the embedding table and the output vectors + softmax (show='filled')."""
    filled = show == 'filled'
    with rc_context(BIG_FONTS):
        fig, ax = subplots(figsize=(15, 4.6))
        _stream(ax, 3.4, 10.9)
        for x, lab in zip([4.6, 6.7, 9.6], ['block 1', 'block 2', 'block $N$']):
            _stream_block(ax, x, lab, norm=False)
        ax.text(8.15, 1.3, '⋯', ha='center', va='center', fontsize=24)
        ax.text(7.15, -0.45, 'what we have: a vector of size $d$ in, a vector of size $d$ out',
                ha='center', va='top', fontsize=13, color=STREAM_COLOR)
        ax.text(-0.3, 0.0, '"The capital\nof France is"', ha='left', va='center', fontsize=14)
        left = ('embedding\ntable $W_{\\mathrm{in}}$\n(one row\nper token)' if filled
                else '?')
        right = ('output vectors\n$W_{\\mathrm{out}}$ (one dot\nproduct per\ntoken) → softmax'
                 if filled else '?')
        _box(ax, 2.35, 0.0, 1.8, 1.5, left, color=INPUT_COLOR, dashed=not filled,
             fill=0.15 if filled else 0.0, fontsize=11 if filled else 40)
        _box(ax, 12.2, 0.0, 2.0, 1.6, right, color=OUTPUT_COLOR, dashed=not filled,
             fill=0.15 if filled else 0.0, fontsize=11 if filled else 40)
        _arrow(ax, (1.45, 0.0), (1.45 + 0.0, 0.0))
        _arrow(ax, (1.3, 0.0), (1.42, 0.0), color='#555555')
        _arrow(ax, (3.25, 0.0), (3.4, 0.0), color='#555555')
        if not filled:
            ax.text(2.35, -0.95, 'text → vectors?', ha='center', va='top', fontsize=13,
                    color=INPUT_COLOR)
            ax.text(12.2, -0.95, 'vector → next token?', ha='center', va='top', fontsize=13,
                    color=OUTPUT_COLOR)
        _arrow(ax, (13.2, 0.0), (13.6, 0.0), color='#555555')
        ax.text(13.7, 0.0, '"Paris"\n(probability' + (')' if filled else '?)'),
                ha='left', va='center', fontsize=14)
        ax.set_xlim(-0.4, 15.4)
        ax.set_ylim(-1.4, 1.9)
        ax.axis('off')
        fig.tight_layout()
    return fig


def _token_label(ax, x, y, k, fontsize=14, color='black', weight='normal'):
    if k is None:
        ax.text(x, y, '⋯', ha='center', va='center', fontsize=22)
        return
    ax.text(x, y, f'{SENTENCE[k]}', ha='center', va='top', fontsize=fontsize, color=color,
            fontweight=weight)
    ax.text(x, y - 0.42, f'$x_{{{k + 1}}}$', ha='center', va='top', fontsize=fontsize - 1,
            color=color)


def plot_stream_grid(attention=False):
    """Section 3: one residual stream per position. Columns are the positions of the example
    sentence (positions 6-12 left out); each column runs the same blocks (same color, same
    weights) and predicts the next token at its top. One vector, h_5^(2), is highlighted. With
    attention=True, the attention connections from each column to earlier columns are added."""
    levels = [0, 1, 2, 3, 4]         # embedding, layer 1, layer 2, ⋯, layer N
    names = ['', 'layer 1', 'layer 2', '⋮', 'layer $N$']
    nexts = ['dog', 'bit', 'the', 'man', 'so', None, '?']
    with rc_context(BIG_FONTS):
        fig, ax = subplots(figsize=(15, 8.2))
        xs = np.arange(len(SHOWN)) * 1.9
        ylev = np.array([0.0, 1.4, 2.8, 3.9, 5.0])
        for x, k, nxt in zip(xs, SHOWN, nexts):
            if k is None:
                for y in ylev:
                    ax.text(x, y, '⋯', ha='center', va='center', fontsize=22)
                continue
            ax.annotate('', (x, 5.85), (x, -0.25), arrowprops=dict(arrowstyle='-|>', lw=3,
                        color=STREAM_COLOR, mutation_scale=20), zorder=1)
            _box(ax, x, 0.0, 1.2, 0.5, 'embedding', color=INPUT_COLOR, fontsize=11)
            for lev in (1, 2, 4):
                _box(ax, x + 0.35, ylev[lev] - 0.55, 0.62, 0.42, '', color=BLOCK_COLOR, fill=0.35,
                     zorder=2)
                ax.scatter([x], [ylev[lev]], s=110, color=STREAM_COLOR, zorder=4)
            ax.text(x, 3.9, '⋮', ha='center', va='center', fontsize=20)
            ax.text(x, 6.0, f'→ {nxt}', ha='center', va='bottom', fontsize=14,
                    color=OUTPUT_COLOR, fontweight='bold' if nxt == '?' else 'normal')
            _token_label(ax, x, -0.45, k)
        for lev in (1, 2, 4):
            ax.text(xs[0] - 1.25, ylev[lev] - 0.3, names[lev], ha='right', va='center',
                    fontsize=13, color=BLOCK_COLOR)
        ax.text(xs[0] - 1.25, 6.15, 'predicts', ha='right', va='center', fontsize=13,
                color=OUTPUT_COLOR)
        hx, hy = xs[4], ylev[2]
        ax.scatter([hx], [hy], s=260, color=HIGHLIGHT, zorder=5)
        ax.annotate('$\\mathbf{h}_5^{(2)}$: position 5 ("man"),\nafter layer 2', (hx, hy),
                    (hx + 0.55, hy + 0.75), fontsize=14, color=HIGHLIGHT, zorder=6,
                    bbox=dict(facecolor='white', edgecolor='none', alpha=0.9),
                    arrowprops=dict(arrowstyle='-', color=HIGHLIGHT))
        if not attention:
            for x in xs[:-1] + 0.95:
                ax.plot([x, x], [-0.2, 5.8], color='#999999', lw=1.2, ls='--', zorder=0)
            ax.text(xs[1] + 0.95, 6.75, 'no connection yet between columns', ha='center',
                    va='bottom', fontsize=13, color='#777777')
            title = 'One residual stream per position, the same blocks (same weights) in every column'
        else:
            src = [x for x, k in zip(xs, SHOWN) if k is not None]
            for x in src[:-1]:
                _arrow(ax, (x, ylev[1]), (xs[-1] + 0.05, ylev[2] - 0.55), color=ATTN_COLOR,
                       lw=1.5, rad=-0.15, alpha=0.85, scale=11)
            for j in range(1, 5):
                for x in src[:j]:
                    _arrow(ax, (x, ylev[1]), (src[j] + 0.05, ylev[2] - 0.55), color=ATTN_COLOR,
                           lw=0.8, rad=-0.3, alpha=0.3, scale=7)
            ax.text(xs[3], 6.75, 'attention in layer 2: each position reads from earlier positions '
                    '(dark: the last column)', ha='center', va='bottom', fontsize=13,
                    color=ATTN_COLOR)
            title = 'Attention connects the columns'
        ax.set_title(title, fontsize=15, pad=34)
        ax.set_xlim(xs[0] - 2.6, xs[-1] + 1.2)
        ax.set_ylim(-1.5, 7.0)
        ax.axis('off')
        fig.tight_layout()
    return fig


# --- Section 4: depending on earlier tokens ------------------------------------


def plot_prefix_dependence(highlight=None):
    """Section 4: the example sentence and its swap (dog and man exchanged), with arrows from
    every token into the prediction at the blank. highlight='order' marks the swapped tokens."""
    with rc_context(BIG_FONTS):
        fig, ax = subplots(figsize=(16, 5.6))
        for row, (words, answer, y) in enumerate(((SENTENCE, 'man', 2.3), (SWAPPED, 'dog', 0.0))):
            xs = np.arange(len(words) + 1) * 1.05
            for k, (x, w) in enumerate(zip(xs, words)):
                swapped = highlight == 'order' and k in (1, 4)
                _box(ax, x, y, 0.92, 0.5, w, color=HIGHLIGHT if swapped else '#777777',
                     fill=0.35 if swapped else 0.08, fontsize=14)
                ax.text(x, y - 0.32, f'$x_{{{k + 1}}}$', ha='center', va='top', fontsize=12,
                        color='#555555')
                _arrow(ax, (x, y + 0.27), (xs[-1] - 0.1, y + 0.3), color=ATTN_COLOR, lw=1.0,
                       rad=-0.18 if k < 12 else 0, alpha=0.55, scale=9)
            _box(ax, xs[-1], y, 0.92, 0.5, '?', color=OUTPUT_COLOR, fill=0.0, dashed=True,
                 fontsize=16)
            ax.text(xs[-1] + 0.6, y, f'correct: "{answer}"', ha='left', va='center', fontsize=14,
                    color=OUTPUT_COLOR)
        if highlight == 'order':
            ax.text(6.8, -1.0, 'same tokens, different order, different answers', ha='center',
                    va='top', fontsize=14, color=HIGHLIGHT)
        else:
            ax.text(6.8, -1.0, 'the prediction at the blank needs the earlier tokens',
                    ha='center', va='top', fontsize=14, color=ATTN_COLOR)
        ax.set_xlim(-0.6, 17.5)
        ax.set_ylim(-1.5, 4.4)
        ax.axis('off')
        fig.tight_layout()
    return fig


def plot_rnn_unrolled(attention=False):
    """Section 4: a recurrent network unrolled over the example sentence (positions 6-12 left
    out). The same network (same weights) runs once per position, passing a state vector to the
    right and predicting the next token. attention=True adds Bahdanau-style connections from the
    last position back to every earlier one."""
    nexts = ['dog', 'bit', 'the', 'man', 'so', None, '?']
    with rc_context(BIG_FONTS):
        fig, ax = subplots(figsize=(15, 5.4))
        xs = np.arange(len(SHOWN)) * 2.0
        for i, (x, k, nxt) in enumerate(zip(xs, SHOWN, nexts)):
            if k is None:
                ax.text(x, 1.0, '⋯', ha='center', va='center', fontsize=24)
                continue
            _box(ax, x, 1.0, 1.1, 0.8, 'RNN', color=BLOCK_COLOR, fontsize=13)
            _arrow(ax, (x, -0.05), (x, 0.58), color='#555555')
            _token_label(ax, x, -0.12, k, color=HIGHLIGHT if k == 1 else 'black',
                         weight='bold' if k == 1 else 'normal')
            _arrow(ax, (x, 1.42), (x, 2.0), color=OUTPUT_COLOR)
            ax.text(x, 2.05, f'→ {nxt}', ha='center', va='bottom', fontsize=14, color=OUTPUT_COLOR)
        for i in range(len(xs) - 1):
            last = i == len(xs) - 2
            _arrow(ax, (xs[i] + 0.57, 1.0), (xs[i + 1] - 0.57, 1.0),
                   color=HIGHLIGHT if last else STREAM_COLOR, lw=3.2 if last else 2.2, scale=18)
            if SHOWN[i] is not None and not last:
                ax.text((xs[i] + xs[i + 1]) / 2, 1.12, '$\\mathbf{s}$', ha='center', va='bottom',
                        fontsize=13, color=STREAM_COLOR)
        ax.text((xs[-2] + xs[-1]) / 2, 0.8, 'the only\npath in', ha='center', va='top',
                fontsize=12, color=HIGHLIGHT)
        if attention:
            for x in xs[:-2]:
                if x == xs[SHOWN.index(None)]:
                    continue
                _arrow(ax, (xs[-1] - 0.3, 1.42), (x + 0.2, 1.42), color=ATTN_COLOR, lw=1.4,
                       rad=0.25, alpha=0.8, scale=12)
            ax.set_title('RNN plus attention: the last position also looks back at every earlier state',
                         fontsize=15, color=ATTN_COLOR, pad=20)
        else:
            ax.set_title('A recurrent network: one state vector $\\mathbf{s}$, updated once per token; '
                         '"dog" reaches the blank only after 11 updates', fontsize=15, pad=20)
        ax.set_xlim(-1.0, xs[-1] + 1.0)
        ax.set_ylim(-1.1, 2.9 if not attention else 3.6)
        ax.axis('off')
        fig.tight_layout()
    return fig


# --- Section 5: attention -------------------------------------------------------


def toy_attention_inputs():
    """Section 5's hand-set toy vectors for the example sentence: H (13 x 4, one row per
    position), and the query, key and value maps W_Q, W_K, W_V (4 x 4 each). The four
    features are hand-chosen meanings: (article, noun, verb, injury). Returned as torch
    tensors. These are illustrative values, not learned ones."""
    import torch
    rows = {'the': [1, 0, 0, 0], 'dog': [0, 1, 0, 0], 'bit': [0, 0, 1, 0.3],
            'man': [0, 1, 0, 0], 'so': [0.3, 0, 0, 0], 'one': [0, 0.5, 0, 0],
            'who': [0.3, 0, 0, 0], 'got': [0, 0, 0.4, 0], 'hurt': [0, 0, 0.3, 1],
            'was': [0, 0, 0.4, 0]}
    H = torch.tensor([rows[w] for w in SENTENCE], dtype=torch.float32)
    # W_Q[a, b]: how strongly a reader with feature a looks for a position with feature b.
    W_Q = torch.tensor([[0, 4, 0, 0],      # an article looks for a noun
                        [0, 0, 1, 0],      # a noun looks for a verb
                        [0, 2, 0, 0],      # a verb looks for a noun
                        [0, 0, 6, 0]],     # an injury word looks for a verb (what caused it)
                       dtype=torch.float32)
    W_K = torch.eye(4)
    W_V = torch.eye(4)
    return H, W_Q, W_K, W_V


def toy_attention(H, W_Q, W_K, W_V, causal=False):
    """Single-head attention on the rows of H, as in Section 5's code cell. Returns the
    scores s_ij and the weights alpha_ij (both 13 x 13) and the output (13 x 4)."""
    q, k, v = H @ W_Q, H @ W_K, H @ W_V
    scores = q @ k.T / k.shape[1] ** 0.5
    if causal:
        import torch
        later = torch.triu(torch.ones(len(H), len(H), dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(later, float('-inf'))
    alpha = scores.softmax(dim=-1)
    return scores, alpha, alpha @ v


def plot_attention_pair():
    """Section 5: one pair of 2-D vectors, h_i ("hurt") and h_j ("bit"). Left: scored with a
    plain dot product, h_i scores higher with itself than with h_j. Right: after a query map
    W_Q and a key map W_K, the query of "hurt" lines up with the key of "bit"."""
    h_i, h_j = np.array([0.25, 1.0]), np.array([1.0, 0.15])
    t = np.arctan2(h_i[1], h_i[0]) - np.arctan2(h_j[1], h_j[0])
    t = 0.85 * t                       # rotate most of the way, so both vectors stay visible
    W_Q = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])   # q = h @ W_Q: rotate by -t
    W_K = np.eye(2)
    q_i, k_j = h_i @ W_Q, h_j @ W_K
    with rc_context(BIG_FONTS):
        fig, (a1, a2) = subplots(1, 2, figsize=(13, 5.6))
        for ax, (u, ulab), (w, wlab), title, lines in (
                (a1, (h_i, '$\\mathbf{h}_i$ ("hurt")'), (h_j, '$\\mathbf{h}_j$ ("bit")'),
                 'Plain dot product',
                 [f'$\\mathbf{{h}}_i \\cdot \\mathbf{{h}}_j$ = {h_i @ h_j:.2f}',
                  f'$\\mathbf{{h}}_i \\cdot \\mathbf{{h}}_i$ = {h_i @ h_i:.2f}  (itself: higher)',
                  f'$\\mathbf{{h}}_j \\cdot \\mathbf{{h}}_i$ = {h_j @ h_i:.2f}  (symmetric)']),
                (a2, (q_i, '$\\mathbf{q}_i = \\mathbf{h}_i W_Q$'), (k_j, '$\\mathbf{k}_j = \\mathbf{h}_j W_K$'),
                 'After the query and key maps',
                 [f'$s_{{ij}} = \\mathbf{{q}}_i \\cdot \\mathbf{{k}}_j$ = {q_i @ k_j:.2f}',
                  f'$\\mathbf{{q}}_i \\cdot \\mathbf{{k}}_i$ = {q_i @ (h_i @ W_K):.2f}  (itself: lower)',
                  f'$\\mathbf{{q}}_j \\cdot \\mathbf{{k}}_i$ = {(h_j @ W_Q) @ (h_i @ W_K):.2f}  (not symmetric)'])):
            for vec, lab, color, dy in ((u, ulab, ATTN_COLOR, 0.12), (w, wlab, BLOCK_COLOR, -0.2)):
                ax.add_patch(FancyArrowPatch((0, 0), vec, arrowstyle='-|>', mutation_scale=20,
                                             lw=2.6, color=color, shrinkA=0, shrinkB=0))
                ax.text(vec[0] + 0.04, vec[1] + dy, lab, color=color, fontsize=15)
            ax.text(-0.15, -0.3, '\n'.join(lines), ha='left', va='top', fontsize=14)
            ax.set_xlim(-0.2, 1.65)
            ax.set_ylim(-1.05, 1.3)
            ax.set_aspect('equal')
            ax.axhline(0, color='#cccccc', lw=0.8, zorder=0)
            ax.axvline(0, color='#cccccc', lw=0.8, zorder=0)
            ax.set_xticks([])
            ax.set_yticks([])
            for side in ax.spines.values():
                side.set_visible(False)
            ax.set_title(title, fontsize=15)
        a2.text(1.62, 1.25, f'$W_Q$ rotates by {np.degrees(t):.0f}° clockwise;\n$W_K$ leaves vectors alone\n(toy values)',
                ha='right', va='top', fontsize=12, color='#555555')
        fig.tight_layout()
    return fig


def _labels13():
    return [f'{w} ($x_{{{k + 1}}}$)' for k, w in enumerate(SENTENCE)]


def plot_attention_matrix(panel='scores'):
    """Section 5's attention pattern for the example sentence, from toy_attention_inputs()
    (no causal mask). panel='scores': the scores s_ij, with the (hurt, bit) entry boxed.
    panel='row': the weights alpha_ij for i = 11 ("hurt"), as bars. panel='weights': every
    alpha_ij as a heat map; rows are i (the reader), columns are j."""
    H, W_Q, W_K, W_V = toy_attention_inputs()
    scores, alpha, _ = toy_attention(H, W_Q, W_K, W_V)
    scores, alpha = scores.numpy(), alpha.numpy()
    labels = _labels13()
    with rc_context(BIG_FONTS):
        if panel == 'row':
            fig, ax = subplots(figsize=(14, 4.6))
            colors = [HIGHLIGHT if j == 2 else ATTN_COLOR for j in range(13)]
            ax.bar(np.arange(13), alpha[10], color=colors)
            for j, a in enumerate(alpha[10]):
                ax.text(j, a + 0.01, f'{a:.2f}', ha='center', va='bottom', fontsize=12)
            ax.set_xticks(np.arange(13))
            ax.set_xticklabels(labels, rotation=40, ha='right')
            ax.set_ylabel('$\\alpha_{11,j}$')
            ax.set_ylim(0, alpha[10].max() * 1.25)
            ax.set_title('Row 11 ("hurt") after the softmax: how much of each position\'s value '
                         'is added to position 11 (the weights sum to 1)', fontsize=14)
            fig.tight_layout()
            return fig
        fig, ax = subplots(figsize=(10.5, 9))
        data = scores if panel == 'scores' else alpha
        im = ax.imshow(data, cmap='Purples')
        for i in range(13):
            for j in range(13):
                ax.text(j, i, f'{data[i, j]:.1f}' if panel == 'scores' else f'{data[i, j]:.2f}',
                        ha='center', va='center', fontsize=9,
                        color='white' if data[i, j] > 0.6 * data.max() else 'black')
        ax.set_xticks(np.arange(13))
        ax.set_yticks(np.arange(13))
        ax.set_xticklabels(labels, rotation=50, ha='right', fontsize=12)
        ax.set_yticklabels(labels, fontsize=12)
        ax.set_xlabel('$j$: the position being read from', fontsize=14)
        ax.set_ylabel('$i$: the position being updated (the reader)', fontsize=14)
        ax.add_patch(Rectangle((2 - 0.5, 10 - 0.5), 1, 1, fill=False, edgecolor=HIGHLIGHT, lw=3))
        if panel == 'scores':
            ax.set_title('Scores $s_{ij} = \\mathbf{q}_i \\cdot \\mathbf{k}_j / \\sqrt{d_k}$\n'
                         '(hand-set toy vectors, $d_k = 4$, no causal mask)', fontsize=14)
        else:
            for i in (0, 3, 6, 12):
                ax.add_patch(Rectangle((-0.5, i - 0.5), 13, 1, fill=False, edgecolor='#333333',
                                       lw=1.6, ls='--'))
            ax.set_title('Attention weights $\\alpha_{ij}$ (softmax of each row)\n'
                         'dashed: the four rows for "the"', fontsize=14)
        fig.colorbar(im, ax=ax, shrink=0.75)
        fig.tight_layout()
    return fig


def plot_attention_scaling(trials=2000, n_keys=13, seed=0):
    """Section 5: for random queries and keys with independent mean-0, variance-1 entries, the
    average largest softmax weight among n_keys keys, as d_k grows, with and without dividing
    the scores by sqrt(d_k)."""
    rng = np.random.default_rng(seed)
    dims = 2 ** np.arange(0, 11)
    curves = {'scores $\\mathbf{q}\\cdot\\mathbf{k}$': [], 'scores $\\mathbf{q}\\cdot\\mathbf{k}/\\sqrt{d_k}$': []}
    for d in dims:
        q = rng.standard_normal((trials, 1, d))
        k = rng.standard_normal((trials, n_keys, d))
        s = (q * k).sum(-1)
        for name, scale in zip(curves, (1.0, np.sqrt(d))):
            z = s / scale
            z = z - z.max(1, keepdims=True)
            p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
            curves[name].append(p.max(1).mean())
    with rc_context(BIG_FONTS):
        fig, ax = subplots(figsize=(11, 5))
        for (name, vals), color in zip(curves.items(), ('#555555', ATTN_COLOR)):
            ax.plot(dims, vals, 'o-', color=color, lw=2.4, ms=7, label=name)
        ax.axhline(1 / n_keys, color='#999999', ls=':', lw=1.2)
        ax.text(dims[-1], 1 / n_keys + 0.02, f'all equal (1/{n_keys})', ha='right', fontsize=12,
                color='#777777')
        ax.set_xscale('log', base=2)
        ax.set_xticks(dims)
        ax.set_xticklabels([str(d) for d in dims])
        ax.set_xlabel('$d_k$ (length of the query and key vectors)')
        ax.set_ylabel('average largest weight')
        ax.set_ylim(0, 1.05)
        ax.legend(loc='center right')
        ax.set_title(f'Softmax over {n_keys} random scores: without the scale, the largest weight '
                     'approaches 1 (nearly one-hot)', fontsize=14)
        ax.grid(alpha=0.3)
        fig.tight_layout()
    return fig


# --- Section 6: position ----------------------------------------------------------


def show_permutation_equivariance():
    """Section 6: toy attention (Section 5's vectors, no position information) on the example
    sentence and on its swap. Returns a table of the output vector at the blank's position
    (13) and at "dog" in each sentence: identical across the two sentences."""
    import pandas as pd
    import torch
    H, W_Q, W_K, W_V = toy_attention_inputs()
    rows = {}
    for name, words in (('the dog bit the man ...', SENTENCE), ('the man bit the dog ...', SWAPPED)):
        order = [SENTENCE.index(w) if w != 'the' else 0 for w in words]
        Hs = H[order]
        _, _, out = toy_attention(Hs, W_Q, W_K, W_V)
        dog = words.index('dog')
        rows[(name, f'position 13 ("the", the blank)')] = out[12].numpy().round(3)
        rows[(name, f'"dog" (position {dog + 1})')] = out[dog].numpy().round(3)
    table = pd.DataFrame(rows).T
    table.columns = ['article', 'noun', 'verb', 'injury']
    table.index.names = ['sentence', 'output vector at']
    return table


def plot_position_vectors():
    """Section 6: the token "the" at positions 1, 4, 7 and 13. Left: its vector before adding
    position information, the same point four times. Right: token vector plus a position
    vector (toy 2-D values), four different points."""
    e = np.array([1.0, 0.6])
    positions = [1, 4, 7, 13]
    P = {1: np.array([0.45, -0.3]), 4: np.array([-0.45, 0.35]), 7: np.array([0.5, 0.45]),
         13: np.array([-0.5, -0.3])}
    with rc_context(BIG_FONTS):
        fig, (a1, a2) = subplots(1, 2, figsize=(13, 5.4))
        a1.add_patch(FancyArrowPatch((0, 0), e, arrowstyle='-|>', mutation_scale=20, lw=2.6,
                                     color=INPUT_COLOR, shrinkA=0, shrinkB=0))
        a1.scatter(*e, s=140, color=INPUT_COLOR, zorder=3)
        a1.text(e[0] + 0.08, e[1] + 0.1, '"the" at positions\n1, 4, 7 and 13:\none point',
                fontsize=14, color=INPUT_COLOR)
        a1.set_title('Token embedding only: $\\mathbf{h}_i^{(0)} = \\mathbf{e}_{x_i}$', fontsize=15)
        a2.add_patch(FancyArrowPatch((0, 0), e, arrowstyle='-|>', mutation_scale=20, lw=2.0,
                                     color=_light(INPUT_COLOR, 0.6), shrinkA=0, shrinkB=0))
        for p in positions:
            tip = e + P[p]
            a2.add_patch(FancyArrowPatch(e, tip, arrowstyle='-|>', mutation_scale=16, lw=2.0,
                                         color=POS_COLOR, shrinkA=0, shrinkB=0))
            a2.scatter(*tip, s=120, color='black', zorder=3)
            left = P[p][0] < 0
            a2.text(tip[0] + (-0.07 if left else 0.07), tip[1] + 0.05, f'"the" at {p}',
                    fontsize=13, ha='right' if left else 'left')
        a2.text(e[0] + 0.12, e[1] - 0.05, '$\\mathbf{e}_{\\mathrm{the}}$', ha='left', va='center',
                fontsize=15, color=INPUT_COLOR)
        a2.text(0.05, 1.75, 'orange: the position vectors $\\mathbf{p}_1, \\mathbf{p}_4, \\mathbf{p}_7, \\mathbf{p}_{13}$',
                fontsize=13, color=POS_COLOR)
        a2.set_title('Plus a position vector: $\\mathbf{h}_i^{(0)} = \\mathbf{e}_{x_i} + \\mathbf{p}_i$',
                     fontsize=15)
        for ax in (a1, a2):
            ax.set_xlim(-0.2, 2.1)
            ax.set_ylim(-0.3, 1.9)
            ax.set_aspect('equal')
            ax.axhline(0, color='#cccccc', lw=0.8, zorder=0)
            ax.axvline(0, color='#cccccc', lw=0.8, zorder=0)
            ax.set_xticks([])
            ax.set_yticks([])
            for side in ax.spines.values():
                side.set_visible(False)
        fig.suptitle('Toy 2-D values, 2 of $d$ dimensions', fontsize=13, color='#555555', y=0.04)
        fig.tight_layout()
    return fig


# --- Section 8: the assembled model ----------------------------------------------


def plot_transformer_assembled():
    """Section 8: the whole design for one position (column), with two earlier columns faded,
    each part labeled with the section that motivated it."""
    with rc_context(BIG_FONTS):
        fig, ax = subplots(figsize=(14, 10))
        for xn in (-2.9, -4.9):
            ax.annotate('', (xn, 8.4), (xn, 1.0), arrowprops=dict(arrowstyle='-|>', lw=3,
                        color=_light(STREAM_COLOR, 0.35), mutation_scale=18))
            ax.text(xn, 0.75, 'earlier\nposition', ha='center', va='top', fontsize=12,
                    color='#999999')
        ax.annotate('', (0, 8.6), (0, 1.05), arrowprops=dict(arrowstyle='-|>', lw=4,
                    color=STREAM_COLOR, mutation_scale=22), zorder=1)
        _box(ax, -1.15, 0.3, 2.0, 0.6, 'token embedding $\\mathbf{e}_{x_i}$', color=INPUT_COLOR,
             fontsize=11)
        _box(ax, 1.15, 0.3, 2.0, 0.6, 'position vector $\\mathbf{p}_i$', color=POS_COLOR,
             fontsize=11)
        _arrow(ax, (-1.15, 0.6), (-0.15, 1.0), color=INPUT_COLOR, lw=1.4, scale=12)
        _arrow(ax, (1.15, 0.6), (0.15, 1.0), color=POS_COLOR, lw=1.4, scale=12)
        _plus(ax, 0, 1.05, color='#555555')
        ax.text(0, -0.15, 'token $x_i$ at position $i$', ha='center', va='top', fontsize=13)

        def branch(y0, text, color):
            _arrow(ax, (0.05, y0), (0.8, y0), color=color, lw=1.4, scale=12)
            _box(ax, 1.05, y0, 0.5, 0.32, 'norm', color='#777777', fill=0.12, fontsize=9)
            _arrow(ax, (1.3, y0), (1.75, y0), color=color, lw=1.4, scale=12)
            _box(ax, 2.45, y0, 1.4, 0.55, text, color=color, fontsize=13)
            _arrow(ax, (2.45, y0 + 0.28), (0.15, y0 + 0.8), color=color, lw=1.4, scale=12,
                   rad=0.25)
            _plus(ax, 0, y0 + 0.8, color=color)

        branch(2.0, 'attention', ATTN_COLOR)
        branch(3.6, 'MLP', BLOCK_COLOR)
        for xn in (-2.9, -4.9):
            _arrow(ax, (xn + 0.05, 1.7), (1.75, 1.85), color=ATTN_COLOR, lw=1.2, rad=0.12,
                   alpha=0.6, scale=10)
        ax.add_patch(Rectangle((-0.45, 1.5), 3.85, 3.2, fill=False, edgecolor='#333333', lw=1.4,
                               ls='--'))
        ax.text(3.5, 4.55, '× $N$ layers', ha='left', va='top', fontsize=14)
        ax.text(0, 5.15, '⋮', ha='center', va='center', fontsize=22)
        _box(ax, 0, 5.9, 1.0, 0.4, 'norm', color='#777777', fill=0.12, fontsize=11)
        _box(ax, 0, 6.8, 2.6, 0.55, 'output vectors $W_{\\mathrm{out}}$', color=OUTPUT_COLOR,
             fontsize=12)
        _box(ax, 0, 7.65, 1.4, 0.45, 'softmax', color=OUTPUT_COLOR, fontsize=12)
        ax.text(0, 8.75, 'probability of each candidate for $x_{i+1}$', ha='center',
                va='bottom', fontsize=13, color=OUTPUT_COLOR)
        notes = [(0.3, '§3, §6: token embedding + position vector'),
                 (2.0, '§5: attention, reads earlier positions'),
                 (2.8, '§1, §2: each block reads a normalized copy\nand adds back (the + nodes)'),
                 (3.6, '§7: MLP, inside this position only'),
                 (5.9, '§2: a final normalization'),
                 (7.2, '§3: output vectors and softmax')]
        for y, text in notes:
            ax.text(5.2, y, text, ha='left', va='center', fontsize=13, color='#333333')
        ax.set_xlim(-5.7, 10.5)
        ax.set_ylim(-0.6, 9.3)
        ax.axis('off')
        ax.set_title('The assembled transformer, for one position $i$', fontsize=15)
        fig.tight_layout()
    return fig
