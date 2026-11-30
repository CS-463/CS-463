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
