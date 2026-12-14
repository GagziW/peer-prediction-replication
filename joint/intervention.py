"""Private reporting codes. No API calls, fitting, or label-conditioned scoring."""
import json
from pathlib import Path
import numpy as np

L, SEED, BOOT, DRAWS = 10, 42, 2000, 512
I = np.arange(L)
RULES = dict(identity=I, pairs=2*(I//2), two=5*(I//5), cycle=(I+1)%L,
             constant=0*I, withhold=np.where(I < 5, I, -1))
NAMES = dict(identity="Identity", pairs="Five pairs", two="Two cells",
             cycle="Rotation", constant="Constant", withhold="Withhold F--J")


def _moments(x, y, weights=None):
    """Mean matches and joint validity within and across questions.

    x,y shape [draws, agents, replicates, questions]. A bootstrap uses
    one fixed array and whole-question counts [draws, questions] instead.
    Return [2, draws, agents, 2] for same/cross, draw, focal, match/valid.
    """
    _, n, _, m = x.shape
    def encoded(z):
        return np.concatenate([z[..., None] == I, (z >= 0)[..., None]], axis=-1)
    left, right = encoded(x), encoded(y)
    others = right.sum(axis=1, keepdims=True, dtype=np.int16) - right
    def total(t):
        if weights is None:
            return t.sum(axis=-2, dtype=np.int32)
        d = np.moveaxis(t[0], -2, 0)
        return (weights @ d.reshape(m, -1)).reshape(-1, *d.shape[1:])
    diagonal = total(left * others)
    cross = total(left) * total(others) - diagonal
    def reduce(t):
        return np.stack((t[..., :L].sum(axis=-1), t[..., L]), axis=-1).mean(axis=2)
    return np.stack((reduce(diagonal), reduce(cross)/(m-1))) / (m*(n-1))


def _fixed(t):
    delta = t[0] - t[1]
    return np.stack((delta[..., 0], delta[..., 0] - delta[..., 1]/L), axis=-1)


def _coeff(f):
    rho = np.mean(f >= 0)
    return rho, (np.sum(f == I) - rho)/(L-1)


def _expected(t, f, g, shared):
    """Exact code expectation. Inputs are moments of unaltered reports."""
    rf, lf = _coeff(f)
    rg, lg = _coeff(g)
    # Independent codes on distinct questions, even in the shared design.
    valid = rf*rg*t[..., 1]
    centered = lf*lg*(t[..., 0] - t[..., 1]/L)
    raw = centered + valid/L
    if shared:
        # A common code maps equal inputs to a uniform diagonal entry,
        # distinct inputs to a uniform ordered off-diagonal entry.
        both = (f[:, None] >= 0) & (g[None, :] >= 0)
        match = both & (f[:, None] == g[None, :])
        def within(matrix):
            a = np.trace(matrix)
            return t[0, ..., 0]*a/L + (t[0, ..., 1]-t[0, ..., 0]) * (
                (matrix.sum()-a)/(L*(L-1)))
        raw[0] = within(match)
        centered[0] = raw[0] - within(both)/L
    return np.stack((raw[0]-raw[1], centered[0]-centered[1]), axis=-1)


def _apply(g, x):
    return np.where(x < 0, -1, g[x])


def _encode(p, x):
    return np.where(x < 0, -1, np.take_along_axis(p, x[..., None], axis=-1)[..., 0])


def _sample(z, rng):
    """Paired randomization check on this fixed bank, in bounded batches."""
    samples = {(name, design): [] for name in RULES for design in ('shared', 'private')}
    for start in range(0, DRAWS, 32):
        p = rng.permuted(np.broadcast_to(I, (min(32, DRAWS-start), *z.shape[1:], L)), axis=-1)
        for tag, codes in (('shared', p[:, :1]), ('private', p)):
            local = _encode(codes, z)
            inverse = np.argsort(codes, axis=-1)
            assert np.all(_encode(inverse, local) == z)
            for name, g in RULES.items():
                changed = _encode(inverse, _apply(g, local))
                incumbent = _fixed(_moments(changed, changed))
                deviation = _fixed(_moments(np.broadcast_to(z, changed.shape), changed))
                samples[name, tag].append(np.stack(
                    (incumbent.mean(axis=1), (deviation-incumbent).mean(axis=1)), axis=-1))
    return {k: np.concatenate(v) for k, v in samples.items()}


def _summarize(values, simulation=None):
    summary = {}
    for k, metric in enumerate(('score', 'gain')):
        block = values[..., k]
        means = block.mean(axis=1)
        row = dict(mean=float(means[0]), agent_values=block[0].tolist(),
                   question_interval=np.quantile(means[1:], [.025,.975]).tolist())
        if simulation is not None:
            row.update(code_mc_mean=float(simulation[:, k].mean()),
                       code_mc_se=float(simulation[:, k].std(ddof=1)/np.sqrt(DRAWS)))
        summary[metric] = row
    return summary


def _write_table(rows, out):
    def number(x):
        return f'{x:+.3f}' if abs(x) >= .0005 else '0.000'
    lines = [r'\begin{tabular}{@{}lrrrr@{}}', r'\toprule',
             r'Local rule & Original & Shared & Private & Private minus shared (95\% interval) \\',
             r'\midrule']
    for name in RULES:
        row = rows[name]['centered']
        gains = [number(row[tag]['gain']['mean']) for tag in ('original','shared','private')]
        diff = row['private_minus_shared']['gain']
        lo, hi = diff['question_interval']
        text = f"{number(diff['mean'])}~[{number(lo)}, {number(hi)}]"
        lines.append(NAMES[name] + ' & ' + ' & '.join('$'+g+'$' for g in gains+[text]) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    (out/'intervention_table.tex').write_text('\n'.join(lines)+'\n')


def run(cal, test, y, out):
    """Analyze maximum-setting confirmation responses, with both repeats separate.

    cal, costs and y are intentionally unused. No rule is selected here.
    """
    out = Path(out)
    z = np.stack([np.asarray(a[-1], int) for a in test[0]])[None]
    assert z.ndim == 4 and z.shape[1:3] == (6,2) and np.all((-1 <= z) & (z < L))
    m = z.shape[-1]
    bootstrap, randomization = [np.random.default_rng(s) for s in np.random.SeedSequence(SEED).spawn(2)]
    w = np.vstack((np.ones(m), bootstrap.multinomial(m, np.full(m,1/m), size=BOOT)))
    original = _moments(z, z, w)
    simulation = _sample(z, randomization)
    rows = {}
    errors = []
    for name, g in RULES.items():
        transformed = _apply(g,z)
        base = _fixed(_moments(transformed, transformed, w))
        gains = _fixed(_moments(z, transformed, w)) - base
        values = {'original': np.stack((base, gains), axis=-1)}
        for design in ('shared','private'):
            common = design == 'shared'
            inc = _expected(original, g, g, common)
            dev = _expected(original, I, g, common)
            values[design] = np.stack((inc, dev-inc), axis=-1)
        values['private_minus_shared'] = values['private'] - values['shared']
        # A controller with the codebook can undo its own permutation,
        # apply g in canonical space and re-encode. Its reports equal original.
        rows[name] = {}
        for j, score in enumerate(('fixed', 'centered')):
            rows[name][score] = {}
            for design, data in values.items():
                draw = None
                if design in ('shared','private'):
                    draw = simulation[name,design][:, j, :]
                if design == 'private_minus_shared':
                    draw = (simulation[name,'private']-simulation[name,'shared'])[:, j, :]
                if draw is not None:
                    errors.extend(abs(draw.mean(axis=0) - data[0,:,j,:].mean(axis=0)).tolist())
                rows[name][score][design] = _summarize(data[:,:,j,:], draw)
        if name == 'identity':
            for v in values.values():
                np.testing.assert_allclose(v[...,1], 0, atol=1e-12)
            np.testing.assert_allclose(values['original'], values['private'], atol=1e-12)
        if name == 'pairs':
            np.testing.assert_allclose(values['private'][...,1,1],
                                       20/81*_fixed(original)[...,1], atol=1e-12)
    result = dict(seed=SEED, n_questions=m, n_code_draws=DRAWS, n_question_draws=BOOT,
                  code_mc_max_absolute_error=max(errors), results=rows,
                  interval='Paired unstratified question bootstrap of exact code expectations',
                  original='Existing common alphabet, also the exact decoded bypass',
                  shared='One fresh code per question and repetition shared by all agents',
                  private='Fresh code per question, repetition and agent',
                  gain='Unilateral switch to identity at fixed maximum setting, averaged over agents')
    (out/'intervention.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    _write_table(rows,out)
    return result
