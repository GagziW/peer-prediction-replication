"""Recompute the archived GPQA game from counts, without item data or keys."""
import argparse
import json
from itertools import combinations, product
from pathlib import Path

import numpy as np

from joint import gpqa as g
from joint.thresholds import components, criterion

FILES = Path(__file__).resolve().parent
REFERENCE = FILES.parent / 'expected' / 'gpqa.json'


def aggregate(archive):
    """Private audit only. Never write model outputs, items or the answer key."""
    z, c, sizes, cut, evaluator, _ = g.read_archive(archive)
    n = z.shape[1] - cut
    assert cut == n == 75
    arrays = dict(sizes=sizes, n=np.array(n))
    for stage, sl in [('calibration', slice(None, cut)), ('evaluation', slice(cut, None))]:
        x = g.E[z[:, sl]].astype(int)
        arrays[stage + '_counts'] = np.einsum('atz,btw->azbw', x, x)
        tokens = c[:, sl] * 1000
        np.testing.assert_allclose(tokens, np.rint(tokens), atol=1e-8, rtol=0)
        arrays[stage + '_tokens'] = np.rint(tokens).astype(int).sum(axis=1)
    chosen, _ = g.fit(z[:, :cut], c[:, :cut], sizes)
    # Only the accuracy summaries below depend on the evaluation key.
    key = evaluator()
    bootstrap = np.random.default_rng(g.SEED).integers(0, n, (2000, n))
    tables, histograms = [], []
    for name, _, actions, _, _ in chosen:
        def correct(mapping):
            votes = g.E[np.append(mapping, -1)[z[actions, cut:]]].sum(axis=0)
            return ((votes.sum(1) > 0) & (votes.argmax(1) == key)).astype(int)
        direct, played = correct(g.I), correct(g.RULES[name])
        tables.append(np.bincount(2 * direct + played, minlength=4).reshape(2, 2))
        delta = (direct - played)[bootstrap].sum(axis=1)
        histograms.append(np.bincount(delta + n, minlength=2 * n + 1))
    arrays['correct_counts'] = np.array(tables)
    arrays['bootstrap_hist'] = np.array(histograms)
    return arrays


def unpack(raw, stage):
    """Sample indicator covariance, retaining invalid responses in n."""
    n = int(raw['n'])
    count = raw[stage + '_counts']
    assert count.shape == (30, 4, 30, 4)
    assert np.array_equal(count, count.transpose(2, 3, 0, 1))
    marginal = count.reshape(120, 120).diagonal().reshape(30, 4)
    assert np.all((count >= 0) & (count <= n)) and (marginal.sum(axis=1) <= n).all()
    cov = (count - np.einsum('az,bw->azbw', marginal, marginal) / n) / (n - 1)
    costs = raw[stage + '_tokens'] / (1000 * n)
    return cov, costs, marginal.sum(axis=1)


def deviations(cov, costs, starts, actions, mapping, reward, frozen=None):
    """Best response for every agent, including 625 candidate maps per setting."""
    n = len(actions)
    best, oracle, fixed, scores = [], [], [], []
    for i, a in enumerate(actions):
        sl = slice(starts[i], starts[i + 1])
        peers = np.delete(actions, i)
        block = np.take(cov[sl], peers, axis=2).mean(axis=2)
        m = block @ g.E[mapping]
        pay = reward * np.einsum('azb,fzb->af', m, g.E[g.MAPS]) - costs[sl, None]
        analytic = reward * np.maximum(0, m.max(axis=2)).sum(axis=1) - costs[sl]
        np.testing.assert_allclose(pay.max(axis=1), analytic, rtol=0, atol=1e-10)
        incumbent = (a - starts[i], np.flatnonzero((g.MAPS == mapping).all(axis=1))[0])
        scores.append((m[incumbent[0]] * g.E[mapping]).sum())
        diff = pay - pay[incumbent]
        oracle.append(diff.max())
        best.append(incumbent if diff.max() <= 1e-10 else np.unravel_index(diff.argmax(), diff.shape))
        if frozen is not None:
            fixed.append(diff[frozen[i]])
    return best, max(oracle), max(fixed, default=None), np.mean(scores)


def weights(cov, starts):
    result = []
    alpha = 1 / (len(starts) - 2)
    for j in range(len(starts) - 1):
        plain, private = components(cov, starts, j)
        result.append(dict(anchor=j, original=criterion(plain)[0], private=criterion(private)[0],
                           original_bad_rows=int((plain[:, 3] <= 1e-12).sum()),
                           private_nonpositive=int((private[:, 3] <= 1e-12).sum()),
                           private_uniform_margin=float((alpha * private[:, 3] -
                                                          (1 - alpha) * private[:, 4]).min())))
    return result


def replay(raw):
    n = int(raw['n'])
    sizes = raw['sizes']
    starts = np.cumsum([0] + sizes.tolist())
    m = len(sizes)
    profiles = np.array(list(product(*(range(k) for k in sizes)))) + starts[:-1]
    assert len(profiles) == 30720 and n == 75 and m == 10
    cov, cost, valid = unpack(raw, 'calibration')
    test_cov, test_cost, test_valid = unpack(raw, 'evaluation')
    rows = []
    for name, mapping in g.RULES.items():
        pair = np.einsum('azbw,zt,wt->ab', cov, g.E[mapping], g.E[mapping])
        social = sum(pair[profiles[:, i], profiles[:, j]]
                     for i, j in combinations(range(m), 2)) / (m - 1)
        for reward in (8, 32, 128):
            a = profiles[(reward * social - cost[profiles].sum(axis=1)).argmax()]
            frozen, cal, _, _ = deviations(cov, cost, starts, a, mapping, reward)
            _, test, fitted, score = deviations(test_cov, test_cost, starts, a, mapping, reward, frozen)
            rows.append(dict(rule=name, r=reward, settings=(a - starts[:-1]).tolist(), cal_gain=cal,
                             test_gain=test, max_fitted_gain=fitted, score=score,
                             ktok=test_cost[a].sum(), validity=test_valid[a].sum() / (n * m)))
    output = dict(n_profiles=len(profiles), sizes=sizes.tolist(), split=[n, n], n_attempts=2*n*len(valid),
                  n_invalid=int(2*n*len(valid) - valid.sum() - test_valid.sum()), results=rows,
                  weights_calibration=weights(cov, starts), weights_evaluation=weights(test_cov, starts))
    # Frozen game choices above are independent of both correctness arrays.
    for row, counts, hist in zip(rows, raw['correct_counts'], raw['bootstrap_hist'], strict=True):
        assert counts.shape == (2, 2) and counts.sum() == n and hist.sum() == 2000
        draws = np.repeat(np.arange(-n, n+1), hist) / n
        lo, hi = np.quantile(draws, [.025, .975])
        row.update(accuracy=counts[:, 1].sum()/n, unchanged=counts[1].sum()/n,
                   loss=(counts[1, 0] - counts[0, 1])/n, loss_lo=lo, loss_hi=hi)
    return output


def compare(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k, v in a.items():
            compare(v, b[k])
    elif isinstance(a, list):
        for x, y in zip(a, b, strict=True):
            compare(x, y)
    elif isinstance(a, (float, np.floating)):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-10)
    else:
        assert a == b


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, help='Optional authorized original for a private tally audit')
    parser.add_argument('--out', type=Path, help='Optional new JSON results file')
    args = parser.parse_args()
    with np.load(FILES / 'counts.npz', allow_pickle=False) as raw:
        if args.archive:
            other = aggregate(args.archive)
            assert set(raw.files) == other.keys()
            for k in raw.files:
                np.testing.assert_array_equal(raw[k], other[k])
            print('All count arrays match the separately supplied archive.')
        result = replay(raw)
    expected = json.loads(REFERENCE.read_text())
    compare(result, {k: expected[k] for k in result})
    if args.out:
        with args.out.open('x') as fp:
            json.dump(result, fp, indent=2, allow_nan=False)
            fp.write('\n')
    print('GPQA aggregate check passed for 30,720 profiles per map and reward, six results and 20 weight tests.')


if __name__ == '__main__':
    main()
