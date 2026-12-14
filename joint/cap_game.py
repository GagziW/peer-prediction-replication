"""Strict forwarding in the empirical game of four-question batches.

All reference answers enter this diagnostic. Only checked references enter the
separate learner replay. No evaluation key or learned policy enters this file.
"""
from itertools import combinations

import numpy as np

from .cap_orders import CORE, MODELS, SEED, SIZE, TOTAL
from .game import EYE, L
from .profiles import write_csv
from .thresholds import components, criterion


BATCH = 4
STARTS = (0, 2, 4, 5)  # two settings per voter, then the fixed reference


def _covariance(answers):
    """Mean of X' (I - 11'/4) X / 3, with one indicator per setting and label."""
    z = np.asarray(answers)
    if (z.ndim != 2 or z.shape[1] != STARTS[-1] or not len(z) or len(z) % BATCH
            or z.dtype.kind not in "iu" or np.any(z < -1) or np.any(z >= L)):
        raise ValueError("Expected complete four-item batches of five signals in -1..9")
    # EYE[-1] is the all-zero row. Keep invalid inputs in every denominator.
    x = EYE[z].reshape(len(z), -1)
    totals = x.reshape(-1, BATCH, x.shape[1]).sum(axis=1)
    cross = BATCH * (x.T @ x) - totals.T @ totals
    return cross.reshape(5, L, 5, L) / (len(z) * (BATCH - 1))


def selfcheck():
    """Verify the same-minus-cross expansion and two solvable examples."""
    z = np.random.default_rng(SEED).integers(-1, L, size=(3, BATCH, 5))
    expected = np.zeros((5, L, 5, L))
    for batch in z:
        for t, left in enumerate(batch):
            for u, right in enumerate(batch):
                sign = BATCH - 1 if t == u else -1
                for a, i in enumerate(left):
                    for b, j in enumerate(right):
                        if i >= 0 and j >= 0:
                            expected[a, i, b, j] += sign
    np.testing.assert_allclose(_covariance(z.reshape(-1, 5)),
                               expected / (len(z) * BATCH * (BATCH - 1)), atol=1e-14)

    # All settings agree. Every quartet of distinct labels occurs exactly once.
    labels = np.array(list(combinations(range(L), BATCH))).reshape(-1, 1)
    signals = np.repeat(labels, 5, axis=1)
    pair = components(_covariance(signals), STARTS, 2)
    np.testing.assert_allclose([criterion(p)[0] for p in pair], [9 / 14, 1 / 10])
    signals[:, -1] = -1
    for p in components(_covariance(signals), STARTS, 2):
        if criterion(p)[0] is not None or np.any(p[:, 3] != 0):
            raise AssertionError("A missing reference cannot supply strict incentives")


def _panel(bank, panel, first, stop, cap, tokens):
    variants = ("low1", cap + "1", "low2", cap + "2", "ref")
    indices = range(first * SIZE, stop * SIZE)
    cov = _covariance([[bank[i, v]["answer"] for v in variants] for i in indices])
    ordinary, private = components(cov, STARTS, 2)
    uncoded, coded = criterion(ordinary)[0], criterion(private)[0]
    if uncoded is not None and (coded is None or coded > uncoded + 1e-12):
        raise AssertionError("Coding increased the critical reference weight")
    h = np.einsum("azbz->ab", cov) - cov.sum(axis=(1, 3)) / L
    names = ("low1", "high1", "low2", "high2", "ref")
    scores = {f"h_{names[i]}_{names[j]}": h[i, j]
              for i in range(4) for j in range(STARTS[1 + i // 2], 5)}
    for design, terms in (("original", ordinary), ("private", private)):
        # A blank critical weight denotes impossibility. In that case the
        # limiting row minimizes B. The worst row at .20 can differ in either case.
        critical, k = criterion(terms)
        i, a, z, b, c = terms[k]
        margins = .2 * terms[:, 3] - .8 * terms[:, 4]
        worst = int(margins.argmin())
        iw, aw, zw, bw, cw = terms[worst]
        yield dict(panel=panel, workloads=stop-first, questions=len(indices),
                   batches=len(indices)//BATCH, cap=cap, max_tokens=tokens,
                   design=design, critical=critical, minimum_B=terms[:, 3].min(),
                   n_nonpositive=int((terms[:, 3] <= 1e-12).sum()),
                   limiting_agent=MODELS[1+int(i)], setting=int(a), signal=int(z), B=b, C=c,
                   margin_20=margins[worst], pass_20=int(margins[worst] > 1e-12),
                   worst_agent_20=MODELS[1+int(iw)], setting_20=int(aw),
                   signal_20=int(zw), B_20=bw, C_20=cw, **scores)


def run(bank, workloads, out):
    """Write cap_game.csv for each nonempty panel of complete workloads.

    Agent numbers in h refer to Kimi K2.6 (1) and K3 (2). Settings are 0 for
    minimum and 1 for high. Signals are zero-based, with -1 for a coded slope.
    Margins are original row contrasts or coded slopes before scaling by r.
    """
    if not 1 <= workloads <= TOTAL:
        raise ValueError(f"Expected between 1 and {TOTAL} complete workloads")
    selfcheck()
    panels = (("core", 0, min(CORE, workloads)), ("extension", CORE, workloads))
    rows = []
    for panel, first, stop in panels:
        if first < stop:
            for cap, tokens in (("short", 512), ("long", 3072)):
                rows.extend(_panel(bank, panel, first, stop, cap, tokens))
    write_csv(out, "cap_game", rows)
    return rows
