# SPDX-License-Identifier: Apache-2.0
"""Budgeted prefix tree for DSpark5 greedy decoding. No device dependencies."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Fork:
    row: int
    depth: int  # Number of already accepted drafts before the sibling.
    token: int
    mass: float

    @property
    def cost(self):
        # One new child plus its distinct (lazily generated) suffix.
        return 5 - self.depth


def plan(primary, runner_up, gaps, pressure):
    """Prioritize high reach probability, small margins and useful depth.

    Gap gives a two-way confidence proxy, not a calibrated probability.
    Cap added nodes per batch; leave room for multiple forks of one request.
    """
    n = len(primary)
    limit = max(5, math.ceil(5 * n / (1.0 + (n - 1) / 8 + pressure)))
    candidates = []
    for row, (chain, other, margins) in enumerate(zip(primary, runner_up, gaps)):
        reach = 1.0
        for d, (winner, sibling, gap) in enumerate(zip(chain, other, margins)):
            if winner == sibling or not math.isfinite(gap) or gap < 0:
                continue
            prob = 1.0 / (1.0 + math.exp(min(gap, 32)))
            mass = reach * prob
            reach *= 1.0 - prob
            if mass >= 0.045 + 0.025 * pressure:
                candidates.append(Fork(row, d, sibling, mass))
    chosen = {}
    remaining = limit
    for f in sorted(candidates, key=lambda x: -x.mass * math.sqrt(x.cost)):
        if f.cost <= remaining:
            chosen[f.row, f.depth] = f
            remaining -= f.cost
    return chosen, limit


def matches(forks, targets):
    """The bonus token after a matched prefix identifies the only reachable edge."""
    return [f for (r, d), f in forks.items()
            if len(targets[r]) == d + 1 and targets[r][d] == f.token]


class ReplayMismatch(RuntimeError):
    def __init__(self, row, switched):
        super().__init__(f"SpecPilot replay diverged on row {row}")
        self.row = row
        self.switched = switched


def check_commit(before, after, hits):
    changed = {f.row for f in hits}
    for i, (a, b) in enumerate(zip(before, after, strict=True)):
        if (i in changed and (len(b) <= len(a) or b[:len(a)] != a)) or (
                i not in changed and a != b):
            raise ReplayMismatch(i, i in changed)
    return sum(len(b) - len(a) for a, b in zip(before, after))
