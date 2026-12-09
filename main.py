"""0/1 knapsack solver for the make.fun Knapsack Blitz bounty.

Reads the single batch file from /input/<id>.in and writes one answer
per case to /output/<id>.out. Exact solution; per case it picks the
cheapest of four methods guaranteed by the task bounds:

  * all usable items fit            -> their total value
  * n <= 30                         -> meet in the middle
  * n * W <= 2,000,000              -> DP over capacity
  * n * total_value <= 2,000,000    -> DP over value
"""

import os
from bisect import bisect_right

INF = 1 << 62


def dp_weight(items, W):
    """Max value with capacity W. Cost O(n * W)."""
    dp = [0] * (W + 1)
    for w, v in items:
        # the comprehension builds a new list from the old dp, so each
        # item is used at most once; it runs at C speed instead of a
        # Python loop over every capacity
        dp[w:] = [a if a >= b + v else b + v for a, b in zip(dp[w:], dp)]
    return dp[W]


def dp_value(items, W, total_v):
    """Min weight to reach each value; answer is the largest value whose
    min weight fits. Cost O(n * total_v)."""
    dp = [INF] * (total_v + 1)
    dp[0] = 0
    for w, v in items:
        # same trick as dp_weight: a new list from the old dp, each item
        # used at most once, at C speed
        dp[v:] = [a if a <= b + w else b + w for a, b in zip(dp[v:], dp)]
    for val in range(total_v, -1, -1):
        if dp[val] <= W:
            return val
    return 0


def meet_in_middle(items, W):
    """Exact meet in the middle for n <= 30."""
    n = len(items)
    half = n // 2
    left = items[:half]
    right = items[half:]

    def enum(part):
        sums = [(0, 0)]
        for w, v in part:
            sums += [(sw + w, sv + v) for sw, sv in sums if sw + w <= W]
        return sums

    right_sums = enum(right)
    right_sums.sort()
    # keep only Pareto-optimal (weight, value) pairs, increasing weight
    rw = []
    rv = []
    best = -1
    for w, v in right_sums:
        if v > best:
            best = v
            rw.append(w)
            rv.append(v)

    ans = 0
    for w, v in enum(left):
        i = bisect_right(rw, W - w) - 1
        if i >= 0:
            tot = v + rv[i]
            if tot > ans:
                ans = tot
    return ans


def solve_case(n, W, items):
    if W == 0 or n == 0:
        return 0
    # only items that can ever be taken, and only ones worth taking
    items = [(w, v) for w, v in items if w <= W and v > 0]
    if not items:
        return 0
    n = len(items)
    total_w = 0
    total_v = 0
    for w, v in items:
        total_w += w
        total_v += v
    if total_w <= W:
        return total_v

    cost_w = n * W
    cost_v = n * total_v
    mitm_cost = (1 << (n // 2 + 1)) if n <= 30 else None

    # cheapest applicable method wins
    if mitm_cost is not None and mitm_cost <= min(cost_w, cost_v):
        return meet_in_middle(items, W)
    if cost_w <= 2_000_000 and cost_w <= cost_v:
        return dp_weight(items, W)
    if cost_v <= 2_000_000:
        return dp_value(items, W, total_v)
    if mitm_cost is not None:
        return meet_in_middle(items, W)
    # guaranteed unreachable by the task bounds; fall back to the
    # cheaper DP rather than failing
    return dp_weight(items, W) if W <= total_v else dp_value(items, W, total_v)


def main():
    in_dir = "/input"
    out_dir = "/output"
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    for name in names:
        with open(os.path.join(in_dir, name), "rb") as fh:
            data = fh.read()
        nums = list(map(int, data.split()))
        pos = 0
        t = nums[pos]
        pos += 1
        answers = []
        for _ in range(t):
            n = nums[pos]
            W = nums[pos + 1]
            pos += 2
            items = []
            for _ in range(n):
                items.append((nums[pos], nums[pos + 1]))
                pos += 2
            answers.append(str(solve_case(n, W, items)))
        stem = name[:-3]
        with open(os.path.join(out_dir, stem + ".out"), "w") as fh:
            fh.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
