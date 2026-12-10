"""Exact 0/1 knapsack solver (Python 3.13, standard library only).

Reads the batch from the only file in /input and writes one answer per
case to /output/<id>.out.  Per case it picks the cheapest exact method:
all-items-fit, DP over capacities, DP over values, or meet-in-the-middle.
"""
import os
from bisect import bisect_right


def solve_case(items, cap):
    # items: list of (weight, value) with 1 <= weight <= cap and value > 0.
    if not items or cap == 0:
        return 0
    total_w = 0
    total_v = 0
    for w, v in items:
        total_w += w
        total_v += v
    if total_w <= cap:
        return total_v
    n = len(items)
    eff_cap = cap if cap < total_w else total_w
    cost_cap = n * eff_cap
    cost_val = n * total_v
    # Meet in the middle enumerates 2^(n/2) subsets per half.
    if n <= 34 and (1 << (n // 2 + 1)) * 4 < min(cost_cap, cost_val):
        return meet_in_middle(items, cap)
    if cost_cap <= cost_val:
        return dp_capacity(items, eff_cap)
    return dp_value(items, cap, total_v)


def dp_capacity(items, cap):
    # Keep, per weight, only the best floor(cap/weight) values: more items
    # of that weight can never all fit, and the dropped ones are dominated.
    if len(items) > 400:
        groups = {}
        for w, v in items:
            groups.setdefault(w, []).append(v)
        items = []
        for w, vs in groups.items():
            keep = cap // w
            if len(vs) > keep:
                vs.sort(reverse=True)
                del vs[keep:]
            items.extend((w, v) for v in vs)
    dp = [0] * (cap + 1)
    reach = 0  # largest capacity reachable with the items seen so far
    items.sort()  # light items first keeps the reachable frontier small
    if cap > 1200:
        # Wide table: a zip list comprehension beats the explicit loop.
        for w, v in items:
            hi = reach if reach < cap - w else cap - w
            dp[w:w + hi + 1] = [a if a >= b + v else b + v
                                for a, b in zip(dp[w:w + hi + 1], dp)]
            reach += w
            if reach > cap:
                reach = cap
    else:
        for w, v in items:
            hi = reach if reach < cap - w else cap - w
            for c in range(hi, -1, -1):
                nv = dp[c] + v
                if nv > dp[c + w]:
                    dp[c + w] = nv
            reach += w
            if reach > cap:
                reach = cap
    return max(dp)


def dp_value(items, cap, total_v):
    # dp[x] = lightest weight achieving value x (cap+1 marks unreachable).
    inf = cap + 1
    dp = [inf] * (total_v + 1)
    dp[0] = 0
    reach = 0  # largest value reachable with the items seen so far
    items.sort(key=lambda item: item[1])
    if total_v > 1200:
        for w, v in items:
            hi = reach if reach < total_v - v else total_v - v
            dp[v:v + hi + 1] = [a if a <= b + w else b + w
                                for a, b in zip(dp[v:v + hi + 1], dp)]
            reach += v
            if reach > total_v:
                reach = total_v
    else:
        for w, v in items:
            hi = reach if reach < total_v - v else total_v - v
            for x in range(hi, -1, -1):
                nw = dp[x] + w
                if nw < dp[x + v]:
                    dp[x + v] = nw
            reach += v
            if reach > total_v:
                reach = total_v
    # The largest value whose lightest achieving weight fits the capacity.
    return next(x for x in range(total_v, -1, -1) if dp[x] <= cap)


def subsets(items, cap):
    pairs = [(0, 0)]
    for w, v in items:
        pairs += [(pw + w, pv + v) for pw, pv in pairs if pw + w <= cap]
    return pairs


def meet_in_middle(items, cap):
    half = len(items) // 2
    left = subsets(items[:half], cap)
    right = subsets(items[half:], cap)
    # Pareto-prune the right half: by weight ascending, keep record values.
    right.sort()
    weights = []
    values = []
    best_v = -1
    for w, v in right:
        if v > best_v:
            weights.append(w)
            values.append(v)
            best_v = v
    return max(v + values[bisect_right(weights, cap - w) - 1]
               for w, v in left)


def solve(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    t = nums[0]
    pos = 1
    out = []
    for _ in range(t):
        n = nums[pos]
        cap = nums[pos + 1]
        pos += 2
        items = []
        append = items.append
        for _ in range(n):
            w = nums[pos]
            v = nums[pos + 1]
            pos += 2
            if w <= cap and v:
                append((w, v))
        out.append(str(solve_case(items, cap)))
    return "\n".join(out) + "\n"


def main():
    names = []
    if os.path.isdir("/input"):
        names = [name for name in os.listdir("/input")
                 if os.path.isfile(os.path.join("/input", name))]
    if names:
        name = names[0]
        with open(os.path.join("/input", name), "rb") as fh:
            data = fh.read()
        stem = name[:-3] if name.endswith(".in") else name
        os.makedirs("/output", exist_ok=True)
        with open(os.path.join("/output", stem + ".out"), "w") as fh:
            fh.write(solve(data))
    else:
        # Local runs only: in grading /input always holds the case file.
        import sys
        sys.stdout.write(solve(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
