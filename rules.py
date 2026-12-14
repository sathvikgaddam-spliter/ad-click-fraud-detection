"""Stateful per-IP rules. Each worker owns complete IP histories."""
from collections import deque
from multiprocessing import get_context
from random import Random
from statistics import median
from time import perf_counter


def score(rows):
    histories = {}
    result = []
    for index, ip, second in rows:
        recent = histories.setdefault(ip, deque())
        while recent and recent[0] < second - 10:
            recent.popleft()
        recent.append(second)
        burst = len(recent) >= 6
        regular = len(recent) >= 5 and all(
            recent[-i] - recent[-i-1] == 1 for i in range(1, 5))
        result.append((index, int(burst) + int(regular)))
    return result


def simulate():
    rng = Random(42)
    events = []
    for ip in range(1000):
        bot = ip < 100
        t = rng.randrange(300)
        for _ in range(100):
            if bot:
                t += rng.choice([0, 1, 1, 2, 3] if ip < 80 else [2, 3, 4])
            else:
                t += rng.randint(0, 5 if ip < 130 else 60)
            events.append((t, ip, int(bot)))
    events.sort()
    return ([(i, ip, t) for i, (t, ip, _) in enumerate(events)],
            [label for _, _, label in events])


def parallel(rows, pool):
    parts = [[], []]
    for row in rows:
        parts[row[1] % 2].append(row)
    out = [None] * len(rows)
    for batch in pool.map(score, parts):
        for i, value in batch:
            out[i] = value
    return out


def benchmark(rows):
    single, dual = [], []
    with get_context("spawn").Pool(2) as pool:
        parallel(rows, pool)
        for _ in range(5):
            start = perf_counter()
            expected = [v for _, v in score(rows)]
            single.append(perf_counter() - start)
            start = perf_counter()
            actual = parallel(rows, pool)
            dual.append(perf_counter() - start)
            if actual != expected:
                raise RuntimeError("Parallel results differ")
    a, b = median(single), median(dual)
    return dict(rows=len(rows), sequential_s=a, parallel_s=b, speedup=a/b,
                sequential_rows_s=len(rows)/a, parallel_rows_s=len(rows)/b)
