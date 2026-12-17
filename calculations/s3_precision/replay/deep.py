"""Selective high-precision replay of the S3 pair and sign decisions.

In the work directory created by replay_all.py, run
  python -B deep.py
  python -B deep.py --list suspects.csv --out deep_suspects.csv --workers 2
  python -B deep.py --special --mp-dps 80 --out deep_mp.csv

Use zero-based variant,t_index,shot CSV or TSV rows. A header is optional,
and shots 0..1799 cover runs A,B,C consecutively. Pair = 55*i+j, i<j,
in the retained array. The signed gap compares the strongest positive and
negative magnitudes, divided by the larger. No double-double results are read.
"""

import argparse
import csv
import hashlib
import math
import struct
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal, localcontext
from functools import lru_cache
from pathlib import Path


HERE = Path(__file__).resolve().parent
SHOTS = 1800
HEADER = ("variant", "t_index", "shot", "pair", "attractive", "gap")


@lru_cache(None)
def kernel_factor(t, bits):
    with localcontext() as ctx:
        ctx.prec = math.ceil(bits * math.log10(2)) + 20
        u = 1 / t
        return int((1 << bits) / (u.exp() - (-u).exp()))


def gap_fixed(points, t, bits):
    """Adapted from calculations/control/refine.py for N=54 or 55.

    Use integer fixed point for the kernel, Cholesky decomposition, inverse
    columns and pair ranking. Retain the winning pair before dividing.
    """
    n, q = len(points), 1 << bits
    inv = kernel_factor(t, bits)
    xy = [(int(math.ldexp(x, bits)), int(math.ldexp(y, bits))) for x, y in points]

    def exp_neg(z):
        z >>= 12
        if not 0 <= z < q:
            raise ArithmeticError("kernel outside Taylor range")
        term = a = q
        k = 1
        while term:
            term = ((term * z) >> bits) // k
            a += -term if k % 2 else term
            k += 1
        for _ in range(12):
            a = (a * a) >> bits
        return a

    lower, scales = [], []
    for i, (x, y) in enumerate(xy):
        row, scale = [], []
        for j in range(i):
            u, v = xy[j]
            d2 = ((x - u)**2 + (y - v)**2) >> bits
            kij = exp_neg((d2 * inv) >> bits)
            scale.append((kij * math.isqrt(d2 << bits)) >> bits)
            z = (kij << bits) - sum(map(int.__mul__, row, lower[j]))
            row.append(z // lower[j][j])
        diagonal = (q << bits) - sum(map(int.__mul__, row, row))
        if diagonal <= 0:
            raise ArithmeticError("nonpositive pivot, increase --bits")
        row.append(math.isqrt(diagonal))
        lower.append(row)
        scales.append(scale)

    # Store each inverse column without its leading zeros.
    columns = []
    for j in range(n):
        col = [(q << bits) // lower[j][j]]
        for i in range(j + 1, n):
            col.append(-sum(map(int.__mul__, lower[i][j:], col)) // lower[i][i])
        columns.append(col)

    attractive = repulsive = largest = 0
    winner = None
    for i in range(1, n):
        for j in range(i):
            bij = sum(map(int.__mul__, columns[i], columns[j][i-j:])) >> bits
            score = bij * scales[i][j]
            attractive = max(attractive, score)
            repulsive = max(repulsive, -score)
            if abs(score) > largest:
                largest, winner = abs(score), 55 * j + i
            elif abs(score) == largest:
                winner = None
    if winner is None:
        raise ArithmeticError("unresolved winning pair, increase --bits")
    with localcontext() as ctx:
        ctx.prec = math.ceil(bits * math.log10(2))
        gap = Decimal(attractive - repulsive) / largest
    return winner, int(attractive > repulsive), gap


def gap_mp(points, t, dps):
    """Independent cross-check with generic mpmath inversion and upper triangle."""
    import mpmath as mp
    with mp.workdps(dps):
        xy = [(mp.mpf(x), mp.mpf(y)) for x, y in points]
        denom = 2 * mp.sinh(1 / mp.mpf(str(t)))
        kernel = mp.eye(len(xy))
        scales = {}
        for i, (x, y) in enumerate(xy):
            for j in range(i + 1, len(xy)):
                u, v = xy[j]
                d2 = (x - u)**2 + (y - v)**2
                kernel[i, j] = kernel[j, i] = mp.exp(-d2 / denom)
                scales[i, j] = mp.sqrt(d2) * kernel[i, j]
        inverse = mp.inverse(kernel)
        scores = {p: inverse[p] * a for p, a in scales.items()}
        i, j = max(scores, key=lambda p: abs(scores[p]))
        pos, neg = max(0, max(scores.values())), max(0, -min(scores.values()))
        gap = (pos - neg) / max(pos, neg)
        return 55 * i + j, int(scores[i, j] > 0), Decimal(mp.nstr(gap, dps))


def load_plan():
    temps = [Decimal(s) for s in (HERE / "data/temps.txt").read_text().split()]
    if len(temps) != 25 or len(set(temps)) != 25:
        raise ValueError("expected 25 distinct temperatures")
    plan = {}
    with (HERE / "data/plan.tsv").open(encoding="utf-8-sig") as f:
        for variant, filename, n, factor in csv.reader(f, delimiter="\t"):
            path, n = HERE / filename, int(n)
            if variant in plan or n not in (54, 55):
                raise ValueError(f"invalid plan entry: {variant}, N={n}")
            if path.stat().st_size != len(temps) * SHOTS * n * 16:
                raise ValueError(f"wrong binary size: {path}")
            plan[variant] = path, n, Decimal(factor)
    return temps, plan


def read_list(filename):
    with filename.open(encoding="utf-8-sig", newline="") as f:
        first = f.readline()
        f.seek(0)
        rows = csv.reader(f, delimiter="\t" if "\t" in first else ",")
        indices = (0, 1, 2)
        for k, row in enumerate(rows):
            if not k and "variant" in row:
                indices = tuple(row.index(field) for field in HEADER[:3])
            elif row:
                name, t, shot = (row[i].strip() for i in indices)
                yield name, int(t), int(shot)


def select(args, temps, plan):
    if args.list:
        return list(read_list(args.list))
    selected = []
    if not args.special:
        if len(plan) != 27:
            raise ValueError("default sample requires 27 variants")
        for name in plan:
            for t in range(len(temps)):
                key = f"s3-deep-v1/{name}/{t}".encode()
                shot = int.from_bytes(hashlib.sha256(key).digest(), "big") % SHOTS
                selected.append((name, t, shot))
    name, = [name for name, (_, _, f) in plan.items() if f == Decimal(".8")]
    selected.extend([(name, temps.index(Decimal(".44")), 1252),
                     (name, temps.index(Decimal(".4")), 616)])
    return list(dict.fromkeys(selected))


def evaluate(task):
    key, path, n, t, bits, dps = task
    _, index, shot = key
    with path.open("rb") as f:
        f.seek((index * SHOTS + shot) * n * 16)
        data = f.read(n * 16)
    if len(data) != n * 16:
        raise EOFError(key)
    points = list(struct.iter_unpack("<dd", data))
    result = gap_fixed(points, t, bits)
    error = None
    if dps:
        other = gap_mp(points, t, dps)
        error = abs(result[2] - other[2])
        if result[:2] != other[:2] or error > Decimal("1e-25"):
            raise ArithmeticError((key, result, other))
    return key + result, error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--list", type=Path)
    group.add_argument("--special", action="store_true", help="just C[52], B[16]")
    parser.add_argument("--out", type=Path, default=HERE / "deep.csv")
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1)
    parser.add_argument("--bits", type=int, default=210)
    parser.add_argument("--mp-dps", type=int, default=0)
    args = parser.parse_args()
    if args.bits < 210 or (args.mp_dps and args.mp_dps < 65):
        parser.error("use at least 210 bits and at least 65 dps for mpmath")
    temps, plan = load_plan()
    tasks = []
    for key in select(args, temps, plan):
        name, t, shot = key
        path, n, factor = plan[name]
        if not 0 <= t < len(temps) or not 0 <= shot < SHOTS:
            raise ValueError(key)
        with localcontext() as ctx:
            ctx.prec = len(temps[t].as_tuple().digits) + len(factor.as_tuple().digits)
            tasks.append((key, path, n, temps[t] * factor, args.bits, args.mp_dps))
    if not tasks:
        parser.error("empty selection")
    if args.workers == 1:
        results = list(map(evaluate, tasks))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(evaluate, tasks, chunksize=4 if len(tasks) > 16 else 1))
    with args.out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        writer.writerows(row for row, _ in results)
    print(f"{len(results)} shots at {args.bits} fractional bits -> {args.out}")
    print("smallest |gap|:", min(abs(row[-1]) for row, _ in results))
    if args.mp_dps:
        print(f"mpmath ({args.mp_dps} dps) pair/sign agree, maximum |gap error|:",
              max(e for _, e in results))


if __name__ == "__main__":
    main()
