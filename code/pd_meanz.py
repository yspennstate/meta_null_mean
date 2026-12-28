"""Mean minor-allele-oriented Z and two-sided tail counts in the public PD summary statistics.

Streams each table from the zip; nothing is extracted. Usage: python3 pd_meanz.py summary_stats.zip
"""
import collections
import sys
import zipfile

Z01 = 2.5758293
BINS = [(0.0, 0.01), (0.01, 0.05), (0.05, 0.10), (0.10, 0.30), (0.30, 0.5001)]


def main(path):
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if not name.endswith(".txt"):
                continue
            by_n = collections.defaultdict(lambda: [0, 0.0])
            cells = collections.defaultdict(lambda: [0, 0.0, 0, 0])
            with z.open(name) as f:
                head = f.readline().decode().split()
                i_f, i_b, i_s, i_n = (head.index(k) for k in ("freq", "beta", "SE", "TotalSampleSize"))
                for line in f:
                    p = line.split()
                    try:
                        freq, z_ = float(p[i_f]), float(p[i_b]) / float(p[i_s])
                        n = int(float(p[i_n]))
                    except (ValueError, ZeroDivisionError, IndexError):
                        continue
                    if freq > 0.5:
                        freq, z_ = 1.0 - freq, -z_
                    by_n[n][0] += 1
                    by_n[n][1] += z_
                    b = next(k for k, (lo, hi) in enumerate(BINS) if lo <= freq < hi)
                    c = cells[(n, b)]
                    c[0] += 1
                    c[1] += z_
                    c[2] += z_ > Z01
                    c[3] += z_ < -Z01
            total = sum(v[0] for v in by_n.values())
            print(name, "markers", total, "distinct N", len(by_n))
            for n, (m, s) in sorted(by_n.items(), key=lambda kv: -kv[1][0])[:8]:
                print(f"  N={n}: markers {m}, mean Z {s / m:+.4f}")
            top = sorted(by_n, key=lambda n: -by_n[n][0])[:1] + [max(sorted(by_n, key=lambda n: -by_n[n][0])[:8])]
            for n in dict.fromkeys(top):
                print(f"  by minor-allele frequency at N={n}:")
                for k, (lo, hi) in enumerate(BINS):
                    m, s, pos, neg = cells.get((n, k), [0, 0.0, 0, 0])
                    if m:
                        print(f"    {lo:.2f}-{hi:.2f}: markers {m}, mean Z {s / m:+.4f}, Z>2.576 {pos}, Z<-2.576 {neg}")
            sys.stdout.flush()


main(sys.argv[1])
