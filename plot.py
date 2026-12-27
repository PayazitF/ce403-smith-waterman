#!/usr/bin/env python3
"""Make every required plot from logs/. Skips plots whose log is missing."""
import csv, math, os, re, statistics, sys
from collections import defaultdict

def read(name):
    """{(version, N, M, param, workers): median time}"""
    path, d = f"logs/{name}.log", defaultdict(list)
    if os.path.exists(path):
        for line in open(path):
            f = dict(re.findall(r"(\w+)=(\S+)", line))
            d[(f["version"], int(f["N"]), int(f["M"]), int(f["param"]), int(f["workers"]))].append(float(f["time"]))
    return {k: statistics.median(v) for k, v in d.items()}

if sys.argv[1:] == ["best-t"]:
    d = {k: v for k, v in read("omp").items() if k[0] == "tiled_T"}
    print(min(d, key=d.get)[3]); sys.exit()

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
os.makedirs("plots", exist_ok=True)

class Tee:
    def __init__(self, *f): self.f = f
    def write(self, s): [x.write(s) for x in self.f]
    def flush(self): [x.flush() for x in self.f]
sys.stdout = Tee(sys.__stdout__, open("plots/derived.txt", "w"))

def save(name, xl, yl, logx=False, logy=False):
    plt.xlabel(xl); plt.ylabel(yl)
    if logx: plt.xscale("log", base=2)
    if logy: plt.yscale("log")
    plt.grid(True, alpha=.3); plt.legend(); plt.tight_layout()
    plt.savefig(f"plots/{name}.png", dpi=160); plt.close()

omp = read("omp")
base = next((v for k, v in omp.items() if k[0] == "seq"), None)
if base:
    for ver in ("diag", "tiled"):
        pts = sorted((k[4], base / v) for k, v in omp.items() if k[0] == ver)
        plt.plot(*zip(*pts), marker="o", label=ver)
    plt.plot([p for p, _ in pts], [p for p, _ in pts], "k--", label="ideal")
    save("1_openmp_speedup", "threads", "speedup")

alpha = beta = None
if os.path.exists("logs/pingpong.csv"):
    r = [(int(x["bytes"]), float(x["seconds"])) for x in csv.DictReader(open("logs/pingpong.csv"))]
    # least squares on the relative error, so small and large messages both count
    w = [1 / t ** 2 for _, t in r]
    S = sum(w); Sx = sum(a * n for a, (n, _) in zip(w, r)); Sy = sum(a * t for a, (_, t) in zip(w, r))
    Sxx = sum(a * n * n for a, (n, _) in zip(w, r)); Sxy = sum(a * n * t for a, (n, t) in zip(w, r))
    beta = (S * Sxy - Sx * Sy) / (S * Sxx - Sx * Sx); alpha = (Sy - beta * Sx) / S
    print(f"alpha = {alpha:.3e} s   beta = {beta:.3e} s/byte")
    plt.plot(*zip(*r), "o", label="measured")
    plt.plot([n for n, _ in r], [alpha + beta * n for n, _ in r], label="alpha + beta*n")
    save("2_pingpong", "message size (bytes)", "one-way time (s)", True, True)

bh = read("mpi_bh")
if bh and base and alpha is not None:
    pts = sorted((k[3], v) for k, v in bh.items())
    _, N, M, _, P = next(iter(bh))
    seq_n = next(k for k in omp if k[0] == "seq")
    tc = base / (seq_n[1] * seq_n[2])
    def model(B):
        nb = math.ceil(N / B)
        return (nb + P - 1) * B * (M / P) * tc + (nb + P - 2) * (alpha + beta * 4 * (B + 1)) * (P > 1)
    den = (P - 1) * M * tc / P + 4 * beta * (P - 2)
    print(f"t_c = {tc:.3e} s   P = {P}")
    if P > 1 and den > 0:
        print(f"predicted optimal Bh* = {math.sqrt(N * (alpha + 4 * beta) / den):.1f}")
    for b, t in pts:
        print(f"Bh={b} measured={t:.3f} predicted={model(b):.3f} ratio={t/model(b):.2f}")
    plt.plot(*zip(*pts), "o-", label="measured")
    plt.plot([b for b, _ in pts], [model(b) for b, _ in pts], "--", label="model")
    save("3_model_Bh", "block height Bh", "time (s)", True, True)

for name, weak in (("mpi_strong", False), ("mpi_weak", True)):
    d = read(name)
    if d:
        pts = sorted((k[4], v) for k, v in d.items()); t1 = pts[0][1]
        eff = [t1 / t if weak else t1 / t / p for p, t in pts]
        for (p, t), e in zip(pts, eff):
            print(f"{name}: P={p} time={t:.3f} " + (f"efficiency={e:.2f}" if weak else f"speedup={t1/t:.2f} efficiency={e:.2f}"))
        plt.plot([p for p, _ in pts], eff, "o-", label="efficiency")
        save(f"4_{name}", "ranks P", "efficiency")

gt = read("gpu_tile")
if gt:
    for ver in ("tiled", "opt"):
        pts = sorted((k[3], k[1] * k[2] / v / 1e9) for k, v in gt.items() if k[0] == ver)
        plt.plot(*zip(*pts), "o-", label=ver)
    save("5_cuda_tile_size", "tile size T", "GCUPS", True)
g = read("gpu")
if g:
    d = {k[0]: k[1] * k[2] / v / 1e9 for k, v in g.items() if k[0] != "seq"}
    plt.bar(list(d), list(d.values()), label="GCUPS"); save("5_cuda_versions", "kernel", "GCUPS")

# summary table. Baseline for every speedup: sequential run of logs/summary.log
# (the laptop). GPU rows also show the speedup over the GPU host's own CPU.
cpu, gpu = read("summary"), read("gpu")
seq = lambda d: next((v for k, v in d.items() if k[0] == "seq"), None)
if seq(cpu):
    rows = ["| version | workers | N x M | time (s) | GCUPS | speedup (laptop seq) | speedup (GPU host seq) |",
            "|---|---|---|---|---|---|---|"]
    for d, on_gpu in ((cpu, False), (gpu, True)):
        for (ver, N, M, _, w), t in d.items():
            if on_gpu and ver == "seq":
                ver = "seq (GPU host)"
            host = f"{seq(d)/t:.2f}" if on_gpu else "-"
            rows.append(f"| {ver} | {w} | {N} x {M} | {t:.3f} | {N*M/t/1e9:.3f} | {seq(cpu)/t:.2f} | {host} |")
    open("plots/6_summary.md", "w").write("\n".join(rows) + "\n"); print("\n".join(rows))
