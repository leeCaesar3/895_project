"""
Simplified reproduction of P2CFed (Hu et al., "Accelerating Federated Learning
With Model Segmentation for Edge Networks", IEEE TGCN 2025) versus FedAvg.

What is kept from the paper
  * Model split into shallow layers (W_SL) and deep layers (W_DL).
  * Local training: U^f full updates, then U^p partial updates (shallow only),
    with the deep layers uploaded in parallel with the partial updates (Alg. 1).
  * Aggregation: weighted FedAvg of [W_SL(U^f+U^p); W_DL(U^f)]   (Eq. 8).
  * Simulated wireless edge network: devices at random distances, random CPU
    speeds, 28 GHz path loss, Shannon-rate uplink/downlink (Eqs. 9-16).
  * Settings from Sec. V-A: C=100 devices, 10 per round, batch 50, U^f=3,
    U^p=2, 20 MHz in 10 subchannels, f_i in [1,3]e9 cycles/s, d_i in [0,200] m.

What is simplified (the "simple version")
  * NO resource optimization (Sec. IV): the split layer is fixed, each selected
    device gets one equal subchannel, and power is split equally.
  * A small CNN instead of ResNet-18; its fully connected layers hold ~98% of
    the parameters, mirroring the paper's point that deep layers are the bulk.

Timing is SIMULATED: no edge hardware is needed. Accuracy/loss come from real
training; each round's latency comes from the formulas below and is added to a
simulated clock, which is the x-axis of the paper's latency results.

Usage
  python p2cfed_simple.py                       # IID Fashion-MNIST, 3 seeds
  python p2cfed_simple.py --partition noniid    # 2 label shards per device
  python p2cfed_simple.py --rounds 200 --seeds 5 --target-loss 0.4
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets


# ----------------------------------------------------------------------------
# Command-line settings (defaults follow Sec. V-A of the paper where it gives them)
# ----------------------------------------------------------------------------
def get_args():
    p = argparse.ArgumentParser()
    # Federated learning
    p.add_argument("--num-devices", type=int, default=100)      # C
    p.add_argument("--per-round", type=int, default=10)         # |C_t|
    p.add_argument("--rounds", type=int, default=150)           # T
    p.add_argument("--batch", type=int, default=50)             # b
    p.add_argument("--uf", type=int, default=3)                 # U^f full updates
    p.add_argument("--up", type=int, default=2)                 # U^p partial updates
    p.add_argument("--lr", type=float, default=0.1)             # eta_0
    p.add_argument("--lr-decay", type=float, default=0.01)      # eta_t = eta_0 / (1 + decay*t)
    p.add_argument("--partition", choices=["iid", "noniid"], default="iid")
    p.add_argument("--target-loss", type=float, default=0.4)
    p.add_argument("--seeds", type=int, default=3)
    # Wireless network
    p.add_argument("--bandwidth-mhz", type=float, default=20.0)  # total bandwidth
    p.add_argument("--subchannels", type=int, default=10)        # M
    p.add_argument("--carrier-ghz", type=float, default=28.0)
    p.add_argument("--max-dist", type=float, default=200.0)      # d_i ~ U(1, max_dist) m
    p.add_argument("--p-server-dbm-hz", type=float, default=-50.0)
    p.add_argument("--noise-dbm-hz", type=float, default=-174.0)
    p.add_argument("--p-device-max-dbm", type=float, default=31.75)
    p.add_argument("--p-total-dbm", type=float, default=36.99)
    p.add_argument("--antenna-gain-db", type=float, default=15.0)  # G (not given in paper)
    p.add_argument("--los-prob", type=float, default=0.5)          # (not given in paper)
    # Computation
    p.add_argument("--f-min", type=float, default=1e9)           # CPU cycles/s
    p.add_argument("--f-max", type=float, default=3e9)
    p.add_argument("--cycles-per-flop", type=float, default=1.0) # upsilon_i
    p.add_argument("--data-root", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
    p.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
    return p.parse_args()


# ----------------------------------------------------------------------------
# Model: shallow part = conv layers, deep part = fully connected layers
# ----------------------------------------------------------------------------
class SplitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.shallow = nn.Sequential(                       # W_SL
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 28 -> 14
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 14 -> 7
        )
        self.deep = nn.Sequential(                          # W_DL
            nn.Flatten(), nn.Linear(32 * 7 * 7, 128), nn.ReLU(), nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.deep(self.shallow(x))


def n_params(module):
    return sum(p.numel() for p in module.parameters())


def forward_flops_per_sample():
    """rho_L: forward FLOPs for one sample (2 FLOPs per multiply-accumulate)."""
    conv1 = 2 * (1 * 3 * 3) * 16 * 28 * 28
    conv2 = 2 * (16 * 3 * 3) * 32 * 14 * 14
    fc1 = 2 * 1568 * 128
    fc2 = 2 * 128 * 10
    return conv1 + conv2 + fc1 + fc2


# ----------------------------------------------------------------------------
# Data and partitions
# ----------------------------------------------------------------------------
def load_data(root):
    tr = datasets.FashionMNIST(root, train=True, download=True)
    te = datasets.FashionMNIST(root, train=False, download=True)
    norm = lambda x: ((x.float() / 255.0) - 0.2860) / 0.3530
    return (norm(tr.data).unsqueeze(1), tr.targets.clone(),
            norm(te.data).unsqueeze(1), te.targets.clone())


def partition(labels, num_devices, kind, rng):
    n = len(labels)
    if kind == "iid":
        return np.array_split(rng.permutation(n), num_devices)
    # Non-IID (McMahan et al.): sort by label, cut into 2*C shards, give each device 2 shards
    order = np.argsort(labels.numpy(), kind="stable")
    shards = np.array_split(order, 2 * num_devices)
    ids = rng.permutation(2 * num_devices)
    return [np.concatenate([shards[ids[2 * k]], shards[ids[2 * k + 1]]]) for k in range(num_devices)]


# ----------------------------------------------------------------------------
# Simulated edge network: latency formulas
# ----------------------------------------------------------------------------
def dbm_to_w(dbm):
    return 10 ** ((dbm - 30) / 10)


class EdgeNetwork:
    """Devices with fixed distance, LoS/NLoS state and CPU speed (the paper assumes
    slowly changing average channels, so these do not change across rounds)."""

    def __init__(self, a, rng, bits_sl, bits_dl, flops_iter):
        C = a.num_devices
        self.a = a
        self.dist = rng.uniform(1.0, a.max_dist, C)
        self.los = rng.random(C) < a.los_prob
        self.f = rng.uniform(a.f_min, a.f_max, C)
        self.bits_sl, self.bits_dl = bits_sl, bits_dl
        self.B = a.bandwidth_mhz * 1e6 / a.subchannels           # B_m (Hz)
        self.G = 10 ** (a.antenna_gain_db / 10)
        self.N0 = dbm_to_w(a.noise_dbm_hz)                        # W/Hz
        self.T_iter = a.cycles_per_flop * flops_iter / self.f     # T_iter_i (s): FP + BP of one batch

    def gain(self, i):
        """Average channel gain h(F, d): free-space loss at 1 m, then d^-n (n = 2.1 LoS, 3.4 NLoS)."""
        lam = 3e8 / (self.a.carrier_ghz * 1e9)
        n = 2.1 if self.los[i] else 3.4
        return (lam / (4 * math.pi)) ** 2 * self.dist[i] ** (-n)

    def round_latency(self, selected, method):
        a = self.a
        # Downlink broadcast (Eqs. 9-10): all M subchannels, rate set by the weakest selected device
        h_min = min(self.gain(i) for i in selected)
        r_down = a.subchannels * self.B * math.log2(1 + h_min * dbm_to_w(a.p_server_dbm_hz) * self.G / self.N0)
        T_down = (self.bits_sl + self.bits_dl) / r_down
        # Uplink (Eq. 13), SIMPLE allocation: one subchannel per device, equal power split
        p_dev_w = min(dbm_to_w(a.p_device_max_dbm), dbm_to_w(a.p_total_dbm) / len(selected))
        psd = p_dev_w / self.B
        times = []
        for i in selected:
            r_up = self.B * math.log2(1 + self.gain(i) * psd * self.G / self.N0)
            t_it = self.T_iter[i]
            if method == "fedavg":
                # train U = U^f + U^p iterations, THEN upload the whole model
                t = T_down + (a.uf + a.up) * t_it + (self.bits_sl + self.bits_dl) / r_up
            else:
                # P2CFed (Eq. 7): deep-layer upload overlaps the partial updates
                t = (T_down + a.uf * t_it
                     + max(a.up * t_it, self.bits_dl / r_up)
                     + self.bits_sl / r_up)
            times.append(t)
        return max(times)  # the round ends when the slowest selected device finishes (Eq. 16)


# ----------------------------------------------------------------------------
# Local training
# ----------------------------------------------------------------------------
def sgd_step(params, lr):
    with torch.no_grad():
        for p in params:
            if p.grad is not None:
                p -= lr * p.grad


def local_update(global_model, x, y, a, lr, method, gen):
    model = SplitCNN()
    model.load_state_dict(global_model.state_dict())
    model.train()
    sl_params, all_params = list(model.shallow.parameters()), list(model.parameters())

    def batch():
        idx = torch.randint(0, len(y), (a.batch,), generator=gen)
        return x[idx], y[idx]

    if method == "fedavg":
        for _ in range(a.uf + a.up):                    # U full updates
            xb, yb = batch()
            model.zero_grad()
            F.cross_entropy(model(xb), yb).backward()
            sgd_step(all_params, lr)
        return model.state_dict()

    # P2CFed, Phase A: U^f full updates (Eq. 5)
    for _ in range(a.uf):
        xb, yb = batch()
        model.zero_grad()
        F.cross_entropy(model(xb), yb).backward()
        sgd_step(all_params, lr)
    deep_snapshot = {k: v.clone() for k, v in model.deep.state_dict().items()}  # W_DL(t, U^f) -> upload now

    # Phase B: U^p partial updates, shallow layers only (Eq. 6: gradient [G_SL; 0])
    for _ in range(a.up):
        xb, yb = batch()
        model.zero_grad()
        F.cross_entropy(model(xb), yb).backward()   # BP still passes through the deep layers
        sgd_step(sl_params, lr)                     # but only W_SL is updated

    model.deep.load_state_dict(deep_snapshot)       # (unchanged anyway; makes Eq. 8 explicit)
    return model.state_dict()                       # [W_SL(U^f+U^p); W_DL(U^f)]


def fedavg_aggregate(states, sizes):
    total = sum(sizes)
    return {k: sum(s[k] * (n / total) for s, n in zip(states, sizes)) for k in states[0]}


@torch.inference_mode()
def evaluate(model, x, y, bs=500):
    model.eval()
    loss, correct = 0.0, 0
    for i in range(0, len(y), bs):
        out = model(x[i:i + bs])
        loss += F.cross_entropy(out, y[i:i + bs], reduction="sum").item()
        correct += (out.argmax(1) == y[i:i + bs]).sum().item()
    return loss / len(y), correct / len(y)


# ----------------------------------------------------------------------------
# One full run (one seed): both methods see the same devices, selections and batches
# ----------------------------------------------------------------------------
def run_seed(a, seed, data):
    x_tr, y_tr, x_te, y_te = data
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    parts = partition(y_tr, a.num_devices, a.partition, rng)

    probe = SplitCNN()
    bits_sl, bits_dl = 32 * n_params(probe.shallow), 32 * n_params(probe.deep)
    rho = forward_flops_per_sample()
    flops_iter = a.batch * (rho + 2 * rho)          # FP + BP (BP ~ 2x FP); same for full and partial (Sec. IV-B)
    net = EdgeNetwork(a, rng, bits_sl, bits_dl, flops_iter)

    init_state = SplitCNN().state_dict()
    selections = [np.random.default_rng(seed * 1000 + t).choice(a.num_devices, a.per_round, replace=False)
                  for t in range(a.rounds)]

    results = {}
    for method in ("fedavg", "p2cfed"):
        model = SplitCNN()
        model.load_state_dict(init_state)
        clock = 0.0
        loss, acc = evaluate(model, x_te, y_te)
        hist = [{"round": 0, "time": 0.0, "test_loss": loss, "test_acc": acc}]
        for t in range(a.rounds):
            lr = a.lr / (1 + a.lr_decay * t)
            sel = selections[t]
            states, sizes = [], []
            for i in sel:
                gen = torch.Generator().manual_seed(seed * 100000 + t * 1000 + int(i))
                idx = parts[i]
                states.append(local_update(model, x_tr[idx], y_tr[idx], a, lr, method, gen))
                sizes.append(len(idx))
            model.load_state_dict(fedavg_aggregate(states, sizes))
            clock += net.round_latency(sel, method)
            loss, acc = evaluate(model, x_te, y_te)
            hist.append({"round": t + 1, "time": clock, "test_loss": loss, "test_acc": acc})
        results[method] = hist
        print(f"  seed {seed} {method:7s}: final test loss {hist[-1]['test_loss']:.4f}, "
              f"acc {hist[-1]['test_acc']:.4f}, simulated time {clock:.1f} s", flush=True)
    results["model"] = {"shallow_params": n_params(probe.shallow), "deep_params": n_params(probe.deep),
                        "flops_per_iter": flops_iter}
    return results


def first_hit(hist, target):
    for h in hist:
        if h["test_loss"] <= target:
            return h["round"], h["time"]
    return None, None


# ----------------------------------------------------------------------------
# Main: run seeds, summarize, plot
# ----------------------------------------------------------------------------
def main():
    a = get_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    data = load_data(a.data_root)
    t0 = time.time()
    runs = []
    for s in range(a.seeds):
        runs.append(run_seed(a, s, data))

    m = runs[0]["model"]
    print(f"\nModel: {m['shallow_params']:,} shallow params, {m['deep_params']:,} deep params "
          f"({100 * m['deep_params'] / (m['shallow_params'] + m['deep_params']):.1f}% deep)")
    print(f"Partition: {a.partition} | U^f={a.uf}, U^p={a.up} | target test loss {a.target_loss}\n")

    summary = {}
    print(f"{'Method':8s} {'Rounds to target':>17s} {'Time to target (s)':>19s} "
          f"{'Mean round (s)':>15s} {'Final acc':>10s}")
    for method in ("fedavg", "p2cfed"):
        hits = [first_hit(r[method], a.target_loss) for r in runs]
        rounds = [h[0] for h in hits if h[0] is not None]
        times = [h[1] for h in hits if h[1] is not None]
        mean_round = np.mean([r[method][-1]["time"] / a.rounds for r in runs])
        final_acc = np.mean([r[method][-1]["test_acc"] for r in runs])
        summary[method] = {
            "rounds_to_target": float(np.mean(rounds)) if len(rounds) == len(runs) else None,
            "time_to_target_s": float(np.mean(times)) if len(times) == len(runs) else None,
            "mean_round_latency_s": float(mean_round), "final_test_acc": float(final_acc)}
        rt = f"{np.mean(rounds):.1f}" if len(rounds) == len(runs) else "not reached"
        tt = f"{np.mean(times):.1f}" if len(times) == len(runs) else "not reached"
        print(f"{method:8s} {rt:>17s} {tt:>19s} {mean_round:>15.2f} {final_acc:>10.4f}")
    fa, pc = summary["fedavg"]["time_to_target_s"], summary["p2cfed"]["time_to_target_s"]
    if fa and pc:
        print(f"\nP2CFed reaches test loss {a.target_loss} {100 * (1 - pc / fa):.1f}% faster "
              f"(simulated time, mean of {a.seeds} seeds)")
    print(f"(wall-clock run time {time.time() - t0:.0f} s)")

    tag = a.partition
    with open(os.path.join(a.out, f"p2cfed_results_{tag}.json"), "w") as f:
        json.dump({"args": vars(a), "summary": summary, "runs": runs}, f, indent=1)
    plot(a, runs, summary, os.path.join(a.out, f"p2cfed_vs_fedavg_{tag}.png"))


def plot(a, runs, summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"fedavg": "#2a78d6", "p2cfed": "#eb6834"}
    names = {"fedavg": "FedAvg (train, then upload)", "p2cfed": "P2CFed (pipelined upload)"}
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c3c2b7", "xtick.color": "#898781",
                         "ytick.color": "#898781", "axes.labelcolor": "#52514e"})
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for method in ("fedavg", "p2cfed"):
        T = np.mean([[h["time"] for h in r[method]] for r in runs], axis=0)
        R = [h["round"] for h in runs[0][method]]
        L = np.mean([[h["test_loss"] for h in r[method]] for r in runs], axis=0)
        A = np.mean([[h["test_acc"] for h in r[method]] for r in runs], axis=0)
        kw = dict(color=colors[method], lw=2, label=names[method])
        axes[0].plot(T, L, **kw)
        axes[1].plot(T, A, **kw)
        axes[2].plot(R, L, **kw)
        tt = summary[method]["time_to_target_s"]
        if tt:
            axes[0].axvline(tt, color=colors[method], lw=1, ls=":")
    axes[0].axhline(a.target_loss, color="#898781", lw=1, ls="--")
    titles = [("Test loss vs. simulated time", "Simulated training time (s)", "Test loss"),
              ("Test accuracy vs. simulated time", "Simulated training time (s)", "Test accuracy"),
              ("Test loss vs. communication round", "Round", "Test loss")]
    for ax, (t, xl, yl) in zip(axes, titles):
        ax.set_title(t, loc="left", fontsize=11.5, color="#0b0b0b")
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.grid(axis="y", color="#e1e0d9")
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False)
    fig.suptitle(f"P2CFed vs. FedAvg, Fashion-MNIST ({a.partition.upper()}), {a.num_devices} devices, "
                 f"{a.per_round}/round, U^f={a.uf}, U^p={a.up}, mean of {a.seeds} seeds",
                 x=0.01, ha="left", fontsize=12.5, color="#0b0b0b")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=150, facecolor="white")
    print("saved", path)


if __name__ == "__main__":
    main()
