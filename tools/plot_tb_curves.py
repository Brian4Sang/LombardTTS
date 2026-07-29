#!/usr/bin/env python3
"""Render training curves from tensorboard event files to light/dark PNGs.

Usage (from the CosyVoice example dir that contains tensorboard/):
    python tools/plot_tb_curves.py --tb tensorboard --out <repo>/assets/curves
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

# categorical palette (fixed slot order), light / dark variants
PAL = {
    "light": ["#2a78d6", "#008300", "#e87ba4", "#eda100", "#1baf7a"],
    "dark":  ["#3987e5", "#008300", "#d55181", "#c98500", "#199e70"],
}
THEME = {
    "light": dict(surface="#fcfcfb", text="#0b0b0b", text2="#52514e", grid="#e9e8e4"),
    "dark":  dict(surface="#1a1a19", text="#ffffff", text2="#c3c2b7", grid="#2c2c2a"),
}

LM_RUNS = [  # (run dir, display name)
    ("cosyvoice3_noise_adapter/llm",           "K=1 adapter (0.69M)"),
    ("cosyvoice3_noise_k4/llm",                "K=4 prefix (2.23M)"),
    ("cosyvoice3_noise_k8/llm",                "K=8 prefix (4.07M)"),
    ("cosyvoice3_noise_lora_ffn_all_lr2e5/llm", "FFN-LoRA fixed / V6 (7.3M)"),
]
FLOW_RUN = "cosyvoice3_noise_flow/flow"


def _files(run_dir):
    import glob
    return sorted(glob.glob(os.path.join(run_dir, "events*")), key=os.path.getmtime)


def scalars(run_dir, tag):
    # last (most recent) event file wins for per-step tags
    ea = EventAccumulator(_files(run_dir)[-1], size_guidance={"scalars": 0})
    ea.Reload()
    s = ea.Scalars(tag)
    return np.array([e.step for e in s]), np.array([e.value for e in s])


def cv_by_epoch(run_dir, tag):
    # merge event files oldest-first; a restarted run's later file
    # overrides the aborted attempt on overlapping epochs
    merged = {}
    for f in _files(run_dir):
        ea = EventAccumulator(f, size_guidance={"scalars": 0})
        ea.Reload()
        try:
            ep = [e.value for e in ea.Scalars("CV/epoch")]
            val = [e.value for e in ea.Scalars(tag)]
        except KeyError:
            continue
        for e, v in zip(ep, val):
            merged[e] = v
    uniq = np.array(sorted(merged))
    return uniq, np.array([merged[u] for u in uniq])


def ema(x, a=0.999):
    y = np.empty_like(x)
    m = x[0]
    for i, v in enumerate(x):
        m = a * m + (1 - a) * v
        y[i] = m
    return y


def style_ax(ax, th):
    ax.set_facecolor(th["surface"])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(th["grid"])
    ax.grid(True, color=th["grid"], linewidth=0.8, alpha=0.9)
    ax.set_axisbelow(True)
    ax.tick_params(colors=th["text2"], labelsize=9, length=0)


def new_fig(th, title, xlab, ylab):
    fig, ax = plt.subplots(figsize=(8.6, 4.3), dpi=180)
    fig.patch.set_facecolor(th["surface"])
    style_ax(ax, th)
    ax.set_title(title, color=th["text"], fontsize=12, fontweight="bold", loc="left", pad=12)
    ax.set_xlabel(xlab, color=th["text2"], fontsize=9.5)
    ax.set_ylabel(ylab, color=th["text2"], fontsize=9.5)
    return fig, ax


def legend(ax, th, loc="upper right"):
    lg = ax.legend(loc=loc, fontsize=9, frameon=True, facecolor=th["surface"],
                   edgecolor="none", framealpha=0.92)
    for t in lg.get_texts():
        t.set_color(th["text"])
    return lg


def save(fig, out, name, mode):
    path = os.path.join(out, f"{name}_{mode}.png")
    fig.savefig(path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print("->", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tb", default="tensorboard")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    lm = [(name, cv_by_epoch(os.path.join(args.tb, run), "CV/loss"),
           cv_by_epoch(os.path.join(args.tb, run), "CV/acc")) for run, name in LM_RUNS]
    fl_step, fl_loss = scalars(os.path.join(args.tb, FLOW_RUN), "TRAIN/loss")
    fl_cv = cv_by_epoch(os.path.join(args.tb, FLOW_RUN), "CV/loss")

    for mode in ("light", "dark"):
        th, pal = THEME[mode], PAL[mode]

        fig, ax = new_fig(th, "LM-side conditioning — validation token loss",
                          "epoch", "CV loss")
        for c, (name, (ep, cv), _) in zip(pal, lm):
            ax.plot(ep, cv, color=c, linewidth=2, label=name)
        b = lm[3][1]
        i = int(np.argmin(b[1]))
        ax.scatter([b[0][i]], [b[1][i]], s=26, color=pal[3], zorder=5)
        ax.annotate(f"best {b[1][i]:.3f} @ep{int(b[0][i])}", (b[0][i], b[1][i]),
                    xytext=(8, 10), textcoords="offset points", fontsize=8.5, color=th["text2"])
        legend(ax, th)
        save(fig, args.out, "lm_cv_loss", mode)

        fig, ax = new_fig(th, "LM-side conditioning — validation token accuracy",
                          "epoch", "CV acc")
        for c, (name, _, (ep, acc)) in zip(pal, lm):
            ax.plot(ep, acc, color=c, linewidth=2, label=name)
        legend(ax, th, loc="lower right")
        save(fig, args.out, "lm_cv_acc", mode)

        fig, ax = new_fig(th, "Flow-side conditioning — loss", "training step", "loss")
        keep = np.linspace(0, len(fl_step) - 1, min(600, len(fl_step))).astype(int)
        ax.plot(fl_step[keep], ema(fl_loss)[keep], color=pal[0], linewidth=2,
                label="train (EMA)")
        cv_steps = np.linspace(fl_step[0], fl_step[-1], len(fl_cv[0]))
        ax.plot(cv_steps, fl_cv[1], color=pal[3], linewidth=2, label="validation")
        legend(ax, th, loc="center right")
        save(fig, args.out, "flow_loss", mode)


if __name__ == "__main__":
    main()
