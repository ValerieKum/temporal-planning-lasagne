"""AI temporal planning, the lasagne problem.

The classic teaching example for temporal planning: cooking a lasagne. Every
step is a durative action with a fixed length and at-start dependencies, run
under real resource limits (one cook's hands, two hob rings, one oven). Do the
steps one at a time and it takes 137 minutes. Overlap them, the way a temporal
planner does, and the same meal is ready in 95. The long pole is the ragu, so
everything that fits inside its 40 minutes is free.

This render is widescreen: on the left a high-level kitchen animation cooks the
plan in real time (pots steam, the dish builds its layers, the oven glows), and
on the right the same plan is laid out as a timeline table, one bar per step,
with the headline comparison 137 minutes back to back versus 95 in parallel. A
playhead sweeps the plan's 95 minute clock and the active steps light up.

Run:
    python search/lasagna_planning.py
    python search/lasagna_planning.py --save lasagna.gif
    python search/lasagna_planning.py --save ../public/demos/lasagna-scheduling.mp4
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.viz import (ACCENTS, PALETTE, caption, save_animation,
                        strip_axes, use_headless_if_saving)

# ---- tunables -------------------------------------------------------------
# Each action: name, label, duration (min), at-start deps, resource it needs.
# Resources have a capacity: hands=1, hob=2 rings, oven=1, counter=1 (resting).
ACTIONS = [
    # name        label        dur  deps                                      resource
    ("ragu",      "ragu",       40,  (),                                       "hob"),
    ("bechamel",  "bechamel",   15,  (),                                       "hob"),
    ("pasta",     "boil pasta", 10,  (),                                       "hob"),
    ("cheese",    "grate",       5,  (),                                       "hands"),
    ("preheat",   "preheat",    12,  (),                                       "oven"),
    ("assemble",  "assemble",   10,  ("ragu", "bechamel", "pasta", "cheese"),  "hands"),
    ("bake",      "bake",       35,  ("assemble", "preheat"),                  "oven"),
    ("rest",      "rest",       10,  ("bake",),                                "counter"),
]
CAPACITY = {"hands": 1, "hob": 2, "oven": 1, "counter": 1}
CRITICAL = {"ragu", "assemble", "bake", "rest"}     # the long pole through the plan

# Output frame, widescreen so it fills the card / modal header and stays sharp.
W_PX, H_PX = 1200, 675
DPI = 100
FPS = 20
HOLD_FRAMES = 26        # freeze on the finished plan before looping


def schedule_parallel(actions):
    """Greedy list scheduler: place each action at the earliest time its deps
    are done and a lane of its resource is free. Returns name -> (start, finish,
    resource, lane_index)."""
    dur = {a[0]: a[2] for a in actions}
    deps = {a[0]: a[3] for a in actions}
    res = {a[0]: a[4] for a in actions}
    free = {r: [0.0] * c for r, c in CAPACITY.items()}    # per-lane free time
    placed: dict[str, tuple[float, float, str, int]] = {}

    todo = [a[0] for a in actions]
    while todo:
        # ready = deps already placed; break ties by longest duration first so
        # the critical work grabs a lane before the short fillers do.
        ready = [n for n in todo if all(d in placed for d in deps[n])]
        ready.sort(key=lambda n: -dur[n])
        n = ready[0]
        ready_at = max((placed[d][1] for d in deps[n]), default=0.0)
        lanes = free[res[n]]
        lane = int(np.argmin(lanes))
        start = max(ready_at, lanes[lane])
        finish = start + dur[n]
        lanes[lane] = finish
        placed[n] = (start, finish, res[n], lane)
        todo.remove(n)
    return placed


def schedule_sequential(actions):
    """One cook, one task at a time, in listed order. Returns the makespan."""
    return float(sum(a[2] for a in actions))


def res_label(resource, lane):
    if resource == "hob":
        return f"hob {lane + 1}"
    if resource == "counter":
        return "counter"
    return resource


# ---------------------------------------------------------------------------
# Left panel: a high-level kitchen that cooks the plan as the clock advances.
# ---------------------------------------------------------------------------
def _steam(ax, x, y0, t, color, n=9, h=1.3, amp=0.16, alpha=0.45):
    ys = np.linspace(y0, y0 + h, n)
    xs = x + amp * np.sin(1.1 * ys + t * 0.5)
    ax.plot(xs, ys, color=color, lw=1.3, alpha=alpha, solid_capstyle="round")


def _pot(ax, cx, base, w, color, hot, t):
    from matplotlib.patches import Rectangle
    body = Rectangle((cx - w / 2, base), w, 0.55, facecolor=PALETTE["grid"],
                     edgecolor=PALETTE["ink"], lw=1.4, alpha=0.95)
    ax.add_patch(body)
    # broth surface, brighter when the ring is on
    ax.add_patch(Rectangle((cx - w / 2 + 0.06, base + 0.42), w - 0.12, 0.12,
                           facecolor=color, edgecolor="none",
                           alpha=0.95 if hot else 0.4))
    ax.plot([cx - w / 2 - 0.12, cx - w / 2], [base + 0.4, base + 0.4],
            color=PALETTE["ink"], lw=1.4)        # little handle
    if hot:
        _steam(ax, cx, base + 0.6, t, PALETTE["ink"])


def _cook(ax, cx, hip, stir):
    ink = PALETTE["ink"]
    from matplotlib.patches import Circle
    ax.add_patch(Circle((cx, hip + 1.85), 0.42, fill=False, ec=ink, lw=2.2))
    ax.plot([cx, cx], [hip + 1.43, hip], color=ink, lw=2.2)          # torso
    ax.plot([cx, cx - 0.45], [hip, hip - 0.95], color=ink, lw=2.2)   # leg
    ax.plot([cx, cx + 0.45], [hip, hip - 0.95], color=ink, lw=2.2)   # leg
    ax.plot([cx, cx - 0.72], [hip + 1.05, hip + 0.45], color=ink, lw=2.2)  # arm
    ang = 0.5 * np.sin(stir) - 0.35                                   # stirring arm
    hx, hy = cx + 0.78 * np.cos(ang), (hip + 0.95) + 0.78 * np.sin(ang)
    ax.plot([cx, hx], [hip + 1.05, hy], color=ink, lw=2.2)
    ax.plot([hx, hx + 0.05], [hy, hy - 0.5], color=PALETTE["ink"],
            lw=1.4, alpha=0.7)                                        # spoon


def draw_scene(ax, t, active):
    from matplotlib.patches import FancyBboxPatch, Rectangle
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    strip_axes(ax)

    prep = any(s in active for s in ("ragu", "bechamel", "pasta"))
    preheating = "preheat" in active
    baking = "bake" in active
    assembling = "assemble" in active
    resting = "rest" in active

    # --- oven, bottom-left ---------------------------------------------------
    glow = 0.0
    if preheating:
        glow = 0.22
    if baking:
        glow = 0.45 + 0.18 * (0.5 + 0.5 * np.sin(t * 0.7))
    ax.add_patch(FancyBboxPatch((0.7, 0.6), 4.6, 3.5,
                 boxstyle="round,pad=0.02,rounding_size=0.18",
                 facecolor=PALETTE["grid"], edgecolor=PALETTE["ink"], lw=2))
    ax.add_patch(FancyBboxPatch((1.0, 0.95), 4.0, 2.4,
                 boxstyle="round,pad=0.02,rounding_size=0.12",
                 facecolor=PALETTE["orange"], edgecolor="none", alpha=glow))
    ax.plot([1.0, 5.0], [3.55, 3.55], color=PALETTE["ink"], lw=1.4, alpha=0.6)
    ax.plot([1.7, 4.3], [3.78, 3.78], color=PALETTE["ink"], lw=2.4, alpha=0.7)
    if preheating or baking:
        ax.text(4.75, 3.05, "200" + chr(176) + "C", ha="right", va="center",
                color=PALETTE["ink"], fontsize=11, family="monospace",
                alpha=0.85)

    # --- counter line --------------------------------------------------------
    ax.plot([0.2, 9.8], [4.25, 4.25], color=PALETTE["ink"], lw=1.2, alpha=0.3)

    # --- hobs with pots, while prep is happening ----------------------------
    _pot(ax, 6.6, 4.3, 1.3, PALETTE["pink"], "ragu" in active, t)       # ragu pot
    _pot(ax, 8.5, 4.3, 1.1, PALETTE["cyan"],
         ("bechamel" in active or "pasta" in active), t + 1.7)          # 2nd ring

    # --- the lasagne dish: builds layers, bakes, then rests -----------------
    layers = [PALETTE["pink"], PALETTE["ink"], PALETTE["orange"], PALETTE["hot"]]
    if assembling:
        place_at = [41.0, 43.5, 46.0, 48.5]
        n = sum(1 for p in place_at if t >= p)
        dx, dy = 6.4, 4.3            # on the counter
    elif baking or resting:
        n = 4
        dx, dy = 1.6, 1.05          # inside the oven (or out, resting)
        if resting:
            dx, dy = 6.4, 4.3
    else:
        n = 0
        dx, dy = 6.4, 4.3
    if n > 0:
        dish_w = 2.8
        ax.add_patch(Rectangle((dx, dy), dish_w, 0.18, facecolor=PALETTE["grid"],
                               edgecolor=PALETTE["ink"], lw=1.4))   # dish base
        for i in range(n):
            ax.add_patch(Rectangle((dx + 0.1, dy + 0.18 + i * 0.26),
                                   dish_w - 0.2, 0.24, facecolor=layers[i],
                                   edgecolor="none", alpha=0.92))
        if resting:
            _steam(ax, dx + dish_w * 0.35, dy + 1.2, t, PALETTE["ink"], h=1.1)
            _steam(ax, dx + dish_w * 0.65, dy + 1.2, t + 2, PALETTE["ink"], h=1.1)

    # --- the cook, stirring while there is prep on the hob -------------------
    _cook(ax, 8.0, 5.6, stir=t * 0.9 if prep or assembling else 0.0)

    # --- "now" strip ---------------------------------------------------------
    now = " + ".join(label_of[s] for s in
                     [a[0] for a in ACTIONS] if s in active) or "done"
    ax.text(5.0, 9.4, "now:  " + now, ha="center", va="center",
            color=PALETTE["ink"], fontsize=12, family="monospace", alpha=0.9)


# ---------------------------------------------------------------------------
# Right panel: the plan as a timeline table, one bar per step.
# ---------------------------------------------------------------------------
def draw_table(ax, t, par, seq_makespan, plan_makespan, colour):
    from matplotlib.patches import Rectangle
    ax.set_xlim(-54, 104)
    ax.set_ylim(-1.6, 9.6)
    strip_axes(ax)

    # header: the comparison that is the whole point
    ax.text(-52, 9.0, "one cook, back to back", color=PALETTE["ink"],
            fontsize=12, family="monospace", alpha=0.55, va="center")
    ax.text(102, 9.0, f"{int(seq_makespan)} min", color=PALETTE["ink"],
            fontsize=13, family="monospace", alpha=0.55, va="center", ha="right")
    ax.text(-52, 8.2, "scheduled in parallel", color=PALETTE["hot"],
            fontsize=12, family="monospace", alpha=0.95, va="center")
    ax.text(102, 8.2, f"{int(plan_makespan)} min", color=PALETTE["hot"],
            fontsize=15, family="monospace", va="center", ha="right")
    ax.plot([-52, 102], [7.55, 7.55], color=PALETTE["ink"], lw=1, alpha=0.2)

    order = sorted(par.items(), key=lambda kv: (kv[1][0], -(kv[1][1] - kv[1][0])))
    rows = len(order)
    for i, (name, (s, f, r, lane)) in enumerate(order):
        y = 6.7 - i * (6.7 / (rows - 1))
        on = s <= t < f
        done = t >= f
        # active row highlight
        if on:
            ax.add_patch(Rectangle((-54, y - 0.42), 158, 0.84,
                                   facecolor=PALETTE["ink"], edgecolor="none",
                                   alpha=0.06))
        lab_alpha = 0.95 if (on or done) else 0.45
        ax.text(-52, y, label_of[name], color=PALETTE["ink"], fontsize=12,
                family="monospace", va="center", alpha=lab_alpha)
        ax.text(-20, y, res_label(r, lane), color=PALETTE["ink"], fontsize=9.5,
                family="monospace", va="center", alpha=lab_alpha * 0.7)
        # ghost bar (full span) + revealed fill up to the playhead
        ax.add_patch(Rectangle((s, y - 0.28), f - s, 0.56, facecolor=colour[name],
                               edgecolor="none", alpha=0.16))
        w = float(np.clip(t - s, 0.0, f - s))
        ax.add_patch(Rectangle((s, y - 0.28), w, 0.56, facecolor=colour[name],
                               edgecolor="none", alpha=0.95))
        ax.text(f + 1.5, y, f"{int(s)}-{int(f)}", color=PALETTE["ink"],
                fontsize=8.5, family="monospace", va="center",
                alpha=0.8 if (on or done) else 0.35)

    # time axis
    for tick in range(0, int(plan_makespan) + 1, 20):
        ax.plot([tick, tick], [-0.9, 7.0], color=PALETTE["ink"], lw=0.8,
                alpha=0.12)
        ax.text(tick, -1.25, f"{tick}", color=PALETTE["ink"], fontsize=8,
                family="monospace", ha="center", va="center", alpha=0.4)

    # playhead
    tp = min(t, plan_makespan)
    ax.plot([tp, tp], [-0.9, 7.2], color=PALETTE["ink"], lw=2, alpha=0.85)


label_of = {a[0]: a[1] for a in ACTIONS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", metavar="OUT.gif")
    args = ap.parse_args()
    use_headless_if_saving(args.save)

    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    par = schedule_parallel(ACTIONS)
    seq_makespan = schedule_sequential(ACTIONS)
    plan_makespan = max(f for _s, f, _r, _l in par.values())

    colour, ci = {}, 0
    for name, *_ in ACTIONS:
        if name in CRITICAL:
            colour[name] = PALETTE["hot"]
        else:
            colour[name] = ACCENTS[ci % len(ACCENTS)]
            ci += 1

    fig = plt.figure(figsize=(W_PX / DPI, H_PX / DPI), dpi=DPI)
    fig.patch.set_facecolor(PALETTE["bg"])
    gs = fig.add_gridspec(1, 2, width_ratios=[0.4, 0.6],
                          left=0.0, right=0.985, top=1.0, bottom=0.0, wspace=0.02)
    ax_scene = fig.add_subplot(gs[0, 0]); ax_scene.set_facecolor(PALETTE["bg"])
    ax_table = fig.add_subplot(gs[0, 1]); ax_table.set_facecolor(PALETTE["bg"])

    n_sweep = int(plan_makespan / 1.4) + 1
    total_frames = n_sweep + HOLD_FRAMES

    def render(frame):
        t = min(frame, n_sweep) / n_sweep * plan_makespan
        active = {n for n, (s, f, _r, _l) in par.items() if s <= t < f}
        ax_scene.clear(); ax_table.clear()
        ax_scene.set_facecolor(PALETTE["bg"]); ax_table.set_facecolor(PALETTE["bg"])
        draw_scene(ax_scene, t, active)
        draw_table(ax_table, t, par, seq_makespan, plan_makespan, colour)
        caption(ax_scene, f"t = {int(round(t)):>2} min")
        return []

    anim = FuncAnimation(fig, render, frames=total_frames, interval=1000 / FPS,
                         blit=False)

    if args.save:
        save_animation(anim, args.save, fps=FPS)
    else:
        plt.show()


if __name__ == "__main__":
    main()
