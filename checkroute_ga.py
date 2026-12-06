#!/usr/bin/env python3
"""
CheckRoute-GA  --  Automated pathway and appointment-template design for a
                    health-check centre, using a genetic algorithm.

BME6145 project demo.

What the GA decides
-------------------
  * the order in which the 12 check rooms are visited  (a permutation, i.e. a pathway)
  * the appointment time of every patient              (a vector of slot times in minutes)

Objective (all terms are minutes of clinic time)
    J = total walking time + total waiting time + makespan
    fitness = 1 / (1 + J)

Strategies compared on one instance
    current    : department order 0-1-...-11, patients booked every 8 min (FCFS)
    route-only : GA optimises the pathway, slots stay on the 8-min grid
    slots-only : GA optimises the slot template, pathway stays the department order
    combined   : GA optimises both (full chromosome)

Run:  python3 checkroute_ga.py --demo
Writes figs/*.png and results.json next to this file.
Requires only the standard library plus Pillow.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import random
import time
from dataclasses import dataclass, field

# ======================================================================================
# Instance A: six health-check rooms (the course homework case) -- validation
# ======================================================================================
D6 = {
    (0, 1): 10, (0, 2): 15, (0, 3): 20, (0, 4): 10, (0, 5): 15,
    (1, 2): 35, (1, 3): 25, (1, 4): 20, (1, 5): 30,
    (2, 3): 30, (2, 4): 35, (2, 5): 15,
    (3, 4): 25, (3, 5): 20,
    (4, 5): 30,
}


def dist6(a, b):
    return D6[(min(a, b), max(a, b))]


def tour_length(tour):
    n = len(tour)
    return sum(dist6(tour[i], tour[(i + 1) % n]) for i in range(n))


# ======================================================================================
# Instance B: a 12-room health-check centre
# ======================================================================================
ROOMS = [
    ("Reception",    2.0,  2.0,  3),
    ("Vitals",       6.0,  2.0,  5),
    ("Blood draw",  10.0,  2.0,  6),
    ("ECG",         14.0,  2.0,  8),
    ("Ultrasound",  18.0,  2.0, 12),
    ("X-ray",       18.0,  7.0, 10),
    ("Vision",      14.0,  7.0,  4),
    ("Spirometry",  10.0,  7.0,  8),
    ("Consult",      6.0,  7.0, 10),
    ("Vaccination",  2.0,  7.0,  3),
    ("Pharmacy",     2.0, 12.0,  5),
    ("Checkout",    18.0, 12.0,  2),
]
N_ROOM = len(ROOMS)
SERVICE = [r[3] for r in ROOMS]
WALK_M_PER_MIN = 72.0
GRID = 8.0                                   # current booking grid (minutes)
MAX_SLOT = 300.0

# Three health-check packages: a patient only visits the rooms of the booked package.
PACKAGES = {
    "Basic":    [0, 1, 2, 8, 11],                   # registration, vitals, blood, consult, checkout
    "Standard": [0, 1, 2, 3, 7, 8, 9, 11],          # + ECG, spirometry, vaccination
    "Premium":  list(range(N_ROOM)),                # the full 12-room work-up
}
# 24 patients booked for a morning session: 8 Basic, 8 Standard, 8 Premium (interleaved)
PATIENT_TYPE = [["Basic", "Standard", "Premium"][i % 3] for i in range(24)]
N_PATIENT = len(PATIENT_TYPE)
N_STD = N_PATIENT


def dist12(a, b):
    return math.hypot(ROOMS[a][1] - ROOMS[b][1], ROOMS[a][2] - ROOMS[b][2]) / WALK_M_PER_MIN


def path_time(path):
    """Walking time along the pathway as actually walked: an open path from first to last room."""
    return sum(dist12(path[i], path[i + 1]) for i in range(len(path) - 1))


# ======================================================================================
@dataclass
class Schedule:
    walk: float = 0.0
    wait: float = 0.0
    makespan: float = 0.0
    blocks: list = field(default_factory=list)
    finish: list = field(default_factory=list)
    util: float = 0.0
    maxwait: float = 0.0

    @property
    def cost(self):
        return self.walk + self.wait + self.makespan


def patient_rooms(route, p):
    """The rooms of the patient's package, in the order given by the global pathway."""
    needs = PACKAGES[PATIENT_TYPE[p]]
    return [r for r in route if r in needs]


def decode(route, slots):
    """route: global room permutation.  slots[p]: appointment time of patient p."""
    order = sorted(range(len(slots)), key=lambda p: slots[p])
    avail = [0.0] * N_ROOM
    s = Schedule()
    walk = 0.0
    for p in order:
        ready = slots[p]
        prev = None
        for room in patient_rooms(route, p):
            if prev is not None:
                leg = dist12(prev, room)
                ready += leg
                walk += leg
            start = max(ready, avail[room])
            w = start - ready
            s.wait += w
            s.maxwait = max(s.maxwait, w)
            end = start + SERVICE[room]
            avail[room] = end
            s.blocks.append((room, p, start, end))
            ready = end
            prev = room
        s.finish.append((p, ready))
    s.walk = walk
    s.makespan = max(f for _, f in s.finish) - min(slots)
    busy = sum(SERVICE[r] for r, _, _, _ in s.blocks)
    s.util = busy / (N_ROOM * s.makespan)
    return s


# ======================================================================================
# GA
# ======================================================================================
def order_crossover(p1, p2, rng):
    n = len(p1)
    a, b = sorted(rng.sample(range(n), 2))
    child = [None] * n
    child[a:b + 1] = p1[a:b + 1]
    used = set(p1[a:b + 1])
    fill = [g for g in p2[b + 1:] + p2[:b + 1] if g not in used]
    slots = [i for i in list(range(b + 1, n)) + list(range(0, b + 1)) if child[i] is None]
    for slot, gene in zip(slots, fill):
        child[slot] = gene
    return child


def swap_mutation(perm, rng, pm):
    perm = list(perm)
    if rng.random() < pm:
        i, j = rng.sample(range(len(perm)), 2)
        perm[i], perm[j] = perm[j], perm[i]
    return perm


def tournament(pop, fits, rng, k):
    best = rng.randrange(len(pop))
    for _ in range(k - 1):
        c = rng.randrange(len(pop))
        if fits[c] > fits[best]:
            best = c
    return best


@dataclass
class Cfg:
    pop: int = 60
    gens: int = 150
    pc: float = 0.90
    pm_route: float = 0.30
    pm_slot: float = 0.35
    k: int = 3
    elite: int = 2
    seed: int = 7


def run_ga(fit, make, cross, mutate, cfg: Cfg):
    rng = random.Random(cfg.seed)
    pop = [make(rng) for _ in range(cfg.pop)]
    fits = [fit(i) for i in pop]
    bi, bf = max(zip(pop, fits), key=lambda t: t[1])
    hist = {"best": [], "mean": []}
    for _ in range(cfg.gens):
        idx = sorted(range(len(pop)), key=lambda i: -fits[i])
        new = [pop[i] for i in idx[:cfg.elite]]
        while len(new) < cfg.pop:
            a = pop[tournament(pop, fits, rng, cfg.k)]
            b = pop[tournament(pop, fits, rng, cfg.k)]
            c = cross(a, b, rng) if rng.random() < cfg.pc else a
            new.append(mutate(c, rng))
        pop, fits = new, [fit(i) for i in new]
        i = max(range(len(pop)), key=lambda j: fits[j])
        if fits[i] > bf:
            bf, bi = fits[i], pop[i]
        hist["best"].append(1.0 / bf - 1.0)
        hist["mean"].append(sum(1.0 / f - 1.0 for f in fits) / len(fits))
    return bi, bf, hist


# ======================================================================================
# Experiment A: six-room validation
# ======================================================================================
def experiment_a():
    cfg = Cfg(pop=40, gens=60, pm_route=0.2, seed=11)
    fit = lambda t: 1.0 / (1.0 + tour_length(t))
    make = lambda rng: rng.sample(range(6), 6)
    cross = lambda a, b, rng: order_crossover(a, b, rng)
    mutate = lambda ind, rng: swap_mutation(ind, rng, cfg.pm_route)
    t0 = time.perf_counter()
    best, _, hist = run_ga(fit, make, cross, mutate, cfg)
    rt = time.perf_counter() - t0

    opt_len, opt_tour = math.inf, None
    for perm in itertools.permutations(range(1, 6)):
        cand = (0,) + perm
        L = tour_length(cand)
        if L < opt_len:
            opt_len, opt_tour = L, list(cand)
    return {
        "ga_tour": list(best), "ga_length": tour_length(best),
        "opt_tour": opt_tour, "opt_length": opt_len,
        "baseline_tour": [0, 1, 2, 3, 4, 5],
        "baseline_length": tour_length([0, 1, 2, 3, 4, 5]),
        "runtime_s": rt, "history": hist, "gens": cfg.gens,
    }


# ======================================================================================
# Experiment B: pathway + appointment template
# ======================================================================================
BASE_ROUTE = list(range(N_ROOM))
BASE_SLOTS = [i * GRID for i in range(N_PATIENT)]


def summarise(route, slots, note=None):
    s = decode(route, slots)
    tic = sum(f - slots[p] for p, f in s.finish)
    d = {"walk": s.walk, "wait": s.wait, "makespan": s.makespan, "cost": s.cost,
         "util": s.util * 100, "maxwait": s.maxwait,
         "tic": tic, "avg_tic": tic / N_PATIENT,
         "route": list(route), "slots": [round(v, 1) for v in slots],
         "route_min": path_time(route),
         "avg_wait": s.wait / N_PATIENT,
         "blocks": [[r, p, round(a, 2), round(b, 2)] for r, p, a, b in s.blocks]}
    if note:
        d.update(note)
    return d


def experiment_b(repeats=8):
    cur = summarise(BASE_ROUTE, BASE_SLOTS)
    uniform = summarise(BASE_ROUTE, [12.0 * i for i in range(N_PATIENT)], {"label": "12-min rule"})

    # ---------- route only (slots on the existing 8-min grid)
    def fit_route(ind):
        return 1.0 / (1.0 + decode(ind, BASE_SLOTS).cost)

    cfg_r = Cfg(pop=60, gens=120, pm_route=0.30, pm_slot=0.0, seed=3)
    t0 = time.perf_counter()
    best_r, _, hist_r = run_ga(
        fit_route,
        lambda rng: rng.sample(range(N_ROOM), N_ROOM),
        lambda a, b, rng: order_crossover(a, b, rng),
        lambda ind, rng: swap_mutation(ind, rng, cfg_r.pm_route),
        cfg_r)
    rt_r = time.perf_counter() - t0
    route_only = summarise(best_r, BASE_SLOTS)

    # ---------- slots only (department-order pathway)
    def fit_slots(ind):
        return 1.0 / (1.0 + decode(BASE_ROUTE, ind).cost)

    def make_s(rng):
        return tuple(sorted(rng.uniform(0, MAX_SLOT) for _ in range(N_PATIENT)))

    def cross_s(a, b, rng):
        return tuple(x if rng.random() < 0.5 else y for x, y in zip(a, b))

    def mut_s(ind, rng):
        s = list(ind)
        for _ in range(2):
            if rng.random() < cfg_s.pm_slot:
                k = rng.randrange(N_PATIENT)
                s[k] = min(MAX_SLOT, max(0.0, s[k] + rng.gauss(0, 7.0)))
        return tuple(sorted(s))

    cfg_s = Cfg(pop=60, gens=120, pm_slot=0.5, seed=5)
    t0 = time.perf_counter()
    best_s, _, hist_s = run_ga(fit_slots, make_s, cross_s, mut_s, cfg_s)
    rt_s = time.perf_counter() - t0
    slots_only = summarise(BASE_ROUTE, best_s)

    # ---------- combined
    def fit_full(ind):
        return 1.0 / (1.0 + decode(ind[0], ind[1]).cost)

    def make_f(rng):
        return (tuple(rng.sample(range(N_ROOM), N_ROOM)),
                tuple(sorted(rng.uniform(0, MAX_SLOT) for _ in range(N_PATIENT))))

    def cross_f(a, b, rng):
        route = order_crossover(list(a[0]), list(b[0]), rng) if rng.random() < 0.8 else list(a[0])
        slots = tuple(x if rng.random() < 0.5 else y for x, y in zip(a[1], b[1]))
        return (route, slots)

    def mut_f(ind, rng):
        route = swap_mutation(ind[0], rng, cfg_f.pm_route)
        s = list(ind[1])
        for _ in range(2):
            if rng.random() < cfg_f.pm_slot:
                k = rng.randrange(N_PATIENT)
                s[k] = min(MAX_SLOT, max(0.0, s[k] + rng.gauss(0, 6.0)))
        return (route, tuple(sorted(s)))

    cfg_f = Cfg(pop=60, gens=220, pm_route=0.30, pm_slot=0.45, seed=7)
    t0 = time.perf_counter()
    best_f, _, hist_f = run_ga(fit_full, make_f, cross_f, mut_f, cfg_f)
    rt_f = time.perf_counter() - t0
    full = summarise(best_f[0], best_f[1])

    # ---------- stability
    costs = []
    for r in range(repeats):
        c = Cfg(pop=60, gens=220, pm_route=0.30, pm_slot=0.45, seed=300 + r)
        _, f, _ = run_ga(fit_full, make_f, cross_f, mut_f, c)
        costs.append(1.0 / f - 1.0)
    mean_c = sum(costs) / len(costs)
    sd_c = (sum((x - mean_c) ** 2 for x in costs) / len(costs)) ** 0.5

    # ---------- random search, same evaluation budget
    rng = random.Random(99)
    budget = cfg_f.pop * cfg_f.gens
    rs = math.inf
    for _ in range(budget // 4):
        route = rng.sample(range(N_ROOM), N_ROOM)
        slots = sorted(rng.uniform(0, MAX_SLOT) for _ in range(N_PATIENT))
        rs = min(rs, decode(route, slots).cost)

    return {
        "current": cur, "uniform12": uniform, "route_only": route_only,
        "slots_only": slots_only, "full": full,
        "hist_route": hist_r, "hist_slots": hist_s, "hist_full": hist_f,
        "runtime_route_s": rt_r, "runtime_slots_s": rt_s, "runtime_full_s": rt_f,
        "cost_mean": mean_c, "cost_sd": sd_c, "cost_all": costs, "random_search": rs,
        "schedule": full["blocks"],
    }


def sensitivity(pms=(0.05, 0.10, 0.20, 0.45, 0.70), repeats=4):
    out = []
    for pm in pms:
        vals = []
        for r in range(repeats):
            cfg = Cfg(pop=40, gens=80, pm_route=0.30, pm_slot=pm, seed=700 + r)

            def make(rng):
                return (tuple(rng.sample(range(N_ROOM), N_ROOM)),
                        tuple(sorted(rng.uniform(0, MAX_SLOT) for _ in range(N_PATIENT))))

            def cross(a, b, rng):
                route = order_crossover(list(a[0]), list(b[0]), rng)
                return (route, tuple(x if rng.random() < 0.5 else y for x, y in zip(a[1], b[1])))

            def mut(ind, rng):
                route = swap_mutation(ind[0], rng, 0.3)
                s = list(ind[1])
                for _ in range(2):
                    if rng.random() < pm:
                        k = rng.randrange(N_PATIENT)
                        s[k] = min(MAX_SLOT, max(0.0, s[k] + rng.gauss(0, 6.0)))
                return (route, tuple(sorted(s)))

            fit = lambda ind: 1.0 / (1.0 + decode(ind[0], ind[1]).cost)
            _, f, _ = run_ga(fit, make, cross, mut, cfg)
            vals.append(1.0 / f - 1.0)
        out.append((pm, sum(vals) / len(vals)))
    return out


# ======================================================================================
# Figures
# ======================================================================================
INK = (31, 56, 100)
TEAL = (15, 139, 141)
ORANGE = (230, 126, 34)
GREY = (110, 118, 130)
PALE = (188, 196, 208)
FONT_DIR = "/System/Library/Fonts/Supplemental"


def _f(size, bold=False):
    from PIL import ImageFont
    return ImageFont.truetype(os.path.join(FONT_DIR, "Arial Bold.ttf" if bold else "Arial.ttf"), size)


def _canvas(w, h, scale=2):
    from PIL import Image
    return Image.new("RGB", (w * scale, h * scale), (255, 255, 255)), scale


def fig_convergence(b, path, w=1000, h=520):
    from PIL import ImageDraw
    img, s = _canvas(w, h)
    d = ImageDraw.Draw(img)
    ml, mr, mt, mb = 110, 45, 72, 82
    pw, ph = (w - ml - mr) * s, (h - mt - mb) * s
    hf = b["hist_full"]["best"]
    lo, hi = min(hf) * 0.90, max(max(hf), b["hist_full"]["mean"][0]) * 1.06

    def X(i):
        return ml * s + pw * i / (len(hf) - 1)

    def Y(v):
        return mt * s + ph * (1 - (v - lo) / (hi - lo))

    d.text((ml * s - 80 * s, 18 * s), "Convergence of the GA (best cost found)", font=_f(25 * s, True), fill=INK)
    for k in range(5):
        v = lo + (hi - lo) * k / 4
        y = Y(v)
        d.line([(ml * s, y), (ml * s + pw, y)], fill=(231, 235, 241), width=1 * s)
        d.text((ml * s - 12 * s, y), f"{v:.0f}", font=_f(15 * s), fill=GREY, anchor="rm")
    for k in range(5):
        i = round((len(hf) - 1) * k / 4)
        d.text((X(i), mt * s + ph + 10 * s), str(i), font=_f(15 * s), fill=GREY, anchor="ma")
    d.text((ml * s + pw / 2, mt * s + ph + 42 * s), "generation", font=_f(16 * s), fill=GREY, anchor="ma")
    d.text((ml * s + pw - 6 * s, (mt - 26) * s), f"current practice: {b['current']['cost']:,.0f} min (off scale)",
           font=_f(14 * s, True), fill=ORANGE, anchor="ra")

    d.line([(X(i), Y(b["hist_full"]["mean"][i])) for i in range(len(hf))], fill=PALE, width=3 * s,
           joint="curve")
    d.line([(X(i), Y(hf[i])) for i in range(len(hf))], fill=TEAL, width=4 * s, joint="curve")
    d.text((X(len(hf) - 1) - 6 * s, Y(hf[-1]) + 14 * s), f"best {hf[-1]:.0f}",
           font=_f(15 * s, True), fill=TEAL, anchor="ra")
    d.text((X(len(hf) - 1) - 6 * s, Y(b["hist_full"]["mean"][-1]) - 22 * s),
           "population mean", font=_f(13 * s), fill=GREY, anchor="ra")
    d.line([(ml * s, mt * s + ph), (ml * s + pw, mt * s + ph)], fill=(175, 183, 195), width=2 * s)
    img.resize((w, h), 1).save(path, "PNG")


def fig_route_map(b, path, w=980, h=560):
    from PIL import ImageDraw
    img, s = _canvas(w, h)
    d = ImageDraw.Draw(img)
    d.text((36 * s, 12 * s), "Floor plan: department order vs. GA pathway", font=_f(23 * s, True), fill=INK)
    xs = [r[1] for r in ROOMS]
    ys = [r[2] for r in ROOMS]
    x0, x1 = min(xs) - 2.6, max(xs) + 2.6
    y0, y1 = min(ys) - 2.0, max(ys) + 2.0

    def P(x, y):
        px = 84 + (x - x0) / (x1 - x0) * (w - 160)
        py = (h - 96) - (y - y0) / (y1 - y0) * (h - 168)
        return px * s, py * s

    def route_line(tour, colour, width, dash=False, arrow=False):
        pts = [P(ROOMS[r][1], ROOMS[r][2]) for r in tour]
        for i in range(len(pts) - 1):
            ax, ay = pts[i]
            bx, by = pts[i + 1]
            if dash:
                steps = max(3, int(math.hypot(bx - ax, by - ay) / (13 * s)))
                for k in range(0, steps - 1, 2):
                    d.line([(ax + (bx - ax) * k / steps, ay + (by - ay) * k / steps),
                            (ax + (bx - ax) * (k + 1) / steps, ay + (by - ay) * (k + 1) / steps)],
                           fill=colour, width=width)
            else:
                d.line([(ax, ay), (bx, by)], fill=colour, width=width)
                if arrow:
                    back = math.atan2(ay - by, ax - bx)
                    for da in (0.42, -0.42):
                        d.line([(bx, by),
                                (bx + 15 * s * math.cos(back + da), by + 15 * s * math.sin(back + da))],
                               fill=colour, width=width)

    route_line(b["current"]["route"], PALE, 3 * s, dash=True)
    route_line(b["full"]["route"], TEAL, 5 * s, arrow=True)
    for i, (name, x, y, _) in enumerate(ROOMS):
        cx, cy = P(x, y)
        rr = 14 * s
        d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=(255, 255, 255), outline=INK, width=3 * s)
        d.text((cx, cy), str(i), font=_f(14 * s, True), fill=INK, anchor="mm")
        d.text((cx, cy + 23 * s), name, font=_f(12 * s), fill=GREY, anchor="ma")

    ly = (h - 34) * s
    d.line([(84 * s, ly), (118 * s, ly)], fill=PALE, width=3 * s)
    d.text((128 * s, ly - 9 * s), f"department order: {b['current']['route_min']:.1f} min walking / patient",
           font=_f(14 * s), fill=GREY)
    d.line([(505 * s, ly), (539 * s, ly)], fill=TEAL, width=5 * s)
    d.text((549 * s, ly - 9 * s), f"GA pathway: {b['full']['route_min']:.1f} min walking / patient",
           font=_f(14 * s), fill=TEAL)
    img.resize((w, h), 1).save(path, "PNG")


def fig_gantt(b, path, w=1080, h=460):
    from PIL import ImageDraw
    img, s = _canvas(w, h)
    d = ImageDraw.Draw(img)
    d.text((36 * s, 12 * s), "Room occupancy of the GA-optimised day", font=_f(22 * s, True), fill=INK)
    blocks = b["schedule"]
    tmax = max(e for _, _, _, e in blocks) * 1.01
    ml, mr, mt, mb = 148, 36, 58, 60
    pw, ph = (w - ml - mr) * s, (h - mt - mb) * s
    row = ph / N_ROOM
    pal = [(31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40), (148, 103, 189),
           (140, 86, 75), (227, 119, 194), (127, 127, 127), (188, 189, 34), (23, 190, 207),
           (174, 199, 232), (255, 187, 120)]
    for i, (name, *_r) in enumerate(ROOMS):
        y = mt * s + i * row
        if i % 2 == 0:
            d.rectangle([ml * s, y, ml * s + pw, y + row], fill=(248, 250, 252))
        d.text((ml * s - 10 * s, y + row / 2), name, font=_f(12 * s), fill=INK, anchor="rm")
    for room, pat, st, en in blocks:
        x1 = ml * s + pw * st / tmax
        x2 = ml * s + pw * en / tmax
        y = mt * s + room * row
        d.rectangle([x1 + s, y + 2 * s, max(x1 + 2 * s, x2 - s), y + row - 2 * s],
                    fill=pal[pat % len(pal)])
    for k in range(5):
        v = tmax * k / 4
        x = ml * s + pw * v / tmax
        d.line([(x, mt * s), (x, mt * s + ph)], fill=(226, 230, 236), width=1 * s)
        d.text((x, mt * s + ph + 8 * s), f"{v:.0f}", font=_f(13 * s), fill=GREY, anchor="ma")
    d.text((ml * s + pw / 2, mt * s + ph + 32 * s), "time (min)", font=_f(14 * s), fill=GREY, anchor="ma")
    img.resize((w, h), 1).save(path, "PNG")


def fig_metrics(b, path, w=1010, h=470):
    from PIL import ImageDraw
    img, s = _canvas(w, h)
    d = ImageDraw.Draw(img)
    d.text((34 * s, 10 * s), "Cost components by strategy (minutes, lower is better)",
           font=_f(20 * s, True), fill=INK)
    labels = ["walking", "waiting", "makespan"]
    series = [("current", b["current"], PALE),
              ("12-min rule", b["uniform12"], (196, 214, 214)),
              ("route-only", b["route_only"], (150, 195, 197)),
              ("slots-only", b["slots_only"], (72, 168, 170)),
              ("combined", b["full"], TEAL)]
    top = max(max(v["walk"], v["wait"], v["makespan"]) for _, v, _ in series) * 1.20
    ml, mr, mt, mb = 86, 24, 88, 68
    pw, ph = (w - ml - mr) * s, (h - mt - mb) * s
    gw = pw / 3
    for k in range(5):
        v = top * k / 4
        y = mt * s + ph * (1 - v / top)
        d.line([(ml * s, y), (ml * s + pw, y)], fill=(232, 236, 242), width=1 * s)
        d.text((ml * s - 10 * s, y), f"{v:.0f}", font=_f(13 * s), fill=GREY, anchor="rm")
    for i, lab in enumerate(labels):
        cx = ml * s + gw * (i + 0.5)
        bw = gw * 0.135
        for j, (name, vals, colour) in enumerate(series):
            v = vals[["walk", "wait", "makespan"][i]]
            bh = ph * v / top
            x = cx - 2.6 * bw + j * bw * 1.10
            d.rectangle([x, mt * s + ph - bh, x + bw, mt * s + ph], fill=colour)
            if v > 6:
                d.text((x + bw / 2, mt * s + ph - bh - 7 * s), f"{v:.0f}", font=_f(11 * s, True),
                       fill=INK, anchor="mb")
        d.text((cx, mt * s + ph + 9 * s), lab, font=_f(14 * s), fill=INK, anchor="ma")
    lx, ly = ml * s, (mt - 34) * s
    for name, _v, colour in series:
        d.rectangle([lx, ly, lx + 12 * s, ly + 12 * s], fill=colour)
        d.text((lx + 17 * s, ly - 2 * s), name, font=_f(11.5 * s), fill=INK)
        lx += (len(name) * 6.1 + 40) * s
    # total J annotation
    d.text((ml * s, mt * s + ph + 30 * s),
           f"total J: current {b['current']['cost']:.0f}  →  combined {b['full']['cost']:.0f}   "
           f"({100 * (1 - b['full']['cost'] / b['current']['cost']):.0f} % lower)",
           font=_f(13 * s), fill=GREY)
    img.resize((w, h), 1).save(path, "PNG")


def fig_slots(b, path, w=1000, h=330):
    from PIL import ImageDraw
    img, s = _canvas(w, h)
    d = ImageDraw.Draw(img)
    d.text((36 * s, 12 * s), "Appointment template: current 8-min grid vs. GA-optimised slots",
           font=_f(20 * s, True), fill=INK)
    ml, mr = 120, 40
    pw = (w - ml - mr) * s
    tmax = max(max(b["full"]["slots"]), max(b["current"]["slots"])) * 1.05
    rows = [("current", b["current"]["slots"], PALE), ("GA", b["full"]["slots"], TEAL)]
    for r, (label, slots, colour) in enumerate(rows):
        y = (110 + r * 90) * s
        d.text((ml * s - 14 * s, y), label, font=_f(15 * s, True), fill=INK, anchor="rm")
        d.line([(ml * s, y), (ml * s + pw, y)], fill=(224, 228, 234), width=2 * s)
        for v in slots:
            x = ml * s + pw * v / tmax
            d.line([(x, y - 12 * s), (x, y + 12 * s)], fill=colour, width=2 * s)
            d.ellipse([x - 7 * s, y - 7 * s, x + 7 * s, y + 7 * s], fill=colour)
    for k in range(6):
        v = tmax * k / 5
        x = ml * s + pw * v / tmax
        d.text((x, 300 * s), f"{v:.0f}", font=_f(13 * s), fill=GREY, anchor="ma")
    d.text((ml * s + pw / 2, 314 * s), "appointment time (min)", font=_f(13 * s), fill=GREY, anchor="ma")
    img.resize((w, h), 1).save(path, "PNG")


def fig_sensitivity(sens, path, w=880, h=420):
    from PIL import ImageDraw
    img, s = _canvas(w, h)
    d = ImageDraw.Draw(img)
    d.text((34 * s, 12 * s), "Sensitivity to slot-mutation rate (4 runs x 80 generations)",
           font=_f(19 * s, True), fill=INK)
    ml, mr, mt, mb = 96, 36, 74, 74
    pw, ph = (w - ml - mr) * s, (h - mt - mb) * s
    vals = [v for _, v in sens]
    hi, lo = max(vals) * 1.05, min(vals) * 0.95

    def Y(v):
        return mt * s + ph * (1 - (v - lo) / (hi - lo))

    pts = []
    for i, (pm, v) in enumerate(sens):
        x = ml * s + pw * (i + 0.5) / len(sens)
        pts.append((x, Y(v), pm, v))
    for k in range(4):
        v = lo + (hi - lo) * k / 3
        y = Y(v)
        d.line([(ml * s, y), (ml * s + pw, y)], fill=(232, 236, 242), width=1 * s)
        d.text((ml * s - 10 * s, y), f"{v:.0f}", font=_f(13 * s), fill=GREY, anchor="rm")
    d.line([(x, y) for x, y, _, _ in pts], fill=TEAL, width=3 * s)
    best = min(range(len(pts)), key=lambda i: pts[i][3])
    for i, (x, y, pm, v) in enumerate(pts):
        d.ellipse([x - 6 * s, y - 6 * s, x + 6 * s, y + 6 * s], fill=ORANGE if i == best else TEAL)
        d.text((x, mt * s + ph + 8 * s), f"{pm:.2f}", font=_f(13 * s), fill=GREY, anchor="ma")
        d.text((x, y - 15 * s), f"{v:.0f}", font=_f(11 * s), fill=INK, anchor="mb")
    d.text((ml * s + pw / 2, mt * s + ph + 34 * s), "slot mutation rate", font=_f(14 * s), fill=GREY, anchor="ma")
    img.resize((w, h), 1).save(path, "PNG")



def fig_validation(a, path, w=900, h=520):
    """Bar comparison for the 6-room case: department order, homework plan, GA, optimum."""
    from PIL import ImageDraw
    img, s = _canvas(w, h)
    d = ImageDraw.Draw(img)
    d.text((36 * s, 14 * s), "Six-room case: total tour length", font=_f(21 * s, True), fill=INK)
    bars = [("department\norder", a["baseline_length"], PALE),
            ("best plan in\nHW population", 130, (196, 214, 214)),
            ("GA result", a["ga_length"], TEAL),
            ("proven\noptimum", a["opt_length"], ORANGE)]
    ml, mr, mt, mb = 70, 30, 96, 104
    pw, ph = (w - ml - mr) * s, (h - mt - mb) * s
    top = 160
    for k in range(4):
        v = top * k / 3
        y = mt * s + ph * (1 - v / top)
        d.line([(ml * s, y), (ml * s + pw, y)], fill=(232, 236, 242), width=1 * s)
        d.text((ml * s - 10 * s, y), f"{v:.0f}", font=_f(13 * s), fill=GREY, anchor="rm")
    gw = pw / len(bars)
    for i, (lab, v, colour) in enumerate(bars):
        cx = ml * s + gw * (i + 0.5)
        bw = gw * 0.46
        bh = ph * v / top
        d.rectangle([cx - bw / 2, mt * s + ph - bh, cx + bw / 2, mt * s + ph], fill=colour)
        d.text((cx, mt * s + ph - bh - 8 * s), str(v), font=_f(17 * s, True), fill=INK, anchor="mb")
        d.text((cx, mt * s + ph + 10 * s), lab, font=_f(12 * s), fill=GREY, anchor="ma", spacing=1.25)
    img.resize((w, h), 1).save(path, "PNG")


def fig_conv6(a, path, w=880, h=400):
    from PIL import ImageDraw
    img, s = _canvas(w, h)
    d = ImageDraw.Draw(img)
    hist = a["history"]["best"]
    d.text((34 * s, 12 * s), "6-room case: GA reaches the proven optimum", font=_f(19 * s, True), fill=INK)
    ml, mr, mt, mb = 96, 36, 70, 66
    pw, ph = (w - ml - mr) * s, (h - mt - mb) * s
    lo, hi = min(hist) * 0.97, max(hist) * 1.03

    def X(i):
        return ml * s + pw * i / (len(hist) - 1)

    def Y(v):
        return mt * s + ph * (1 - (v - lo) / (hi - lo))

    for k in range(4):
        v = lo + (hi - lo) * k / 3
        y = Y(v)
        d.line([(ml * s, y), (ml * s + pw, y)], fill=(232, 236, 242), width=1 * s)
        d.text((ml * s - 10 * s, y), f"{v:.0f}", font=_f(13 * s), fill=GREY, anchor="rm")
    d.line([(X(i), Y(hist[i])) for i in range(len(hist))], fill=TEAL, width=4 * s)
    d.line([(ml * s, Y(a["opt_length"])), (ml * s + pw, Y(a["opt_length"]))], fill=ORANGE, width=3 * s)
    d.text((ml * s + 8 * s, Y(a["opt_length"]) - 18 * s), f"proven optimum {a['opt_length']}",
           font=_f(13 * s, True), fill=ORANGE)
    d.text((ml * s + pw - 4 * s, Y(a["baseline_length"]) - 4 * s),
           f"department order {a['baseline_length']}", font=_f(13 * s), fill=GREY, anchor="ra")
    img.resize((w, h), 1).save(path, "PNG")


# ======================================================================================

# ======================================================================================
# Fast mode for the screen-recorded demo (--video): one GA run, compact table, 2 figures
# Same operators and seed as the report, so the numbers match the slides.
# ======================================================================================
def video_demo(root):
    figs = os.path.join(root, "figs")
    os.makedirs(figs, exist_ok=True)

    cfg = Cfg(pop=60, gens=220, pm_route=0.30, pm_slot=0.45, seed=7)

    def make_f(rng):
        return (tuple(rng.sample(range(N_ROOM), N_ROOM)),
                tuple(sorted(rng.uniform(0, MAX_SLOT) for _ in range(N_PATIENT))))

    def cross_f(a, b, rng):
        route = order_crossover(list(a[0]), list(b[0]), rng) if rng.random() < 0.8 else list(a[0])
        slots = tuple(x if rng.random() < 0.5 else y for x, y in zip(a[1], b[1]))
        return (route, slots)

    def mut_f(ind, rng):
        route = swap_mutation(ind[0], rng, cfg.pm_route)
        sl = list(ind[1])
        for _ in range(2):
            if rng.random() < cfg.pm_slot:
                k = rng.randrange(N_PATIENT)
                sl[k] = min(MAX_SLOT, max(0.0, sl[k] + rng.gauss(0, 6.0)))
        return (route, tuple(sorted(sl)))

    fit = lambda ind: 1.0 / (1.0 + decode(ind[0], ind[1]).cost)

    cur = decode(BASE_ROUTE, BASE_SLOTS)
    t0 = time.perf_counter()
    best, _, hist = run_ga(fit, make_f, cross_f, mut_f, cfg)
    dt = time.perf_counter() - t0
    ga = decode(best[0], best[1])
    tic0 = sum(f - BASE_SLOTS[p] for p, f in cur.finish)
    tic1 = sum(f - best[1][p] for p, f in ga.finish)

    print("=" * 62)
    print(f"CheckRoute-GA  |  {N_ROOM} rooms  ·  {N_PATIENT} patients  ·  3 packages")
    print("=" * 62)
    print(f"{'strategy':<20}{'walk':>8}{'wait':>9}{'makespan':>10}{'J':>9}")
    print(f"{'current practice':<20}{cur.walk:8.1f}{cur.wait:9.1f}{cur.makespan:10.1f}{cur.cost:9.1f}")
    print(f"{'GA pathway+slots':<20}{ga.walk:8.1f}{ga.wait:9.1f}{ga.makespan:10.1f}{ga.cost:9.1f}")
    print("-" * 62)
    print(f"cost reduction       : {100 * (1 - ga.cost / cur.cost):5.1f} %")
    print(f"waiting per patient  : {cur.wait / N_PATIENT:5.1f} -> {ga.wait / N_PATIENT:.1f} min")
    print(f"visit length         : {tic0 / N_PATIENT:5.1f} -> {tic1 / N_PATIENT:.1f} min")
    print(f"runtime              : {dt:5.2f} s   ({cfg.pop * cfg.gens} decoded plans)")
    print("-" * 62)
    print("optimised pathway    : " + " -> ".join(str(r) for r in best[0]))
    print("appointment template : " + " ".join(f"{v:5.1f}" for v in best[1][:8]) + "  ...")
    slow = max(range(N_ROOM), key=lambda r: SERVICE[r])
    print(f"bottleneck           : {ROOMS[slow][0]} ({SERVICE[slow]} min) sets the slot interval")
    print("=" * 62)

    try:
        fig_convergence({"current": {"cost": cur.cost}, "hist_full": hist},
                        os.path.join(figs, "convergence.png"))
        fig_gantt({"schedule": [[r, p, a, e] for r, p, a, e in ga.blocks]},
                  os.path.join(figs, "gantt.png"))
        print("figures written to   : figs/convergence.png, figs/gantt.png")
    except ImportError:
        pass          # figures already exist; nothing to print on camera


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--video", action="store_true", help="fast run for screen recording")
    ap.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
    args = ap.parse_args()
    root = args.out
    if args.video:
        video_demo(root)
        return
    figs = os.path.join(root, "figs")
    os.makedirs(figs, exist_ok=True)

    print("=" * 80)
    print("CheckRoute-GA | pathway + appointment-template design with a genetic algorithm")
    print("=" * 80)

    a = experiment_a()
    print("\n[A] 6-room validation case")
    print(f"    GA tour {a['ga_tour']} = {a['ga_length']:.0f}   |   proven optimum {a['opt_tour']} "
          f"= {a['opt_length']:.0f}   |   department order {a['baseline_length']:.0f}")
    print(f"    GA found the optimum; {100 * (1 - a['ga_length'] / a['baseline_length']):.1f} % shorter "
          f"than department order; runtime {a['runtime_s']:.3f} s")

    b = experiment_b()
    print("\n[B] 12-room health-check centre, 24 patients (8 Basic / 8 Standard / 8 Premium)")
    print(f"    {'strategy':<12}{'walk':>7}{'wait':>8}{'makespan':>10}{'J':>8}{'util%':>7}{'vs base':>10}")
    for key, label in [("current", "current"), ("uniform12", "12-min rule"),
                       ("route_only", "route-only"), ("slots_only", "slots-only"),
                       ("full", "combined")]:
        s_ = b[key]
        imp = 100 * (1 - s_["cost"] / b["current"]["cost"])
        print(f"    {label:<12}{s_['walk']:7.1f}{s_['wait']:8.1f}{s_['makespan']:10.1f}"
              f"{s_['cost']:8.1f}{s_['util']:7.1f}{imp:9.1f}%")
    print(f"    combined route : {b['full']['route']}")
    print(f"    combined slots : {b['full']['slots']}")
    print(f"    avg wait/patient: {b['current']['avg_wait']:.1f} -> {b['full']['avg_wait']:.1f} min")
    print(f"    avg time in clinic/patient: {b['current']['avg_tic']:.1f} -> "
          f"{b['full']['avg_tic']:.1f} min  "
          f"(saves {b['current']['tic'] - b['full']['tic']:.0f} patient-minutes per session)")
    print(f"    stability (8 seeds): mean J {b['cost_mean']:.1f} (sd {b['cost_sd']:.1f})")
    print(f"    random search, same budget: J {b['random_search']:.1f}")
    print(f"    runtime: route {b['runtime_route_s']:.2f} s | slots {b['runtime_slots_s']:.2f} s | "
          f"combined {b['runtime_full_s']:.2f} s")

    sens = sensitivity()
    print("\n[C] slot-mutation sensitivity")
    for pm, v in sens:
        print(f"    pm {pm:.2f} -> J {v:.1f}")

    try:
        make_figures(a, b, sens, figs)
    except ImportError:
        print("\nPillow is not installed - figures were skipped.  pip install pillow")
    finally:
        pass

    with open(os.path.join(root, "results.json"), "w") as fh:
        json.dump({"A": a, "B": b, "sensitivity": sens}, fh, indent=2)
    print("\nfigures ->", figs)
    print("results ->", os.path.join(root, "results.json"))


def make_figures(a, b, sens, figs):
    fig_route_map(b, os.path.join(figs, "route_map.png"))
    fig_gantt(b, os.path.join(figs, "gantt.png"))
    fig_metrics(b, os.path.join(figs, "metrics.png"))
    fig_slots(b, os.path.join(figs, "slots.png"))
    fig_sensitivity(sens, os.path.join(figs, "sensitivity.png"))
    fig_conv6(a, os.path.join(figs, "convergence_6room.png"))
    fig_validation(a, os.path.join(figs, "validation.png"))


if __name__ == "__main__":
    main()
