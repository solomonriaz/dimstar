"""Searches for planets around hundreds of made-up stars. Writes results.json and picture.svg."""

import json
import time as clock
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise

import numpy as np

import dimstar
from dimstar import NEEDED, find, flatten
from stars import planet, star, two_stars

PICTURE = 1084
SEEDS = {"planet": range(1000, 1240), "nothing": range(2000, 2100), "two stars": range(3000, 3080)}


def right(period, truth):
    return bool(abs(period / truth - 1) < 0.003)


def wave(time, flux):
    """The simpler idea: the period of the strongest wave in the flattened light."""
    flat = flatten(flux, 53)
    flat = np.where(np.isfinite(flat), flat - np.nanmean(flat), 0)
    power = np.abs(np.fft.rfft(flat, 32 * len(flat)))
    paces = np.fft.rfftfreq(32 * len(flat), time[1] - time[0])
    usable = (paces > 1 / 27) & (paces < 1 / 0.8)
    return 1 / paces[usable][np.argmax(power[usable])]


def one(job):
    kind, seed, plain = job
    if kind == "nothing":
        rng = np.random.default_rng([seed, 3])
        time, flux = star(
            seed,
            noise=np.exp(rng.uniform(np.log(5e-5), np.log(6e-4))),
            swing=np.exp(rng.uniform(np.log(3e-4), np.log(1e-2))),
            turn=rng.uniform(6, 30),
        )
        truth = {}
    else:
        time, flux, truth = (planet if kind == "planet" else two_stars)(seed)
    if plain:  # without removing the light of the spots first
        dimstar.flatten = lambda flux, window: flux / np.nanmedian(flux)
    begin = clock.perf_counter()
    signals = find(time, flux, most=1)
    return truth, signals, clock.perf_counter() - begin, wave(time, flux) if kind == "planet" else 0


def dots(x, y, color, size):
    places = "".join(f"M{a:.1f} {b:.1f}h0" for a, b in zip(x, y) if np.isfinite(b))
    return f'<path d="{places}" stroke="{color}" stroke-width="{size}" stroke-linecap="round"/>'


def picture(seed):
    """The light of one star, and all of its dips laid on top of each other."""
    time, flux, truth = planet(seed)
    signal = find(time, flux, most=1)[0]
    flat = flatten(flux, 53)
    low, high = np.nanquantile(flux, [0.0005, 0.9995])
    phase = ((time - signal.start) / signal.period + 0.5) % 1 - 0.5
    hours = phase * signal.period * 24
    near = np.abs(hours) < 12
    spread = 3.5 * np.nanstd(flat)
    level = lambda y: 320 + (1 - y) / spread * 70
    ends = np.linspace(-12, 12, 49)
    middle = [np.nanmean(flat[near & (hours >= a) & (hours < b)]) for a, b in pairwise(ends)]
    shown = np.where(np.abs(flat - 1) < spread, flat, np.nan)
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 860 420" font-family="sans-serif" font-size="13">',
        '<rect width="860" height="420" fill="#fff"/>',
        dots(
            20 + time / time[-1] * 820,
            40 + (high - np.clip(flux, low, high)) / (high - low) * 150,
            "#4a6fa5",
            1.8,
        ),
        dots(430 + hours[near] / 12 * 400, level(shown[near]), "#c3cede", 2.6),
        dots(430 + (ends[:-1] + 0.25) / 12 * 400, level(np.array(middle)), "#c0392b", 7),
        '<text x="20" y="24">The light of a star over 80 days</text>',
        f'<text x="20" y="232">Its {signal.count} dips on top of each other, 12 hours before and after the middle. Red: averages over half an hour</text>',
        "</svg>",
    ]
    with open("picture.svg", "w") as file:
        file.write("\n".join(parts))
    return {
        "period": round(truth["period"], 3),
        "found": round(signal.period, 3),
        "size": round(truth["size"], 4),
        "found size": round(signal.size, 4),
        "strength": round(signal.strength, 1),
        "dips": signal.count,
        "depth": round(signal.depth * 1e6),
        "changes by": round(float(high - low) * 1e6),
    }


if __name__ == "__main__":
    jobs = [(kind, seed, False) for kind, seeds in SEEDS.items() for seed in seeds]
    jobs += [("planet", seed, True) for seed in SEEDS["planet"][:120]]
    jobs += [("nothing", seed, True) for seed in SEEDS["nothing"][:50]]
    answers = {}
    for plain in (False, True):
        some = [job for job in jobs if job[2] is plain]
        with ProcessPoolExecutor(8) as pool:
            answers |= dict(zip(some, pool.map(one, some, chunksize=4)))
    planets = [answers["planet", seed, False] for seed in SEEDS["planet"]]
    ok = [bool(s) and right(s[0].period, t["period"]) for t, s, _, _ in planets]
    limits = [0, 5, 7.1, 10, 15, 30, 1e9]
    table = []
    for low, high in pairwise(limits):
        chosen = [i for i, p in enumerate(planets) if low <= p[0]["strength"] < high]
        table.append(
            {
                "from": low,
                "stars": len(chosen),
                "found": sum(ok[i] for i in chosen),
                "strongest wave": sum(
                    right(planets[i][3], planets[i][0]["period"]) for i in chosen
                ),
            }
        )
    hits = [(t, s[0]) for (t, s, _, _), good in zip(planets, ok) if good]
    two = [answers["two stars", seed, False][1] for seed in SEEDS["two stars"]]
    results = {
        "needed": NEEDED,
        "table": table,
        "wrong period": sum(bool(p[1]) and not good for p, good in zip(planets, ok)),
        "good planets that were doubted": sum(bool(s.doubts) for _, s in hits),
        "period error": float(np.median([abs(s.period / t["period"] - 1) for t, s in hits])),
        "size error": float(np.median([abs(s.size / t["size"] - 1) for t, s in hits])),
        "nothing": {
            "stars": len(SEEDS["nothing"]),
            "false alarms": sum(
                bool(answers["nothing", seed, False][1]) for seed in SEEDS["nothing"]
            ),
        },
        "two stars": {
            "pairs": len(two),
            "found": sum(map(bool, two)),
            "doubted": sum(bool(s) and bool(s[0].doubts) for s in two),
        },
        "without flattening": {
            "planets": 120,
            "found": sum(
                bool(answers["planet", seed, True][1])
                and right(
                    answers["planet", seed, True][1][0].period,
                    answers["planet", seed, True][0]["period"],
                )
                for seed in SEEDS["planet"][:120]
            ),
            "found with it": sum(ok[:120]),
            "nothing": 50,
            "false alarms": sum(
                bool(answers["nothing", seed, True][1]) for seed in SEEDS["nothing"][:50]
            ),
        },
        "seconds": round(float(np.median([p[2] for p in planets])), 2),
        "picture": picture(PICTURE),
    }
    with open("results.json", "w") as file:
        json.dump(results, file, indent=1)
    print(json.dumps(results, indent=1))
