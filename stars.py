"""Made-up stars, with everything that makes the search hard: spots that turn, a surface that boils,
flares, noise, and days without data."""

import numpy as np

from dimstar import dips


def star(seed: int, days: float = 80, cadence: float = 0.5, noise: float = 2e-4, swing: float = 3e-3, turn: float = 15) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """Times in days, and light. One value for every `cadence` hours. `swing` is how much the light changes
    because of spots, and `turn` the days in which the star turns around once."""
    rng = np.random.default_rng(seed)
    time = np.arange(0, days, cadence / 24)
    light = np.zeros(len(time))
    for harmonic, size in (
        (1, 1.0),
        (2, 0.5),
        (3, 0.2),
    ):  # Spots come and go, so no turn is like the other.
        for _ in range(12):
            pace = harmonic / turn + rng.normal() / (6 * turn)
            light += size * rng.normal() * np.cos(2 * np.pi * (pace * time + rng.random()))
    light *= swing / light.std()
    # The surface boils. This is noise that remembers itself for some hours.
    keep = np.exp(-cadence / 4)
    fading = keep ** np.arange(200)
    light += (
        0.5
        * noise
        * np.convolve(rng.normal(size=len(time) + 199), fading, "valid")
        * np.sqrt(1 - keep**2)
    )
    for _ in range(rng.poisson(days / 20)):  # flares
        since = (time - rng.uniform(0, days)) * 24
        light += (
            rng.uniform(3, 30)
            * noise
            * np.where(since > 0, np.exp(-np.maximum(since, 0) / rng.uniform(0.5, 2)), 0)
        )
    flux = 1 + light + noise * rng.normal(size=len(time))
    flux[rng.random(len(time)) < 0.02] = np.nan
    gap = rng.uniform(0.2, 0.8) * days
    flux[(time > gap) & (time < gap + 1)] = np.nan
    return time, flux


def far(period: float) -> float:
    """The distance from a star like the Sun, in radii of the star, for a period in days."""
    return 4.206 * period ** (2 / 3)


def seen(time: np.ndarray, period: float, start: float, size: float, path: float, cadence: float = 0.5) -> np.ndarray:  # fmt: skip
    """The hidden light, averaged over the time of each picture."""
    parts = (np.arange(5) - 2) / 5 * cadence / 24
    return np.mean([dips(time + p, period, start, size, far(period), path) for p in parts], axis=0)


def planet(seed: int) -> tuple[np.ndarray, np.ndarray, dict]:
    """A star with one planet, and the truth about it."""
    rng = np.random.default_rng([seed, 1])
    noise = np.exp(rng.uniform(np.log(5e-5), np.log(6e-4)))
    time, flux = star(
        seed,
        noise=noise,
        swing=np.exp(rng.uniform(np.log(3e-4), np.log(1e-2))),
        turn=rng.uniform(6, 30),
    )
    truth = {
        "period": float(np.exp(rng.uniform(np.log(1), np.log(25)))),
        "size": float(np.exp(rng.uniform(np.log(0.01), np.log(0.1)))),
        "path": float(rng.uniform(0, 0.85)),
    }
    truth["start"] = float(rng.uniform(0, truth["period"]))
    hidden = seen(time, truth["period"], truth["start"], truth["size"], truth["path"])
    good = np.isfinite(flux)
    truth["strength"] = float(
        np.sqrt((hidden[good] ** 2).sum()) / noise
    )  # if nothing but this noise were there
    return time, flux * (1 - hidden), truth


def two_stars(seed: int) -> tuple[np.ndarray, np.ndarray, dict]:
    """Two stars that hide each other, often mixed with the light of a third one. Then the dips are small."""
    rng = np.random.default_rng([seed, 2])
    noise = np.exp(rng.uniform(np.log(5e-5), np.log(3e-4)))
    time, flux = star(seed, noise=noise, swing=1e-3, turn=rng.uniform(6, 30))
    period, start = np.exp(rng.uniform(np.log(1.6), np.log(20))), rng.uniform(0, 1.6)
    size, path, mixed = (
        rng.uniform(0.3, 0.95),
        rng.uniform(0, 0.8),
        np.exp(rng.uniform(np.log(0.003), np.log(1))),
    )
    other = rng.uniform(0.3, 1.0)  # how bright the second star is for its size
    first = seen(time, period, start, size, path)
    second = seen(time, period, start + period / 2, size, path) * other
    return (
        time,
        flux * (1 - mixed * (first + second) / (1 + size**2 * other)),
        {"period": float(period)},
    )
