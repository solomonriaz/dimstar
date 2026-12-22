"""Finds planets in the light of a star that gets a tiny bit darker now and then.

A planet that passes in front of its star hides a small part of it, always for the same time and always
after the same number of days. The dips are often smaller than the noise. But when the light of many
days is cut into pieces of the right length and laid on top of each other, the dips add up and the
noise does not. So all lengths are tried. After that come the questions that a careful astronomer
would ask, because two stars that hide each other can look like a planet.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

NEEDED = 7.1  # times the noise, the limit that the Kepler mission used


def hidden(apart: np.ndarray, size: float, dark: tuple[float, float] = (0.4, 0.25)) -> np.ndarray:
    """The share of the light that a planet hides. `apart` is the distance between the middle of the planet
    and the middle of the star, and `size` is the radius of the planet, both in radii of the star.
    `dark` says how much darker the star is towards its edge."""
    apart = np.atleast_1d(np.abs(np.asarray(apart, dtype=float)))
    result = np.zeros(len(apart))
    near = apart < 1 + size
    z = np.maximum(apart[near], 1e-9)[:, None]
    s, weight = np.polynomial.legendre.leggauss(48)
    # Rings of the star that the planet covers completely, which is only so near its middle
    whole = np.clip(size - z, 0, 1)
    r = whole * (s + 1) / 2
    result[near] = (_shine(r, dark) * r * whole * weight).sum(axis=1)
    # Rings that are partly covered, from the innermost one to the outermost one
    low, high = np.minimum(np.abs(z - size), 1), np.minimum(z + size, 1)
    turn = np.pi / 2 * s
    r = (low + high) / 2 + (high - low) / 2 * np.sin(turn)
    width = (high - low) / 2 * np.cos(turn) * np.pi / 2 * weight
    covered = np.arccos(np.clip((r * r + z * z - size * size) / (2 * r * z), -1, 1)) / np.pi
    result[near] += (_shine(r, dark) * covered * 2 * r * width).sum(axis=1)
    return result / (1 - dark[0] / 3 - dark[1] / 6)


def _shine(r: np.ndarray, dark: tuple[float, float]) -> np.ndarray:
    edge = 1 - np.sqrt(np.maximum(1 - r * r, 0))
    return 1 - dark[0] * edge - dark[1] * edge**2


def dips(time: np.ndarray, period: float, start: float, size: float, far: float, path: float = 0.0, dark: tuple[float, float] = (0.4, 0.25)) -> np.ndarray:  # fmt: skip
    """How much light a planet on a round orbit hides at each time. `far` is its distance from the star in
    radii of the star. With `path` 0 it passes over the middle of the star, with 1 over the edge."""
    turn = 2 * np.pi * (np.asarray(time) - start) / period
    apart = np.where(np.cos(turn) > 0, np.hypot(far * np.sin(turn), path * np.cos(turn)), 9.0)
    return hidden(apart, size, dark)


def flatten(flux: np.ndarray, window: int) -> np.ndarray:
    """Removes what changes slowly, such as spots that turn in and out of sight. Every value is divided by the
    value of a curve that fits the values around it. Values far off the curve, such as dips, do not
    count for it. Missing values are nan."""
    half = window // 2
    around = np.lib.stride_tricks.sliding_window_view(np.pad(flux, half, constant_values=np.nan), 2 * half + 1)  # fmt: skip
    there = np.isfinite(around)
    values = np.where(there, around, 0.0)
    x = np.arange(-half, half + 1) / half
    powers = np.array([x**k for k in range(5)]).T
    filled = np.where(there, around, np.nan)
    enough = there.sum(axis=1) > half
    filled[~enough] = 1.0
    curve = np.nanmedian(filled, axis=1, keepdims=True)
    for _ in range(6):
        off = np.where(there, np.abs(values - curve), np.nan)
        off[~enough] = 0.0
        spread = np.nanmedian(off, axis=1, keepdims=True) + 1e-12
        weight = np.where(there, np.maximum(1 - (off / (6 * spread)) ** 2, 0) ** 2, 0.0)
        sums, right = weight @ powers, (weight * values) @ powers[:, :3]
        left = sums[:, [[0, 1, 2], [1, 2, 3], [2, 3, 4]]] + 1e-9 * np.eye(3)
        fit = np.linalg.solve(left, right[..., None])[..., 0]
        curve = fit @ powers[:, :3].T
    return np.where(enough & np.isfinite(flux), flux / np.where(enough, fit[:, 0], 1.0), np.nan)


class Signal(NamedTuple):
    period: float  # days
    start: float  # the middle of the first dip
    hours: float  # how long a dip lasts
    depth: float  # the share of light that is missing
    strength: float  # times the noise
    count: int  # how many dips there are data for
    doubts: tuple[str, ...] = ()  # reasons why this is probably no planet

    @property
    def size(self) -> float:
        """The radius of the planet, in radii of its star."""
        return float(np.sqrt(self.depth))


def usual_hours(period: float) -> float:
    """How long a planet needs to pass over the middle of a star like the Sun."""
    return 1.815 * period ** (1 / 3)


def periods(days: float, shortest: float, longest: float, fine: float = 3.0) -> np.ndarray:
    """All periods that have to be tried in this many days of data. Between two of them, the last dip moves
    by a third of its length. The dips of long periods are longer, so the steps are larger."""
    step = usual_hours(1.0) / 24 / days / fine / 3
    ends = longest ** (-1 / 3), shortest ** (-1 / 3)
    return np.linspace(*ends, int((ends[1] - ends[0]) / step) + 2) ** -3


class Dip(NamedTuple):
    strength: float  # times the noise
    start: float
    hours: float
    depth: float
    bump: float  # the strength of the strongest bump. A planet makes none, so this is only noise.


class _Light:
    """The missing light at every time, and how large the noise is for dips of any length."""

    def __init__(self, time: np.ndarray, flux: np.ndarray) -> None:
        good = np.isfinite(flux)
        self.time, self.missing = time[good], 1 - flux[good]
        step = float(np.median(np.diff(time)))
        single = 1.4826 * np.median(np.abs(self.missing - np.median(self.missing)))
        filled = np.r_[0, np.cumsum(np.where(np.isfinite(flux), 1 - flux, 0))]
        lengths = np.unique(np.round(np.geomspace(1, max(12 / 24 / step, 2), 12)).astype(int))
        # Neighbours may be too high or too low together. Then averages are worse than they should be.
        worse = [1.4826 * np.median(np.abs(filled[n:] - filled[:-n])) / np.sqrt(n) / single for n in lengths]  # fmt: skip
        self.lengths, self.noises = lengths * step * 24, single * np.maximum(worse, 1)

    def noise(self, hours: float) -> float:
        return float(np.interp(hours, self.lengths, self.noises))

    def fold(self, period: float, parts: int = 4) -> Dip:
        """The strongest dip when the light is cut into pieces of this length and laid on top of each
        other. A dip is made of about `parts` bins."""
        hours = usual_hours(period)
        n = max(int(period * 24 / hours * parts), 2 * parts)
        place = (self.time / period % 1 * n).astype(int) % n
        most = parts * 3 // 2
        light = np.bincount(place, self.missing, n)
        points = np.bincount(place, minlength=n)
        light, points = (np.r_[0, np.cumsum(np.r_[v, v[:most]])] for v in (light, points))
        best, bump = (0.0, 0.0, hours, 0.0), 0.0
        for wide in range(parts // 2, most + 1, max(1, parts // 4)):
            total, count = (v[wide : wide + n] - v[:n] for v in (light, points))
            strength = total / np.sqrt(np.maximum(count, 1))
            i = int(np.argmax(strength))
            long = wide / n * period * 24
            noise = self.noise(long)
            bump = max(bump, -float(strength.min()) / noise)
            if strength[i] / noise > best[0]:
                best = float(strength[i]) / noise, (i + wide / 2) / n * period % period, long, float(total[i] / count[i])  # fmt: skip
        return Dip(*best, bump)

    def without(self, signal: Signal) -> _Light:
        """The same light without the times of these dips."""
        rest = object.__new__(_Light)
        off = (self.time - signal.start + signal.period / 2) % signal.period - signal.period / 2
        keep = np.abs(off) > signal.hours / 24
        rest.time, rest.missing = self.time[keep], self.missing[keep]
        rest.lengths, rest.noises = self.lengths, self.noises
        return rest


def _strongest(light: _Light, tries: np.ndarray) -> tuple[Signal, float]:
    """The best period, first roughly and then finer and finer, and the strongest bump of all."""
    rough = [light.fold(p) for p in tries]
    i = int(np.argmax([dip.strength for dip in rough]))
    period, step = tries[i], abs(tries[max(i - 1, 0)] - tries[min(i + 1, len(tries) - 1)]) / 2
    for parts in (8, 16):
        near = np.linspace(period - step, period + step, 31)
        period = near[int(np.argmax([light.fold(p, parts).strength for p in near]))]
        step /= 8
    dip = light.fold(period, 16)
    start = dip.start + np.ceil((light.time[0] - dip.start) / period) * period
    signal = Signal(float(period), float(start), float(dip.hours), dip.depth, dip.strength, 0)
    return signal, max(d.bump for d in rough)


def _check(light: _Light, signal: Signal) -> Signal:
    """Asks what a careful astronomer would ask."""
    number = np.round((light.time - signal.start) / signal.period).astype(int)
    inside = np.abs(light.time - signal.start - number * signal.period) < signal.hours / 48
    points = np.bincount(number[inside] - number.min(), minlength=number.max() - number.min() + 1)
    total = np.bincount(number[inside] - number.min(), light.missing[inside], len(points))
    seen = points >= max(1, 0.5 * points.max(initial=0))
    noise = light.noise(signal.hours)
    doubts = []
    if seen.sum() < 3:
        doubts.append("fewer than three dips were seen")
    else:  # A flare can spoil one of the dips, so this is about the typical ones.
        deep = np.where(seen, total / np.maximum(points, 1), np.nan)
        odd, even = np.nanmedian(deep[1::2]), np.nanmedian(deep[::2])
        parts = 1 / max(seen[1::2].sum(), 1) + 1 / max(seen[::2].sum(), 1)
        error = 1.25 * noise * np.sqrt(parts / points[seen].mean())
        if abs(odd - even) > 4 * error + 0.05 * signal.depth:
            doubts.append("every second dip is deeper, so these are two stars")
    differ = ((total[seen] / points[seen] - signal.depth) ** 2 * points[seen]).sum() / noise**2
    if not doubts and differ > 4 * seen.sum() + (0.2 * signal.strength) ** 2:
        doubts.append("the dips are not alike")
    if signal.depth > 0.04:
        doubts.append("too large for a planet")
    second = light.without(signal).fold(signal.period)
    if second.strength > 5 and second.depth > 0.1 * signal.depth:
        doubts.append("there is a smaller dip in between, so the other one is a star that shines")
    return signal._replace(count=int(seen.sum()), doubts=tuple(doubts))


def find(time: np.ndarray, flux: np.ndarray, shortest: float = 0.8, longest: float | None = None, window: float = 1.1, most: int = 5) -> list[Signal]:  # fmt: skip
    """All dips that come back regularly, the strongest first. The times are in days and evenly spaced, and
    missing values are nan. `window` is the number of days over which the light of the star itself is
    thought to be smooth. At least three dips are needed, so `longest` is a third of all days."""
    time, flux = np.asarray(time, dtype=float), np.asarray(flux, dtype=float)
    step = float(np.median(np.diff(time)))
    flat = flatten(flux, round(window / step))
    spread = 1.4826 * np.nanmedian(np.abs(flat - 1))
    flat = np.where(flat > 1 + 4 * spread, np.nan, flat)  # Planets make no light, but flares do.
    light = _Light(time, flat)
    days = time[-1] - time[0]
    tries = periods(days, shortest, longest or days / 3)
    found: list[Signal] = []
    while len(found) < most:
        signal, bump = _strongest(light, tries)
        # If the noise makes bumps that are as regular as the dips, then the dips are noise, too.
        if signal.strength < max(NEEDED, bump):
            break
        found.append(_check(light, signal))
        light = light.without(signal)
    return found
