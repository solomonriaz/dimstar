import numpy as np
import pytest

from dimstar import NEEDED, dips, find, flatten, hidden, periods, usual_hours
from stars import far, planet, seen, star, two_stars


def overlap(z, k):
    """The share of a circle of radius 1 that a circle of radius k covers, from the textbooks."""
    if z >= 1 + k:
        return 0.0
    if z <= abs(1 - k):
        return min(k * k, 1.0)
    a, b = np.arccos((z * z + k * k - 1) / (2 * z * k)), np.arccos((z * z + 1 - k * k) / (2 * z))
    return (k * k * a + b - np.sqrt(4 * z * z - (1 + z * z - k * k) ** 2) / 2) / np.pi


@pytest.mark.parametrize("size", [0.01, 0.1, 0.5, 0.9, 1.3])
def test_a_star_that_is_equally_bright_everywhere(size):
    z = np.linspace(0, 2.5, 60)
    assert hidden(z, size, dark=(0, 0)) == pytest.approx([overlap(v, size) for v in z], abs=2e-5)


def test_everything_is_hidden():
    assert hidden(0.0, 1.0) == pytest.approx(1, abs=1e-5)
    assert hidden([0.3, 3.0], 2.0) == pytest.approx([1, 0], abs=1e-5)


def test_the_edge_of_a_star_is_darker():
    assert hidden(0.0, 0.1) > 0.01 > hidden(0.85, 0.1) > 0


def test_dips_come_back():
    time = np.linspace(0, 20, 4001)
    light = dips(time, period=4.0, start=1.0, size=0.1, far=10.0)
    assert light[np.isclose(time % 4, 1)] == pytest.approx(hidden(0.0, 0.1)[0])
    assert light[np.abs(time % 4 - 1) > 0.15].max() == 0
    assert light[np.isclose(time % 4, 3)].max() == 0  # The planet is behind the star.
    long = (light > 0).mean() * 4  # days, compared with the formula for a straight path
    assert long == pytest.approx(4 / np.pi * np.arcsin(1.1 / 10), rel=0.05)


def test_flattening():
    time = np.arange(0, 30, 1 / 48)
    curve = 1 + 0.02 * np.sin(2 * np.pi * time / 8) + 0.001 * time
    dip = 0.01 * (np.abs(time % 5 - 2) < 0.08)
    flux = curve * (1 - dip)
    flux[640:700] = np.nan
    flat = flatten(flux, 53)
    assert np.isnan(flat[640:700]).all()
    good = np.isfinite(flat)
    assert good.sum() > len(time) - 100
    assert flat[good] == pytest.approx((1 - dip)[good], abs=1e-3)


def test_flattening_does_not_bend_the_ends():
    """An average would, because it only sees one side of a slope there."""
    flux = 1 + 0.01 * np.arange(300) / 48
    assert flatten(flux, 53) == pytest.approx(np.ones(300), abs=1e-6)


def test_no_period_is_missed():
    tries = np.sort(periods(80, 0.8, 27))
    assert tries[0] == pytest.approx(0.8) and tries[-1] == pytest.approx(27)
    dips_between = 80 / tries[1:]
    moved = np.diff(tries) * dips_between * 24  # hours that the last dip moves
    assert (moved < [usual_hours(p) / 2.9 for p in tries[1:]]).all()


def test_a_planet_is_found():
    time, flux = star(1, noise=2e-4)
    hidden_light = seen(time, 7.3, 2.0, 0.03, 0.3)
    (signal,) = find(time, flux * (1 - hidden_light))
    assert signal.period == pytest.approx(7.3, abs=0.01)
    assert signal.start == pytest.approx(2.0, abs=0.05)
    assert signal.size == pytest.approx(0.03, rel=0.1)
    assert signal.count in (10, 11) and signal.doubts == ()
    assert signal.strength > NEEDED


def test_two_planets():
    time, flux = star(2, noise=1e-4)
    for period, start, size in ((5.1, 1.0, 0.03), (11.7, 4.0, 0.025)):
        flux = flux * (1 - seen(time, period, start, size, 0.2))
    found = find(time, flux)
    assert sorted(s.period for s in found) == pytest.approx([5.1, 11.7], abs=0.02)
    assert all(not s.doubts for s in found)


def test_nothing_is_found_where_nothing_is():
    assert [find(*star(seed, days=50, swing=5e-3, turn=7 + seed)) for seed in range(6)] == [[]] * 6


def test_two_stars_are_not_a_planet():
    doubted = [find(*two_stars(seed)[:2], most=1)[0].doubts for seed in (0, 2, 3, 4, 5, 6)]
    assert all(doubted)


def test_deeper_dips_every_second_time():
    time, flux = star(3, noise=1e-4)
    for start, size in ((1.0, 0.05), (4.0, 0.04)):
        flux = flux * (1 - seen(time, 6.0, start, size, 0.2))
    signal = find(time, flux, most=1)[0]
    assert signal.period == pytest.approx(3.0, abs=0.01)
    assert "every second" in signal.doubts[0]


def test_two_dips_are_not_enough():
    time, flux = star(4, days=40, noise=1e-4)
    flux = flux * (1 - seen(time, 18.0, 6.0, 0.05, 0.1))
    signals = find(time, flux, longest=20)
    assert signals and "fewer than three" in signals[0].doubts[0]


def test_the_made_up_planets():
    time, flux, truth = planet(3)
    assert len(time) == len(flux) == 3840
    assert 0.8 < np.nanmin(flux) < 1 and np.isnan(flux).mean() < 0.06
    assert truth["strength"] > 20 and far(365.25) == pytest.approx(215, rel=0.01)
