# dimstar

[![tests](https://github.com/solomonriaz/dimstar/actions/workflows/tests.yml/badge.svg)](https://github.com/solomonriaz/dimstar/actions/workflows/tests.yml)

![Above: the light of a star, which goes up and down. Below: ten dips on top of each other, which show a planet](picture.svg)

`dimstar` finds planets in the light of stars. A planet that passes in front of its star hides a tiny part of the light, again and again. The one in the picture hides 0.03% of it, while the star itself changes by 3.6%. In the light of 240 made-up stars, `dimstar` found 202 of the 203 planets whose dips together are at least ten times stronger than the noise, all with the right period. Around 100 stars without a planet it reported nothing.

```python
from dimstar import find
from stars import planet, two_stars

time, flux, truth = planet(seed=1084)
for s in find(time, flux):
    print(f"every {s.period:.3f} days, {s.depth:.2%} less light, {s.strength:.0f} times the noise")
print(f"truth: every {truth['period']:.3f} days")

time, flux, truth = two_stars(seed=0)
print(*find(time, flux, most=1)[0].doubts)
```

```
every 7.942 days, 0.03% less light, 31 times the noise
truth: every 7.942 days
every second dip is deeper, so these are two stars
```

## Inspired by xAI

xAI was founded to [understand the true nature of the universe](https://techcrunch.com/2023/07/12/elon-musk-wants-to-build-ai-to-understand-the-true-nature-of-the-universe/). Until 1992 nobody knew for sure if there are planets around other stars. Now we know thousands of them, and most were found by watching stars get a little darker. I wanted to know how one can be so sure about something that small.

This is an independent project. It is not affiliated with xAI.

## How it works

1. **Flatten.** Spots on a star turn in and out of sight, so its light goes up and down much more than a planet could change it. Around every value the program fits a curve to about one day of light. Values far off the curve do not count for it, so the dips survive.
2. **Fold.** The light is cut into pieces of the same length, and all pieces are laid on top of each other. With the right length, the dips add up and the noise does not. All lengths are tried, in steps so fine that the last dip moves by a third of its own length. This is the idea of [Kovács, Zucker and Mazeh](https://doi.org/10.1051/0004-6361:20020802).
3. **Is it real?** Noise that remembers itself for some hours looks like a dip more often than one would think. So the program measures how much averages over one, two or more hours vary. A signal needs 7.1 times this noise, which is [the limit that was used for the Kepler telescope](https://exoplanetarchive.ipac.caltech.edu/docs/API_tce_columns.html). It also has to be stronger than the strongest bump. No planet makes a star brighter, so bumps show what noise can do.
4. **Is it a planet?** Two stars that hide each other can look like a planet. The program asks a few questions. Is every second dip deeper? Is there a smaller dip in between? Is it too large for a planet? Were there at least three dips, and are they alike? The answers come with the signal as `doubts`.

After that, the dips are removed and the search starts again for the next planet.

## Results

From `results.json`, written by `python benchmark.py`. The stars are made up. They have spots, flares, a surface that boils, noise, and a day without data. Each one is watched for 80 days. The limits in the program were chosen on other made-up stars of the same kind.

| Strength of all dips together | Planets | Found | Found by the strongest wave |
| --- | --- | --- | --- |
| below 5 | 14 | 0 | 0 |
| 5 to 7.1 | 10 | 1 | 0 |
| 7.1 to 10 | 13 | 5 | 0 |
| 10 to 15 | 20 | 19 | 0 |
| 15 to 30 | 26 | 26 | 0 |
| above 30 | 157 | 157 | 46 |

The last column is a simpler idea, which takes the strongest wave in the flattened light as the period. No planet was reported with a wrong period. Half of the periods are right to one part in 10,000, and half of the sizes to 3%.

| Question | Answer |
| --- | --- |
| Stars without a planet for which something was reported | 0 of 100 |
| Pairs of stars that were noticed | 79 of 80 |
| Pairs of stars that got a doubt, as they should | 70 of 79 |
| Planets that got a doubt, although they are real | 4 of 208 |
| Planets found in 120 stars without the first step | 29, and 103 with it |

One star takes about 1 second.

## Where it fails

- 9 pairs of stars passed as planets. If two stars are almost alike, all dips look the same. Then the pair looks like one small planet that comes twice as often. Other telescopes have to help there.
- Below ten times the noise it gets hard. It found 5 of 13 planets between 7.1 and 10.
- Real stars are more difficult than mine. I know what I put into them.

## Run it

```
git clone https://github.com/solomonriaz/dimstar
cd dimstar
pip install -e ".[dev]"
pytest
python benchmark.py
```

## Limitations

The orbits are round, and the stars are like the Sun. The search needs at least three dips, so planets with long years stay hidden. The times have to be evenly spaced.

## License

MIT, for the code in this repository.
