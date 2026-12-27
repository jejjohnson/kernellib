---
title: "3b.1 · Differences and distances"
subtitle: "Kernel tutorials · distances"
short_title: "3b.1 Differences and distances"
description: "Most kernels start with a subtraction: one input minus the other. The difference still knows the direction, and the distance has forgotten it. Near the equator cold waves travel to the west, and seven buoys only see them pass. A kernel of the distance can't fill the gaps between the buoys. A kernel of the difference can, and it finds the speed of the waves on the way."
label: "kern-difference"
date: "2026-12-27"
keywords: ["kernel", "difference", "distance", "stationary", "isotropic", "anisotropy", "advection", "tropical instability waves", "sea surface temperature", "OISST", "kernellib"]
abbreviations:
  RBF: Radial basis function, the kernel that looks like a bell
  OISST: Optimum Interpolation Sea Surface Temperature, a daily world map made by NOAA from satellites, ships and buoys
  ARD: Automatic relevance determination, one length for each column of the input
---

+++ {"part": "abstract"}

In this tutorial we look at what happens inside a kernel before the bell: it subtracts one input from the other. The result is a difference. It has a sign for each column, so it knows the direction. If we take its length, we get a distance, and the direction is gone. We see when this matters with cold waves near the equator, which travel to the west. Seven buoys read them, and we want the sea in between. With a distance the buoys can't help each other, and the error is 0.77 °C, the same as with straight lines from buoy to buoy. With the difference it is 0.51 °C.

+++

(kern-difference-problem)=
## The problem

In the last chapters we wrote things like $k(\vect{x}, \vect{x}') = \exp(-d^2 / 2 \ell^2)$ and talked about $\ell$, about the size, and about the shape of the bell. We never talked about $d$. But the bell only sees $d$. If $d$ is wrong, the nicest bell can't help. This chapter is about the step before the bell:

```text
two inputs       the difference         the distance          the kernel
 x, x'     ──▶    Δ = x − x'     ──▶    d = ‖Δ‖        ──▶    exp(−d² / 2ℓ²)
                 how far, and           only how far          how alike
                 in which direction
                 ╰────── this chapter ───────╯                ╰ chapters 1 to 3 ╯
```

On this page we look at the first arrow and the second one. **What do we lose when we go from the difference to the distance?**

### Running example: Cold waves near the equator

In the Pacific, just north of the equator, cold water from the south meets warm water from the north. In the second half of most years the border between them makes waves, more than 1,000 km long, and they all travel to the west [@legeckis1977]. We take the sea temperature along one line, 2° N, from 150° W to 109° W, for 120 days in 2010 [@huang2021oisst].

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Buoys, every 6° |  | 7 | — |
| Days between two readings |  | 3 | days |
| Readings | $N$ | 280 | — |
| Columns: longitude and day | $D$ | 2 | — |
| Spread of the temperature |  | 1.33 | °C |

The buoys are not real. We have the whole line from NOAA, we only look at it at seven places, and we keep the rest to check.

::::{figure}
:label: fig-kern-difference-map

:::{anywidget} figures/difference.mjs
:css: figures/start.css

{
  "figure": "map",
  "alt": "The sea temperature with the longitude to the right and the days upwards. Blue and orange bands lean to the left as time goes on: the waves travel to the west. Seven dotted vertical lines are the buoys"
}
:::

One row is one day. Follow a blue band upwards: it moves to the left, so to the west. The second button shows what the seven buoys know.
::::

:::{dropdown} Code: download the line and put seven buoys on it

It reads less than 1 MB and needs no login.

```python
import io
import urllib.request

import numpy as np

SITE = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/ncdcOisst21Agg_LonPM180.csvp"
WHAT = (
    "?sst%5B(2010-07-20):(2010-11-16)%5D%5B(0.0)%5D"
    "%5B(2.125)%5D%5B(-150.125):2:(-109.125)%5D"
)
text = urllib.request.urlopen(SITE + WHAT, timeout=300).read().decode()
lon, sea = np.genfromtxt(
    io.StringIO(text), delimiter=",", skip_header=1, usecols=(3, 4)
).T
lon = np.unique(lon)
sea = sea.reshape(-1, len(lon))  # one row for each day
days = np.arange(float(len(sea)))

buoys = np.arange(2, len(lon), 12)
seen = np.zeros(sea.shape, bool)
seen[1::3, buoys] = True
everywhere = np.stack(np.meshgrid(lon, days), -1).reshape(-1, 2)
X, y = everywhere[seen.ravel()], sea[seen]  # longitude first, then the day
print(sea.shape, X.shape)
```
:::

(kern-difference-idea)=
## The idea

**ELI5: where is the train?** A friend calls you from a station: "The train has just left here". You wait at another station, 100 km away. Is this good news? If you only know "100 km", you can't tell. If your station is the next one, the train comes to you in an hour. If it is the last one, the train has already been there. The distance is the same. You also need to know in which direction the train goes.

The waves are the train, and the buoys are the stations.

:::{prf:algorithm} From two inputs to a kernel
**Input:** two inputs $\vect{x}$ and $\vect{x}'$.

1. Subtract: $\vect{\Delta} = \vect{x} - \vect{x}'$ ([Step 1](#kern-difference-step-1)). If a column is an angle or an hour, go the short way round ([Step 4](#kern-difference-step-4)).
2. If a direction is special, tilt or stretch the difference with a matrix, $\mat{A} \vect{\Delta}$ ([Step 3](#kern-difference-step-3)).
3. Take the length: $d = \lVert \mat{A} \vect{\Delta} \rVert$.
4. Put it into the bell.

**Output:** a number that says how alike they are.
:::

(kern-difference-model)=
## What we assume

:::{prf:assumption} Only the difference counts
:label: kern-difference-a1
:enumerator: A1

Two readings that are 5° and 10 days apart are equally alike in July and in October, in the west and in the east. This is what {term}`stationary` means.
:::

:::{aside}
**A1 breaks** a bit even here: the waves are a bit weaker in the west.
:::

:::{prf:assumption} One speed
:label: kern-difference-a2
:enumerator: A2

If the pattern moves, it moves with one speed, always and everywhere.
:::

:::{aside}
**A2 breaks** when the current changes, and in a storm. For a speed that is only known roughly there is `RandomAdvectionRBF`.
:::

(kern-difference-step-1)=
### Step 1: Two tables

For $N$ inputs we can subtract each one from each other one. In NumPy this is one line, `X[:, None] - X[None]`. We get a table with $N$ rows and $N$ columns, and in each cell there is not a number but an arrow with $D$ numbers:

$$
\vect{\Delta}_{nm} = \vect{x}_n - \vect{x}_m \in \mathbb{R}^D
$$ (kern-difference-eq-delta)

The length of each arrow gives the second table, which has only one number in each cell. Our columns have different units, degrees and days, so each one needs its own scale $\ell_x$ and $\ell_t$ before we can add them ([page 2.3](#kern-input)):

$$
d_{nm}^2 = \left( \frac{\Delta x}{\ell_x} \right)^2 + \left( \frac{\Delta t}{\ell_t} \right)^2
$$ (kern-difference-eq-distance)

::::{figure}
:label: fig-kern-difference-pairs

:::{anywidget} figures/difference.mjs
:css: figures/start.css

{
  "figure": "pairs",
  "alt": "On the left five readings on a plane of longitude and day. On the right a table with five rows and five columns, and an arrow in each cell. The arrow in row 2 and column 1 points the other way than the one in row 1 and column 2"
}
:::

Click on a cell to see its pair. Then go to the distances: the arrows become circles.
::::

| | Differences | Distances |
|:--|:--|:--|
| Shape | $N \times N \times D$ | $N \times N$ |
| The other way round | $\vect{\Delta}_{mn} = -\vect{\Delta}_{nm}$ | $d_{mn} = d_{nm}$ |
| Diagonal | zero | zero |
| Knows the direction | yes | no |

**Numbers check.** The table of our 280 readings has 280 × 280 × 2 = 156,800 numbers, or 1.3 MB with 8 bytes each. The distances need half of this. ✓

(kern-difference-step-2)=
### Step 2: What the distance forgets

Because we have the whole line, we can measure how alike two readings really are. We take all pairs with the same difference, for example 5° to the west and 10 days later, and compute their correlation. We do this for every difference.

::::{figure}
:label: fig-kern-difference-lags

:::{anywidget} figures/difference.mjs
:css: figures/start.css

{
  "figure": "lags",
  "alt": "Three pictures with the difference in longitude to the right and the difference in time upwards. The measured one has narrow bands that lean to the left. The kernel of a distance is a round spot. The kernel after a tilt is a narrow spot that leans like the bands"
}
:::

The middle of each picture is a reading compared with itself. To the right: further east. Upwards: later. The two kernels have the settings that we fit in Step 3.
::::

| Difference | Measured correlation |
|:--|--:|
| 5° to the west, 10 days later | 0.61 |
| 5° to the east, 10 days later | 0.05 |
| 6° to the east or west, same day | 0.00 |
| same place, 15 days later | −0.04 |
| same place, 31 days later | 0.49 |

Look at the first two rows. **They have the same distance, whatever the scales $\ell_x$ and $\ell_t$ are, because a square doesn't see the sign.** So every kernel of this distance must give them the same number. But one pair is very alike, and the other one is not at all.

The third row is important for our buoys. They are 6° apart, and this is about half of a wave. On the same day two neighbours know nothing about each other.

**Numbers check.** The same place is alike again after about 31 days, so this is the time between two waves. Each wave moves about 5° in 10 to 11 days, so in 31 days it moves about 14°, or 1,600 km. It fits with "more than 1,000 km" ✓.

(kern-difference-step-3)=
### Step 3: Keep the direction with a tilt

The picture above is a narrow spot, but it leans. So we go with the waves. If they move by $c$ degrees each day, then after $\Delta t$ days we expect the same water at $c \, \Delta t$. What counts is how far we are from there:

$$
d^2 = \left( \frac{\Delta x - c \, \Delta t}{\ell_x} \right)^2 + \left( \frac{\Delta t}{\ell_t} \right)^2
= \lVert \mat{A} \vect{\Delta} \rVert^2, \qquad
\mat{A} = \begin{bmatrix} 1 / \ell_x & -c / \ell_x \\ 0 & 1 / \ell_t \end{bmatrix}
$$ (kern-difference-eq-tilt)

This is a distance again, and we put it into the same RBF. But we have used the signs of the difference *before* we took the length. In fluid dynamics this is called going with the flow. In geostatistics it is one case of {term}`geometric anisotropy`.

**It is always a valid kernel.** We only moved the inputs, from $\vect{x}$ to $\mat{A} \vect{x}$, and [page 3.1](#kern-valid) has shown that this never breaks a kernel.

**What we can't do.** A kernel must be symmetric, $k(\vect{x}, \vect{x}') = k(\vect{x}', \vect{x})$. If we swap the inputs, every sign in $\vect{\Delta}$ turns. So $k(\vect{\Delta}) = k(-\vect{\Delta})$, and the pictures above look the same if you turn them by 180°. "West" alone means nothing for such a kernel, because it is "east" from the other side. But "west *and* later" is not the same as "east *and* later". **The kernel sees an axis in the plane, and not an arrow.**

Now we fit both kernels on the 280 readings, with the settings of the best {term}`evidence`:

| | Distance | Difference, with a tilt |
|:--|--:|--:|
| Length in longitude $\ell_x$ | 2.3°, or shorter | 2.2° |
| Length in time $\ell_t$ | 4.3 days | 8.7 days |
| Speed $c$ | — | 0.45° a day to the west |
| Evidence | −343.4 nats | **−329.8 nats** |

::::{figure}
:label: fig-kern-difference-speed

:::{anywidget} figures/difference.mjs
:css: figures/start.css

{
  "figure": "speed",
  "alt": "On the left the guess of the sea. With no speed there are only spots at the buoys, and with 0.5 degrees a day to the west there are leaning bands. On the right the evidence and the error for each speed. The evidence is best at 0.4 to 0.5 to the west, and the error is smallest at 0.5"
}
:::

For each speed the other settings are fitted again. Move the slider to the west, and the waves appear.
::::

With the distance we only get spots around the buoys. The fit has noticed that neighbours have nothing in common on the same day, so it makes $\ell_x$ short, and between the buoys the guess goes back to the mean. How short, it can't say: for any length below 2.3° the evidence is the same within 0.1 nats, because no two buoys are that close. We took the longest one, which is kind to the distance. With 1° the error would be 1.0 °C.

With the difference, the kernel looks at the buoy in the east some days ago. **And we got a number for free: 0.45° a day is 0.58 m/s.** Nobody told the kernel how fast the waves are. **Numbers check.** 0.453 × 111.2 km / 86,400 s = 0.58 m/s ✓.

There is also a small second hill in the evidence at about 0.3 to the *east*. This is not an ocean current, it comes from the buoys. They are 6° apart, so with a bit of bad luck a wave can also be read as another wave that goes the other way. It is the same effect as wheels that turn backwards in a film. The error there is 1.4 °C, worse than the mean. If your buoys are far apart, look for more than one hill.

(kern-difference-step-4)=
### Step 4: Differences that go round

Before you take a length, look if your subtraction makes sense at all. Some columns go round and start again:

| Column | Two inputs | Plain difference | The short way |
|:--|:--|--:|--:|
| Longitude | 179° E and 179° W | 358° | −2° |
| Hour of the day | 23:00 and 01:00 | 22 h | −2 h |
| Wind direction | 350° and 10° | 340° | −20° |

The fix is one line, with $P$ for one full turn:

$$
\Delta \leftarrow \big( (\Delta + P/2) \bmod P \big) - P/2
$$ (kern-difference-eq-wrap)

But be careful, a short way in a distance does not make a valid kernel. The RBF of this distance can break, like the RBF of the way along the surface on [page 3.1](#kern-valid). The safe way is to put the angle on a circle first, $(\cos, \sin)$, and to subtract there. This is what [page 2.3](#kern-input) does, and the periodic kernel too.

(kern-difference-step-5)=
### Step 5: Which kernel needs what

Not every kernel looks at a distance:

| What the kernel uses | Kernels | If you move all inputs by the same step |
|:--|:--|:--|
| the distance $d$ with one length | RBF, Matérn, rational quadratic | nothing changes, also if you turn them |
| the distance with one length for each column (ARD) | the same ones, like our first kernel | nothing changes, but you can't turn them |
| the difference $\vect{\Delta}$ with its signs | a tilt (`LinearTransform`), a pattern that moves (`Advected`), spectral mixtures | nothing changes, but you can't turn them |
| the dot product $\vect{x}^\top \vect{x}'$ | linear, polynomial | it changes! They need an origin |
| the inputs themselves | a length that changes from place to place | it changes |

The first row is called *isotropic*, and the first three together are *stationary*. A length for each column is between the two worlds. It can stretch along the columns, but it forgets the signs, so it can't lean.

**So use the distance when no direction is special.** It is simpler and has fewer settings. Use the difference if something moves (waves, eddies, clouds, fronts), if something is longer in one direction (a river plume along the coast), or if your readings are vectors, like currents. For a current it matters if the second place is downstream of the first one or beside it ([chapter 15](#kern-ch15)). And if you want slopes of a kernel, you need the difference with its sign ([chapter 11](#kern-ch11)).

(kern-difference-solved)=
### Running example: The sea between the buoys

We fill the whole line from the 280 readings, once with each kernel. In kernellib the tilt is `LinearTransform`.

:::{dropdown} Code: a distance and a difference

```python
import gaussx_linalg
import jax
import jax.numpy as jnp
import kernellib as kl

jax.config.update("jax_enable_x64", True)
Z, mean = jnp.asarray(X), y.mean()


def tilt(across, along, speed):
    return jnp.array([[1 / across, -speed / across], [0.0, 1 / along]])


def fit(size, noise, across, along, speed):
    k = size**2 * kl.LinearTransform(kl.RBF(), tilt(across, along, speed))
    A = kl.to_operator(k, Z, noise=noise**2)
    alpha = gaussx_linalg.solve(A, y - mean)
    nats = -0.5 * (y - mean) @ alpha - 0.5 * gaussx_linalg.logdet(A)
    nats -= 0.5 * len(y) * jnp.log(2 * jnp.pi)
    guess = mean + k(jnp.asarray(everywhere), Z) @ alpha
    return float(nats), np.asarray(guess).reshape(sea.shape)


between = ~seen & (lon >= lon[buoys[0]]) & (lon <= lon[buoys[-1]])
for name, settings in {
    "distance": (1.242, 0.346, 2.34, 4.32, 0.0),
    "difference": (1.20, 0.345, 2.17, 8.75, -0.453),
}.items():
    nats, guess = fit(*settings)
    error = np.sqrt(np.mean((guess - sea)[between] ** 2))
    print(name, round(nats, 1), round(error, 2))
```
:::

(kern-difference-test)=
### Is it good?

We compare on all cells between the first and the last buoy that no buoy has read. And we also try two rivals without a kernel.

| How we fill the gaps | Error |
|:--|--:|
| The mean of the readings | 1.34 °C |
| Straight lines from buoy to buoy | 0.77 °C |
| Kernel of the distance | 0.77 °C |
| Kernel of the distance, with the two lengths that are best for the hidden sea | 0.73 °C |
| Straight lines, but along the tilt | 0.57 °C |
| **Kernel of the difference** | **0.51 °C** |

Look at the fifth row. Straight lines with the right direction are better than the best kernel with a distance, and this one even had help, because we chose its lengths with the true sea. **The direction is worth more than the kernel here.** But the simple lines don't know the speed. They took it from the evidence of the kernel.

(kern-difference-cost)=
## What it costs

| What | Numbers in memory | $N$ = 280 | $N$ = 10,000 |
|:--|:--|--:|--:|
| Table of differences | $N^2 D$ | 1.3 MB | 1.6 GB |
| Table of distances | $N^2$ | 0.6 MB | 0.8 GB |
| First $\mat{A} \vect{x}$, and then distances | $N^2$ | 0.6 MB | 0.8 GB |

**Numbers check.** 10,000² × 2 × 8 bytes = 1.6 GB ✓. The last row is the trick to remember. A tilt of the difference is the same as a tilt of the inputs, because $\mat{A} (\vect{x} - \vect{x}') = \mat{A} \vect{x} - \mat{A} \vect{x}'$. So we never need the big table of arrows, and kernellib never builds it here.

(kern-difference-breaks)=
## When it breaks

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#kern-difference-a1), only the difference counts | the waves are stronger in the east than in the west | errors that are larger in the east | a size that changes with the place, as on [page 2.2](#kern-combine) |
| [A2](#kern-difference-a2), one speed | the current turns | bands that bend, and a short $\ell_t$ | an uncertain speed, or a fit for each month |
| The readings are close enough | buoys more than half a wave apart | two hills in the evidence | more places, or what you know about the direction |
| The difference makes sense | longitudes over the dateline, hours over midnight | a jump in the map at one line | [go round](#kern-difference-step-4), or use a circle |
| Straight degrees are fine | a line from the equator to Norway | 1° of longitude gets shorter | the [next page](#kern-panama) |

(kern-difference-which)=
## Which one to take

| You have | Take |
|:--|:--|
| no special direction | the distance |
| columns with different units | one length for each column |
| something that moves with one speed | a tilt with the speed, `LinearTransform` or `Advected` |
| something that is long along a coast or a front | `GeometricAnisotropy`: an angle and a ratio |
| angles, hours, days of the year | a circle first, and then the distance |

(kern-difference-chapter)=
## The chapter

| Page | Question |
|:--|:--|
| 3b.1, this page | What is the difference, and what does the distance forget? |
| [3b.2](#kern-panama) | Two places on each side of Panama: which distance is the right one? |
| [3b.3](#kern-hidden) | Which distances give a kernel, and which distance is hidden in a kernel? |
| [3b.4](#kern-crowd) | How do we compute them for 100,000 points, and correctly? |

(kern-difference-reference)=
## Words and symbols

{term}`Stationary` and {term}`length` are explained on [page 2.1](#kern-base-reference), {term}`evidence` on [page 2.2](#kern-combine), and {term}`ARD` on [page 2.3](#kern-input). New here are:

:::{glossary}
Difference
: One input minus the other. It has a number with a sign for each column.

Isotropic
: The kernel only depends on the distance, so all directions are equal.

Geometric anisotropy
: The kernel becomes isotropic after you stretch, turn or tilt the inputs with one matrix.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$, $D$ | readings, columns of the input | — | — |
| $\vect{x}_n$ | longitude and day of a reading | $\mathbb{R}^{2}$ | °, days |
| $\vect{\Delta}$, $\Delta x$, $\Delta t$ | difference, and its two columns | $\mathbb{R}^{2}$ | °, days |
| $d$ | distance, after the scaling | $\mathbb{R}_{\ge 0}$ | — |
| $\ell_x$, $\ell_t$ | lengths in longitude and in time | $\mathbb{R}_{> 0}$ | °, days |
| $c$ | speed of the pattern, negative to the west | $\mathbb{R}$ | ° per day |
| $\mat{A}$ | tilt and scaling of the inputs | $\mathbb{R}^{2 \times 2}$ | 1/°, 1/day |
| $P$ | one full turn | $\mathbb{R}_{> 0}$ | ° or h |
:::

The numbers, the checks and the drawing code are in GeoBench, in [`reports/kern-cold-waves/`](https://github.com/jejjohnson/geobench/tree/main/reports/kern-cold-waves).
