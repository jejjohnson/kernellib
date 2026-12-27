---
title: "2.3 · Change the input"
subtitle: "Kernel tutorials · build one"
short_title: "2.3 Change the input"
description: "One RBF, and five maps in front of it: a length for each column, a logarithm of the depth, a circle for the year, a tilt, and the globe. We use them on the temperature of the sea off Nice against time and depth, and see what each map tells the kernel, what it repairs, and what it breaks."
label: "kern-input"
date: "2026-12-27"
keywords: ["kernel", "input warping", "ARD", "anisotropic kernel", "periodic kernel", "log transform", "longitude and latitude", "nonstationary kernel", "mixed layer", "thermocline", "Mediterranean", "DYFAMED", "kernellib"]
abbreviations:
  RBF: Radial basis function, the kernel that looks like a bell
  ARD: Automatic relevance determination, an old name for one length per column
  DYFAMED: A station in the Ligurian Sea, visited by ships since 1991
---

+++ {"part": "abstract"}

A kernel compares two inputs, and it believes us when we tell it how far apart they are. In this tutorial we leave the kernel as it is, always the same RBF, and change what goes into it. The example is again the station off Nice, but now with the depth: how warm is the water on this day, at this depth? We measure depth in doublings and not in metres, bend the year to a circle, and tilt the axes, because the summer needs months to go down. Every map says one thing that we know about the sea, and with the right one the error of the hidden readings falls to less than half. No map can make the kernel invalid.

+++

(kern-input-problem)=
## The problem

Until now our input was one number, the time. Most problems have more columns than this: longitude, latitude, depth, day, wind. An RBF asks only one question about two such inputs: how far apart are they? But what is the distance between "10 August at 20 m" and "3 September at 50 m"? You can't add 24 days and 30 metres. **How do we tell the kernel what is near?**

### Running example: The sea off Nice, against time and depth

It is the same ship and the same station as on [the last two pages](#kern-base) [@marty2010]. On each cruise an instrument goes down on a cable and measures the temperature on its way. We fit six depths of the 43 cruises from 1998 to 2001, and hide two things:

- the four depths **between** them, on the same cruises. Can the kernel fill a gap in depth?
- the 54 **later** cruises, 2002 to 2007. Can it say something about the future?

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Readings that we fit, at 10, 20, 50, 100, 200 and 400 m | $N$ | 257 | — |
| Hidden depths, at 30, 75, 150 and 300 m |  | 171 | — |
| Later cruises, at the six depths |  | 321 | — |
| One reading: time and depth | $\vect{x} = (t, z)$ |  | year, m |

If you always say the mean of all readings, the error is 1.03 °C at the hidden depths and 2.23 °C for the later cruises.

:::{dropdown} Code: download the cruises

It reads about 7 MB and needs the package `netCDF4`.

```python
import urllib.request

import netCDF4
import numpy as np

SITE = "https://www.ncei.noaa.gov/data/oceans/ndbc/oceansites/DATA/DYFAMED/"
SEEN, HIDDEN = (10, 20, 50, 100, 200, 400), (30, 75, 150, 300)  # m

# one row per cast: the day, and the mean of the readings close to each depth
days, casts = [], []
for year in range(1998, 2008):
    link = SITE + f"OS_DYFAMED_{year}_TSOF.nc"
    raw = urllib.request.urlopen(link, timeout=600).read()
    with netCDF4.Dataset("memory", memory=raw) as nc:
        get = lambda c: np.ma.filled(nc[c][:].astype(float), np.nan)
        good = lambda c: np.where(np.isin(get(f"{c}_QC"), (1, 2)), get(c), np.nan)
        for day, depth, degrees in zip(get("TIME"), good("PRES"), good("TEMP")):
            row = []
            for z in SEEN + HIDDEN:
                near = (abs(depth - z) <= max(2, 0.01 * z)) & np.isfinite(degrees)
                row.append(degrees[near].mean() if near.any() else np.nan)
            days.append(day)
            casts.append(row)
order = np.argsort(days)
days, casts = np.array(days)[order], np.array(casts)[order]

# casts that are less than three days apart are one cruise
cruise = np.cumsum(np.r_[0, np.diff(days) > 3])


def readings(depths, later):
    """Time in years since 2000 and depth, and the temperature."""
    x, y = [], []
    for z in depths:
        column = casts[:, (SEEN + HIDDEN).index(z)]
        for c in range(cruise[-1] + 1):
            t = 1950 + days[cruise == c].mean() / 365.2422 - 2000
            seen = column[cruise == c][np.isfinite(column[cruise == c])]
            if len(seen) and (t >= 2) == later:
                x.append((t, z))
                y.append(seen.mean())
    return np.array(x), np.array(y)


x, y = readings(SEEN, later=False)
x_between, y_between = readings(HIDDEN, later=False)
x_later, y_later = readings(SEEN, later=True)
print(len(y), len(y_between), len(y_later))  # 257 171 321
```
:::

(kern-input-idea)=
## The idea

**ELI5: draw another map.** You have a flat map of the world, and you measure with a ruler who lives near whom. On this map, the two sides of the Pacific are at the left and the right edge, so your ruler says that Fiji and Samoa are at opposite ends of the world. The ruler is fine. The *map* is wrong. You take a globe, put the same ruler on it, and now they are neighbours.

A kernel is the ruler. In this tutorial we never change it. We only draw better maps.

$$
k_w(\vect{x}, \vect{x}') = k\left( w(\vect{x}), w(\vect{x}') \right)
$$ (kern-input-eq-map)

Here $w$ is any function that takes one input and gives a new one. **The result is always a valid kernel**, and you see it in one line with the features of [page 1.1](#kern-readings-step-2): if $k(\vect{x}, \vect{x}') = \gvect{\phi}(\vect{x})^\top \gvect{\phi}(\vect{x}')$, then $k_w$ has the features $\gvect{\phi}(w(\vect{x}))$. Nothing can go wrong, because it is the same kernel, at other places.

:::{prf:algorithm} Change the input
**Input:** a base kernel, and what you know about "near".

1. Give each column its own length ([Step 1](#kern-input-step-1)).
2. If a step of the same size means less and less, take the logarithm ([Step 2](#kern-input-step-2)).
3. If a column comes back to where it started, put it on a circle ([Step 3](#kern-input-step-3)).
4. If two columns work together, tilt the axes ([Step 4](#kern-input-step-4)).
5. If the inputs are places on the Earth, use points in 3-D ([Step 5](#kern-input-step-5)).

**Output:** the map $w$. In kernellib it is `Warped(kernel, w)`.
:::

(kern-input-model)=
## The model

:::{prf:assumption} Near on the map means alike
:label: kern-input-a1
:enumerator: A1

After the map, only the straight distance counts. The same distance means the same similarity, everywhere on the map and in all directions.
:::

:::{aside}
**A1 breaks** when the size of the changes is different from place to place. A map can't repair this. In [the solved example](#kern-input-solved) we add an amplitude.
:::

:::{prf:assumption} The settings come from the 257 readings
:label: kern-input-a2
:enumerator: A2

For the lengths, the tilt, the size and the noise we take the values that make the readings most likely, as on [the last page](#kern-combine-a2).
:::

:::{aside}
**A2 breaks** for a map with many settings, for example a neural network. It can fold the readings together until they all look alike.
:::

The model is one RBF of size $s$ on the new inputs, and then the usual ridge fit:

$$
k_w(\vect{x}, \vect{x}') = s^2 \exp\left( -\frac{1}{2} \left\Vert w(\vect{x}) - w(\vect{x}') \right\Vert^2 \right)
$$ (kern-input-eq-model)

All lengths are inside of $w$. In the pictures, the depth axis is always the same: each step down doubles the depth.

(kern-input-step-1)=
### Step 1: A length for each column

The simplest map divides by a length. With one length for both columns, $w(\vect{x}) = (t/\ell, z/\ell)$, we say that one day is as far as one metre. Nobody would say this about the sea, but this is what happens when you put raw columns into a kernel with one length.

So each column gets its own length:

$$
w(\vect{x}) = \left( \frac{t}{\ell_t}, \frac{z}{\ell_z} \right)
$$ (kern-input-eq-ard)

For an RBF this is the same as a product of two kernels, one for the time and one for the depth: "alike if the days are close *and* the depths are close". In books it is called {term}`ARD`.

::::{figure}
:label: fig-kern-input-columns

:::{anywidget} figures/input.mjs
:css: figures/start.css

{
  "figure": "columns",
  "alt": "Four pictures against time and depth. The kernel is a blob around one point, small at depth and wide near the surface. The matrix is nearly diagonal. The function drawn from it has thin layers below 50 metres. The fit is warm in summer near the surface"
}
:::

Top left: how alike is every place and day to the orange point? Tap on another depth and watch the shape.
::::

The readings choose 77 days and 7.5 m. The evidence goes up by 86 nats against one length, so the two columns really need two lengths. But the hidden depths don't get better: 0.97 °C, nearly as bad as saying the mean.

The pictures show why. Put the orange point at 20 m, and then at 200 m. Near the surface 7.5 m is a good length, since the water at 20 m is quite different from the water at 10 m. Deep down it is nonsense. The kernel thinks that 200 m and 150 m know nothing about each other, and draws one thin layer above the other.

(kern-input-step-2)=
### Step 2: A logarithm, when steps mean less and less

From 10 to 20 m is a long way in this sea, and from 200 to 210 m is nothing. What matters is not how many metres we add, but by how much we *multiply*. So we count how often the depth doubles:

$$
w(\vect{x}) = \left( \frac{t}{\ell_t}, \frac{\log_2(z / 10 \text{ m})}{\ell_z} \right)
$$ (kern-input-eq-log)

10 m is 0, 20 m is 1, 40 m is 2, and 400 m is 5.3. A length of 1.7 now means 1.7 doublings, everywhere.

::::{figure}
:label: fig-kern-input-depth

:::{anywidget} figures/input.mjs
:css: figures/start.css

{
  "figure": "depth",
  "alt": "Four pictures. With the depth in doublings the blob has the same shape at each depth. The matrix has six blocks with stripes beside the diagonal, because neighbouring depths are alike. The function drawn from it is as smooth at 400 metres as at 10"
}
:::

Switch between metres and doublings. In doublings the shape is the same at all depths.
::::

The matrix gets its side stripes back: each depth now helps its neighbours. **The error at the hidden depths falls from 0.97 to 0.40 °C.** It is the same kernel with the same number of settings. We only wrote the depth in another way.

This has a price, and also a warning. The kernel is no longer {term}`stationary` in metres: it is not only the difference of two depths that counts, but also where they are. This is exactly what we wanted. But it is a decision, and a wrong logarithm hurts as much as a good one helps.

The simple rival knows it as well. Draw a straight line between the readings of the same cruise, and look at the hidden depths: 0.55 °C if you draw it over metres, 0.41 °C if you draw it over doublings.

(kern-input-step-3)=
### Step 3: A circle, when it comes back

For the later cruises, all maps up to now are as bad as the mean (2.25 °C). They have the time on a line, and there 2005 is far from everything.

On [page 2.1](#kern-base-step-4) we took a periodic kernel for this. Now you can see what it is. We bend the year to a circle, and the RBF measures straight through it:

$$
w(\vect{x}) = \left( \frac{\cos 2 \pi t}{\ell_t}, \frac{\sin 2 \pi t}{\ell_t}, \frac{\log_2(z / 10 \text{ m})}{\ell_z} \right)
$$ (kern-input-eq-circle)

Two days at an angle $\theta$ on a circle of radius 1 have the straight distance $2 \sin(\theta/2)$. Put this into the RBF and you get $\exp(-2 \sin^2(\pi (t - t')) / \ell_t^2)$, the periodic kernel. **The periodic kernel is an RBF on a circle.**

::::{figure}
:label: fig-kern-input-circle

:::{anywidget} figures/input.mjs
:css: figures/start.css

{
  "figure": "circle",
  "alt": "Four pictures. With time on a circle the blob comes back each year. The matrix has bright blocks with a fine pattern. The draw repeats every year, and so does the fit"
}
:::

On the line, one summer is alone. On the circle, all summers are one.
::::

The later cruises go from 2.25 to 0.74 °C, and the evidence goes up by 42 nats. You can do this with every kernel and with every column that comes back: the hour of the day, the direction of the wind, the phase of the tide.

Never put such a column into a kernel as it is. For the raw numbers, 23:00 and 01:00 are 22 hours apart, and a wind from 359° has nothing to do with a wind from 1°.

(kern-input-step-4)=
### Step 4: A tilt, when columns work together

Until now the axes stay straight: a day is a day at every depth. But look at the mean year.

::::{figure}
:label: fig-kern-input-sink

:::{anywidget} figures/input.mjs
:css: figures/start.css

{
  "figure": "sink",
  "alt": "On the left the mean year at six depths. At 10 metres it goes up to 22 degrees in August, at 100 metres it stays near 13. On the right each curve is stretched from its coldest to its warmest month. The warmest month is August at 10 metres, October at 20 and 30, November at 50, December at 75 and 100"
}
:::

All 97 cruises. The deeper, the later.
::::

At 10 m the warmest month is August. At 30 m it is October, and at 100 m it is December, when the surface is already cold. The sun heats the top, and only the storms of autumn mix this warmth down. So the August water at 10 m is most like the *autumn* water at 50 m. A kernel with straight axes can't say this: it always thinks that the same day is best.

We let the clock run later at each depth. With a delay of $d$ years for each doubling, the time becomes

$$
t \;\to\; t - d \, \log_2(z / 10 \text{ m})
$$ (kern-input-eq-tilt)

and then it goes onto the circle as before. With the time on a line, delay and lengths together are one matrix in front of the two columns (time, doublings): $w(\vect{x}) = \mat{A} \vect{x}$. A diagonal matrix only gives lengths, as in Step 1. Any other matrix also turns or tilts the axes.

::::{figure}
:label: fig-kern-input-tilt

:::{anywidget} figures/input.mjs
:css: figures/start.css

{
  "figure": "tilt",
  "alt": "Four pictures. The bands of the kernel lean to the right with depth, so the point in August at 14 metres is most alike to later days further down. The draws lean in the same way"
}
:::

Move the delay to zero, and then to the other side.
::::

The readings choose a delay of 28 days for each doubling. **Numbers check.** From 10 to 80 m the depth doubles three times, and this makes 84 days, from the middle of August to the first days of November. In the mean year we see November at 50 m and December at 75 m, so this is about right, and a bit early ✓.

The tilt gains 5 nats, and the errors stay the same (0.40 and 0.73 °C). So here it is a small thing. We keep it because it tells us something: a number for how fast the summer goes down, from 43 cruises, and with the direction that the physics says.

:::{note} A tilt is not whitening
Many recipes first rotate and scale the inputs until they have no correlation. This looks at how the *inputs* are spread. Our tilt is about how the *temperature* changes. The ship visits all depths on the same day, so its inputs have no correlation at all, and the kernel still needs a tilt.
:::

(kern-input-step-5)=
### Step 5: The globe

The last map is for places on the Earth. Longitude and latitude look like two normal columns, but they have two problems. At 180° the longitude jumps to −180°. And one degree of longitude is 111 km at the equator, 23 km on Svalbard, and nothing at the pole.

The way out is again a better map. We put each place where it really is, as a point in 3-D on a ball of radius $R$ = 6371 km:

$$
w(\text{lon}, \text{lat}) = R \left( \cos \text{lat} \cos \text{lon}, \; \cos \text{lat} \sin \text{lon}, \; \sin \text{lat} \right)
$$ (kern-input-eq-globe)

The kernel now measures the straight way *through* the Earth. For places closer than 2,000 km, this is less than half a percent shorter than the way over the ground.

::::{figure}
:label: fig-kern-input-globe

:::{anywidget} figures/input.mjs
:css: figures/start.css

{
  "figure": "globe",
  "alt": "Two maps of the world with the similarity to Suva in Fiji. With degrees the blob is cut at the right edge of the map. With points in 3-D it goes on at the left edge"
}
:::

Take Longyearbyen, and look at the shape on the right. On this flat map, a circle near the pole becomes a wide band.
::::

From Suva in Fiji to Apia in Samoa it is 1,200 km. With degrees their similarity is 0.00, and with points in 3-D it is 0.85.

You may ask why we don't put the way over the ground into the RBF, which would be more natural. This is a trap. It is not a map of the input, but another distance, and the result is not always a valid kernel. [Page 3.1](#kern-valid) shows this, and [chapter 13](#kern-ch13) is about kernels for the globe.

(kern-input-code)=
### All maps in code

:::{dropdown} Code: five maps for one RBF

```python
import gaussx_linalg
import jax
import jax.numpy as jnp
import kernellib as kl
import lineax as lx

jax.config.update("jax_enable_x64", True)

doublings = lambda z: jnp.log2(z / 10)


def on_circle(t):
    return jnp.array([jnp.cos(2 * jnp.pi * t), jnp.sin(2 * jnp.pi * t)])


# a map takes one input (time in years, depth in m) and gives the new one
maps = {
    "one": lambda x: jnp.array([x[0] * 365.2422, x[1]]) / 61,
    "columns": lambda x: jnp.array([x[0] / 0.21, x[1] / 7.5]),
    "log": lambda x: jnp.array([x[0] / 0.23, doublings(x[1]) / 1.7]),
    "circle": lambda x: jnp.array([*on_circle(x[0]) / 1.6, doublings(x[1]) / 1.6]),
    "tilt": lambda x: jnp.array(
        [*on_circle(x[0] - 0.076 * doublings(x[1])) / 1.9, doublings(x[1]) / 2.0]
    ),
}
sizes = {"one": 3.0, "columns": 2.1, "log": 2.8, "circle": 3.0, "tilt": 3.6}  # °C
noises = {"one": 0.96, "columns": 0.63, "log": 0.66, "circle": 0.75, "tilt": 0.74}

X, middle = jnp.asarray(x), y.mean()
rms = lambda v: float(jnp.sqrt((v**2).mean()))


def fit(k, noise):
    """The evidence, and the errors at the hidden depths and for the later cruises."""
    K = kl.to_operator(k, X, noise=noise**2)
    alpha = gaussx_linalg.solve(K, y - middle)
    evidence = -0.5 * (y - middle) @ alpha - 0.5 * gaussx_linalg.logdet(K)
    evidence -= 0.5 * len(y) * jnp.log(2 * jnp.pi)
    guess = lambda new: middle + k(jnp.asarray(new), X) @ alpha
    return (
        float(evidence),
        rms(guess(x_between) - y_between),
        rms(guess(x_later) - y_later),
    )


for name, w in maps.items():
    k = kl.Warped(sizes[name] ** 2 * kl.RBF(), w)
    print(name, *(round(v, 2) for v in fit(k, noises[name])))
# one     -483.97 0.91 2.22
# columns -397.79 0.97 2.24
# log     -377.76 0.40 2.25
# circle  -335.91 0.39 0.74
# tilt    -330.69 0.40 0.73
```
:::

:::{dropdown} Code: the same with kernellib's own maps

You don't have to write the common maps yourself. And if you use these, kernellib knows more about the result, for example that it is still stationary.

```python
columns = kl.Warped(sizes["columns"] ** 2 * kl.RBF(), maps["columns"])
same = lambda a, b: bool(jnp.allclose(a(X, X), b(X, X)))

# a length for each column: `stretch`, or a list of lengths in the kernel
unit = 2.1**2 * kl.RBF()
print(same(columns, unit.stretch(jnp.array([0.21, 7.5]))))  # True
print(same(columns, 2.1**2 * kl.RBF(lengthscale=jnp.array([0.21, 7.5]))))  # True

# or one kernel for each column, and their product
days = kl.ActiveDims(kl.RBF(lengthscale=0.21), dims=(0,))
metres = kl.ActiveDims(kl.RBF(lengthscale=7.5), dims=(1,))
print(same(columns, 2.1**2 * (days * metres)))  # True

# a circle: `Periodised` works for every kernel, `Periodic` is the one of the RBF
year = kl.Periodised(kl.RBF(lengthscale=1.6), period=1.0)
print(
    same(kl.ActiveDims(year, (0,)), kl.ActiveDims(kl.Periodic(1.6, period=1.0), (0,)))
)
# True

# a matrix: here a delay of 0.076 years for each doubling, on inputs (time, doublings)
A = jnp.array([[1.0, -0.076], [0.0, 1.0]]) / jnp.array([[0.23], [1.7]])
tilted = kl.LinearTransform(kl.RBF(), A)
print(tilted.is_stationary, columns.is_stationary)  # True False

# the globe: Suva and Apia, longitude and latitude in degrees
suva, apia = jnp.array([[178.4, -18.1]]), jnp.array([[-171.8, -13.8]])
ball = kl.Chordal(kl.RBF(lengthscale=2000 / 6371))
print(float(ball(suva, apia)[0, 0]))  # 0.85
```
:::

(kern-input-solved)=
### Running example: Five maps, and one thing that no map can do

| Map in front of the RBF | Evidence, nats | Hidden depths | Later cruises |
|:--|--:|--:|--:|
| one length for days and metres | −484 | 0.91 °C | 2.22 °C |
| a length for each column | −398 | 0.97 | 2.24 |
| … depth in doublings | −378 | **0.40** | 2.25 |
| … and time on a circle | −336 | **0.39** | **0.74** |
| … and a delay of 28 days for each doubling | −331 | **0.40** | **0.73** |
| … and an amplitude that fades with depth | **−97** | **0.38** | **0.73** |
| *straight line over doublings, two waves a year for each depth* |  | 0.41 | 0.74 |

**Each map repairs exactly one thing.** The logarithm repairs the depth and doesn't help the future. The circle repairs the future and doesn't help the depth. This is how you should choose a map: find out in which direction the kernel is wrong, and repair this direction.

**The simple rivals are as good.** They are in the last row. They need the same knowledge, that depth counts in doublings and that the year comes back. The kernel has it in one place, and it can answer both questions, and also for the depths between and the years after at the same time (0.56 °C).

**The amplitude is worth more than all maps.** Over all cruises, the temperature at 10 m moves by 3.5 °C (one standard deviation), and at 400 m by 0.1 °C. The RBF has one size and one noise for both. This is no question of near and far, so no map can say it. We take the amplitude of [the last page](#kern-combine-step-3), $a(z) = e^{-0.7 \log_2(z / 10 \text{ m})}$, so that the size halves with each doubling of the depth, for the kernel and for its noise. The errors stay the same, because they come from the top 50 m. But the evidence goes up by 234 nats, because the error bars at depth now have a useful size. From 100 to 400 m, the 90 % band was ± 1.3 °C and held every later cruise. Now it is ± 0.2 °C and holds 80 %. This is a bit too narrow, since the deep water warmed and cooled a little over the years, and a season can't know this.

:::{dropdown} Code: a tilt and an amplitude

The weather is a part that no other reading knows. So it stands only on the diagonal, and we give it to the solve as noise.

```python
fade = lambda z: jnp.exp(-0.7 * doublings(z))


def tilt(x):
    late = x[0] - 0.076 * doublings(x[1])
    return jnp.array([*on_circle(late) / 4.5, doublings(x[1]) / 1.7])


deep = kl.Modulated(kl.Warped(20.0**2 * kl.RBF(), tilt), lambda x: fade(x[1]))
K = deep(X, X) + jnp.diag((1.8 * fade(X[:, 1])) ** 2 + 0.05**2)
K = lx.MatrixLinearOperator(K, lx.positive_semidefinite_tag)
alpha = gaussx_linalg.solve(K, y - middle)
evidence = -0.5 * (y - middle) @ alpha - 0.5 * gaussx_linalg.logdet(K)
print(evidence - 0.5 * len(y) * jnp.log(2 * jnp.pi))  # -97.0
for new, truth in ((x_between, y_between), (x_later, y_later)):
    print(rms(middle + deep(jnp.asarray(new), X) @ alpha - truth))  # 0.38, 0.73
```
:::

(kern-input-cost)=
## What it costs

A map runs once for each input, so it costs $N$ operations, next to $N^2$ for the matrix and $N^3 / 3$ for the solve. It is free.

It can also cost you a shortcut. Some fast methods need a grid with equal steps and a stationary kernel, for example the [FFT](https://jejjohnson.github.io/pyrox/gp-fft/). A matrix in front of the inputs keeps the kernel stationary. The logarithm doesn't in metres, but it does if you put the grid itself in doublings.

(kern-input-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#kern-input-a1), near means alike | the size changes from place to place | error bars that are too wide in the quiet part | an [amplitude](#kern-combine-step-3) |
| [A1](#kern-input-a1), one map for all | some places need short lengths, and you don't know where | the noise or the length jumps when you leave out a region | learn the map [@sampson1992] |
| [A2](#kern-input-a2), few settings | the map has as many settings as readings | a perfect fit, and bad hidden readings | a simpler map |

(kern-input-which)=
## Which map to use

| Your column | The map | In kernellib | What it keeps |
|:--|:--|:--|:--|
| has its own unit | divide by a length | `RBF(lengthscale=[…])`, `stretch` | stationary |
| doesn't matter for this part | leave it out | `ActiveDims(kernel, dims)` | stationary |
| depth, rain, wavelength: always positive, over several sizes | logarithm | `Warped(kernel, w)` | stationary in doublings |
| hour, month, wind direction | circle | `Periodised(kernel, period)` | stationary, and it repeats |
| works together with another one: delay, drift, slope | matrix | `LinearTransform(kernel, A)` | stationary |
| longitude and latitude | point in 3-D | `Chordal(kernel)` | the same after each rotation of the globe |

Start with a length for each column, always. For the others, ask yourself for each column: is a step of the same size the same everywhere? And does it come back?

(kern-input-chapter)=
## The rest of the chapter

We changed the output of a kernel on [the last page](#kern-combine), and its input here. Both start from a kernel that somebody gave us. [The next page](#kern-basis) starts from nothing: from a list of features, for example some waves or some bumps. We ask which kernel they make, and which list we need for the kernel that we want.

(kern-input-reference)=
## Words and symbols

{term}`Stationary` and {term}`periodic kernel` are explained on [page 2.1](#kern-base-reference), and {term}`amplitude` and {term}`evidence` on [page 2.2](#kern-combine-reference). New here are:

:::{glossary}
ARD
: Automatic relevance determination. A kernel with its own length for each column. A column with a very large length doesn't matter any more, and this gave it the name.

Input warping
: To put a function in front of a kernel, so that it compares $w(\vect{x})$ and $w(\vect{x}')$ and not $\vect{x}$ and $\vect{x}'$.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$ | readings that we fit | — | — |
| $\vect{x} = (t, z)$ | time since 2000, and depth | $\mathbb{R}^{2}$ | year, m |
| $w$, $k_w$ | the map, and the kernel after the map | — | —, °C² |
| $\ell$, $\ell_t$, $\ell_z$ | one length, length in time, length in depth | $\mathbb{R}$ | in the unit of the new column |
| $d$ | delay for each doubling of the depth | $\mathbb{R}$ | year |
| $\mat{A}$ | matrix in front of the inputs | $\mathbb{R}^{2 \times 2}$ | — |
| $s$, $a(z)$ | size, amplitude | $\mathbb{R}$ | °C, — |
| $\theta$, $R$ | angle on the circle, radius of the Earth | $\mathbb{R}$ | rad, km |
| $\gvect{\phi}$ | features | $\mathbb{R}^{2} \to \mathbb{R}^{R}$ | °C |
:::

The numbers, the checks and the drawing code are in GeoBench, in [`reports/kern-warm-layer/`](https://github.com/jejjohnson/geobench/tree/main/reports/kern-warm-layer).
