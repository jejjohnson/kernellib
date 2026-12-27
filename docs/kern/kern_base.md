---
title: "2.1 · Base kernels"
subtitle: "Kernel tutorials · build one"
short_title: "2.1 Base kernels"
description: "We fit four years of temperature from a station off Nice with eight base kernels, and look at each one in four pictures: its curve, its matrix, a few functions drawn from it, and the fit. Then six hidden years say what each kernel believed. Most of them know nothing after the last reading, and the periodic one does."
label: "kern-base"
date: "2026-12-27"
keywords: ["kernel", "RBF", "Matérn", "rational quadratic", "periodic kernel", "polynomial kernel", "lengthscale", "smoothness", "variogram", "sea surface temperature", "Mediterranean", "DYFAMED", "kernellib"]
abbreviations:
  RBF: Radial basis function, the kernel that looks like a bell
  DYFAMED: A station in the Ligurian Sea, visited by ships since 1991
  LOO: Leave-one-out, guess each reading from all the others
---

+++ {"part": "abstract"}

There is a small box of base kernels that almost everybody uses: the RBF, the Matérn family, the rational quadratic, the periodic, the linear and the polynomial kernel. They have only a few knobs, and each knob has a meaning. The length says how far a reading reaches, the size how much the function varies, and the smoothness how rough it may be. On this page we put all of them on the same 43 temperatures from a station off Nice. For each kernel we look at the same four pictures. Then we compare with six more years which the kernels have not seen. Between the readings they are nearly equal, but after the last one they are not.

+++

(kern-base-problem)=
## The problem

In [chapter 1](#kern-readings) we used the RBF, because everybody does. But there are other kernels. When you choose one, you say something about your function before you see a single number. So we want to know: **what does each kernel believe, and how can we see it?**

### Running example: Ten years at one place

About 50 km off Nice the sea is 2,300 m deep. Ships have been coming to this place for more than thirty years, about once a month, to lower their instruments. The station is called DYFAMED [@marty2010]. We take the temperature at a depth of 10 m. Since 2007 there are also hourly values from a buoy.

::::{figure}
:label: fig-kern-base-station

:::{anywidget} figures/base.mjs
:css: figures/start.css

{
  "figure": "station",
  "alt": "On the left a map of the Ligurian Sea with Nice, Genoa and Corsica, and the station between Nice and Corsica. On the right the temperature from 1998 to 2016: about 13 degrees each winter and 20 to 25 each summer. The first 43 cruises are filled dots, the 54 later ones are open, and the green line of the buoy follows from 2007"
}
:::

The station and its data, from the OceanSITES archive at NOAA. Point at a cruise.
::::

We fit the 43 cruises from 1998 to 2001 and hide the 54 later ones. This gives two different questions:

1. **Between the readings:** can we guess a cruise from the other 42? This is called {term}`leave-one-out`.
2. **After the last reading:** what comes in the six years from 2002 to 2007?

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Cruises that we fit | $N$ | 43 | — |
| Hidden cruises, 2002 to 2007 |  | 54 | — |
| Days between two cruises, typical and longest |  | 31, 143 | day |
| Mean temperature | $\bar{y}$ | 17.2 | °C |
| Its spread around the mean |  | 3.9 | °C |
| Hours of the buoy, 2007 to 2016 |  | 64,458 | — |

The same station and the same 43 cruises will come back on the other pages of this chapter.

:::{dropdown} Code: download the cruises and the buoy

This reads about 25 MB, without a login. It needs the package `netCDF4`.

```python
import urllib.request

import netCDF4
import numpy as np

SITE = "https://www.ncei.noaa.gov/data/oceans/ndbc/oceansites/DATA/DYFAMED/"


def read(name, *columns):
    """Columns of one file. Values that are flagged as doubtful become NaN."""
    raw = urllib.request.urlopen(SITE + f"OS_DYFAMED_{name}.nc", timeout=600).read()
    with netCDF4.Dataset("memory", memory=raw) as nc:
        get = lambda c: np.ma.filled(nc[c][:].astype(float), np.nan)
        good = lambda c: np.isin(get(f"{c}_QC"), (1, 2))
        return [get("TIME"), *(np.where(good(c), get(c), np.nan) for c in columns)]


# one row per cast: the day, and the mean of the readings between 8 and 12 m
casts = []
for year in range(1998, 2008):
    for day, depth, degrees in zip(*read(f"{year}_TSOF", "PRES", "TEMP")):
        near = (abs(depth - 10) <= 2) & np.isfinite(degrees)
        casts.append((day, degrees[near].mean() if near.any() else np.nan))
day, degrees = np.array(sorted(casts)).T

# casts that are less than three days apart are one cruise
cruise = np.cumsum(np.r_[0, np.diff(day) > 3])
day = np.array([day[cruise == c].mean() for c in range(cruise[-1] + 1)])
degrees = np.array([np.nanmean(degrees[cruise == c]) for c in range(cruise[-1] + 1)])

when = 1950 + day / 365.2422 - 2000  # years since 2000
known = np.isfinite(degrees)
first, later = known & (when < 2), known & (when >= 2)
x, y, x_later, y_later = when[first], degrees[first], when[later], degrees[later]
```
:::

(kern-base-idea)=
## The idea

**ELI5: five people guess the weather of a day.** You have a calendar with a few temperatures in it, and for one day the number is missing.

- The first one looks at the days close by and draws a **soft curve** through them. This is the RBF.
- The second one does the same, but with a **shaky hand**. The curve goes through the same numbers with small jumps in between. This is the Matérn.
- The third one says "some things change in a week and others in a year" and looks at **near and far** at the same time. This is the rational quadratic.
- The fourth one looks at the **same day of last year**. This is the periodic kernel.
- The fifth one takes a ruler and draws a **straight line** through everything. This is the linear kernel.

If only one day is missing between two known ones, then it doesn't matter much whom you ask. But if you ask about a day in five years, then it matters a lot.

:::{prf:algorithm} Read a kernel before you use it
**Input:** a kernel $k$ with its settings, and $N$ readings $(x_n, y_n)$.

1. Plot $k(x_0, x)$ against $x$. How fast does it fall, does it have a kink at $x_0$, does it come back?
2. Plot the matrix $\mat{K}$. Which readings know something about each other?
3. Draw a few functions with covariance $\mat{K}$. Could one of them be yours?
4. Fit the readings, and guess each one from the others.

**Output:** a reason to use the kernel, or not to.
:::

(kern-base-model)=
## The model

All fits on this page are the {term}`Kernel ridge regression` from [page 1.1](#kern-readings-step-1). Only $k$ changes.

$$
f(x) = \bar{y} + \sum_{n=1}^{N} \alpha_n \, k(x, x_n),
\qquad
\left( \mat{K} + \sigma_{\varepsilon}^2 \mat{I} \right) \gvect{\alpha} = \vect{y} - \bar{y}
$$ (kern-base-eq-fit)

:::{prf:assumption} One mean
:label: kern-base-a1
:enumerator: A1

We take out the mean of the 43 readings, 17.2 °C. The kernel only describes what is left.
:::

:::{aside}
**A1 breaks** when the sea gets warmer. Then an old mean is too cold.
:::

:::{prf:assumption} Noise is everything that the curve doesn't follow
:label: kern-base-a2
:enumerator: A2

$\sigma_{\varepsilon}$ is not only the error of the thermometer, which is far below 0.1 °C. It also holds the weather: a storm in the week before the cruise can cool the water by 2 °C.
:::

:::{aside}
**A2 breaks** when two readings are only days apart. Then they saw the same storm.
:::

In the figures below you see the four pictures for each kernel. The sentence under them gives the two errors that we asked for: each cruise guessed from the others, and the later cruises.

(kern-base-step-1)=
### Step 1: Length and size

We start with the {term}`RBF`, because it has only the two knobs which all others have too:

$$
k(x, x') = s^2 \exp\left( -\frac{(x - x')^2}{2 \ell^2} \right)
$$ (kern-base-eq-rbf)

The **{term}`length`** $\ell$ says how far a reading reaches. Two days which are one length apart have a similarity of 0.61, at two lengths it is 0.14, and at three lengths 0.01. So after three lengths a reading knows nothing. You can also see it in the draws. A function from an RBF crosses its mean once in $\pi \ell$ on average. With $\ell$ = 73 days this is every 230 days.

The **{term}`size`** $s$ says how far the function goes away from its mean. Most of the time it stays within $2 s$.

::::{figure}
:label: fig-kern-base-length

:::{anywidget} figures/base.mjs
:css: figures/start.css

{
  "figure": "length",
  "alt": "Four pictures of the RBF kernel with a length of 73 days: a bell around July 2000, a matrix with a band along the diagonal, three soft curves, and a fit which follows the seasons of 1998 to 2001 and goes to the mean in 2002"
}
:::

The four pictures of the RBF, computed in your browser. Move the length and look at all four. Point at the curve to choose another day.
::::

Three things to try:

- **Length down to 7 days.** The band in the matrix becomes a thin line. The fit has a needle at each reading, and between them it falls back to the mean.
- **Length up to 5 years.** Every cruise is like every other one. The fit is one slow curve that misses all seasons.
- **Size and noise both times two.** The draws grow, but the fit stays where it is. In [Eq. %s](#kern-base-eq-fit) only the ratio $\sigma_{\varepsilon} / s$ matters. **The size changes how sure we are, not where the curve goes.**

**Numbers check.** With $\ell$ = 73 days, two cruises that are 31 days apart have a similarity of $\exp(-0.5 \cdot (31 / 73)^2)$ = 0.91, and summer and winter, 183 days apart, have 0.04. So a cruise knows its neighbours well and nothing about the other season ✓.

:::{dropdown} Code: the fit and its two errors

```python
import jax
import jax.numpy as jnp
import kernellib as kl

jax.config.update("jax_enable_x64", True)

X, X_later = jnp.asarray(x)[:, None], jnp.asarray(x_later)[:, None]
N, middle = len(x), y.mean()
rms = lambda v: float(jnp.sqrt((v**2).mean()))


def errors(k, ratio):
    """Leave-one-out error, and the error of the later cruises.

    `ratio` is the noise over the size, squared.
    """
    G = jnp.linalg.inv(k(X, X) + ratio * jnp.eye(N))
    others = (y.sum() - y) / (N - 1)  # the mean without this reading
    left_out = (G @ y - others * G.sum(1)) / jnp.diag(G)

    # today (kernellib)
    fit = kl.KRR(k, regularization=ratio / N).fit(X, y - middle)
    return rms(left_out), rms(middle + fit.predict(X_later) - y_later)


print(errors(kl.RBF(lengthscale=0.2), 0.1))  # 1.48, 3.05
```

We get the leave-one-out errors from one inverse, without fitting 43 times. Page 5.3 will show why this works.
:::

(kern-base-step-2)=
### Step 2: Smoothness

The RBF is extremely smooth. You can differentiate its draws as often as you want. The {term}`Matérn` family has one more knob for this, $\nu$. With $r = |x - x'| / \ell$:

$$
\begin{aligned}
\nu = \tfrac{1}{2}: \quad & k = s^2 \, e^{-r} \\
\nu = \tfrac{3}{2}: \quad & k = s^2 \left( 1 + \sqrt{3} \, r \right) e^{-\sqrt{3} \, r} \\
\nu = \tfrac{5}{2}: \quad & k = s^2 \left( 1 + \sqrt{5} \, r + \tfrac{5}{3} r^2 \right) e^{-\sqrt{5} \, r} \\
\nu \to \infty: \quad & k = s^2 \, e^{-r^2 / 2}
\end{aligned}
$$ (kern-base-eq-matern)

**You read the smoothness at the top of the curve.** The Matérn 1/2 has a kink there. This means that two days which are very close are already a bit different, so its draws are jagged and have no slope anywhere. With $\nu$ = 3/2 the draws have a slope, with 5/2 also a curvature, and the RBF has everything.

::::{figure}
:label: fig-kern-base-smooth

:::{anywidget} figures/base.mjs
:css: figures/start.css

{
  "figure": "smooth",
  "alt": "Four pictures of the Matérn 1/2: a curve with a sharp peak, a band along the diagonal, three jagged curves, and a fit with corners at the readings. The buttons switch to Matérn 3/2, 5/2 and the RBF, which get smoother"
}
:::

The same length and noise for all four. Watch the top of the first curve and the draws.
::::

With these settings the errors between the cruises are 1.73, 1.63, 1.60 and 1.48 °C, from rough to smooth. So the sea is smooth? Let us ask the sea itself. The buoy measures every hour. First we take out the season. Then we take all pairs of hours with a certain lag between them, and compute half of the mean squared change. This is called the {term}`variogram`. For a stationary kernel it is

$$
\gamma(\tau) = \tfrac{1}{2} \, \mathbb{E}\left[ (f(x + \tau) - f(x))^2 \right] = k(0) - k(\tau)
$$ (kern-base-eq-variogram)

So it is the kernel upside down, and it zooms into the top of the curve. For a Matérn 1/2 and short lags it grows like $\tau$. For every kernel whose draws have a slope, it grows like $\tau^2$: twice the lag, four times the squared change.

::::{figure}
:label: fig-kern-base-rough

:::{anywidget} figures/base.mjs
:css: figures/start.css

{
  "figure": "rough",
  "alt": "On the left a year of hourly temperatures, which are jagged at every zoom. On the right half the mean squared change against the lag, both on log scales. From one day to one month the dots follow the curve of a Matérn 1/2 with a length of 9 days, and not the steep line of a smooth kernel"
}
:::

Go from a year to ten days: it looks rough at every zoom. At lags below one day the dots lie above the blue curve, because the sun warms the surface every day.
::::

**The sea is rough.** From a day to a week the squared change grows like $\tau^{0.89}$, which means $\nu \approx$ 0.45. A Matérn 1/2 with a length of 9 days fits nicely from one day to one month. There is a famous reason for this. The wind and the sun push the surface at random every day, and the water slowly forgets. Hasselmann's climate model says exactly this [@frankignoul1977], and the result is the Matérn 1/2, which is also called Ornstein–Uhlenbeck process.

But why was the RBF better between the cruises? The ship comes once a month, and the sea forgets its weather in 9 days. So the ship can never see how rough the weather is. For the ship the weather is just noise, and what is left is the season, which is smooth. **A kernel describes your function at the distance of your readings. It isn't a law of nature.**

:::{dropdown} Code: four smoothnesses and the variogram

```python
for k in (
    kl.Matern(lengthscale=0.2, nu=0.5),  # 1.73, 3.13
    kl.Matern(lengthscale=0.2, nu=1.5),  # 1.63, 3.08
    kl.Matern(lengthscale=0.2, nu=2.5),  # 1.60, 3.07
    kl.RBF(lengthscale=0.2),  # 1.48, 3.05
):
    print(errors(k, 0.1))

# the buoy, hour by hour
time, surface = (
    np.concatenate(v)
    for v in zip(*(read(f"{year}_R", "TEMP") for year in range(2007, 2017)))
)
surface = surface.reshape(len(time), -1)[:, 0]
good = np.isfinite(surface) & (surface > 11) & (surface < 31)
hour, where = np.unique(np.round(24 * time[good]).astype(int), return_index=True)
surface = surface[good][where]

# an hour that is 2 °C off the median around it is a fault of the sensor
around = np.lib.stride_tricks.sliding_window_view(np.pad(surface, 6, mode="edge"), 13)
fine = abs(surface - np.median(around, axis=1)) <= 2
hour, surface = hour[fine], surface[fine]

# take out a trend and three waves a year
year = hour / 24 / 365.2422
waves = [f(2 * np.pi * j * year) for j in (1, 2, 3) for f in (np.cos, np.sin)]
A = np.column_stack([np.ones(len(year)), year - year.mean(), *waves])
rest = surface - A @ np.linalg.lstsq(A, surface, rcond=None)[0]

row = np.full(hour[-1] - hour[0] + 1, np.nan)
row[hour - hour[0]] = rest
variogram = lambda lag: np.nanmean((row[lag:] - row[:-lag]) ** 2) / 2
print(np.log(variogram(168) / variogram(24)) / np.log(7) / 2)  # ν = 0.45
```
:::

(kern-base-step-3)=
### Step 3: Many lengths at once

One length may not be enough. A front passes in two days, and a warm summer stays for months. The {term}`rational quadratic` has both:

$$
k(x, x') = s^2 \left( 1 + \frac{(x - x')^2}{2 \alpha \ell^2} \right)^{-\alpha}
$$ (kern-base-eq-rq)

This is a mean over many RBFs with different lengths. The knob $\alpha$ says how different they are. For a large $\alpha$ they are all equal, and we are back at the RBF. For a small $\alpha$ the curve has a narrow top and a long, slow tail.

::::{figure}
:label: fig-kern-base-lengths

:::{anywidget} figures/base.mjs
:css: figures/start.css

{
  "figure": "lengths",
  "alt": "Four pictures of the rational quadratic with alpha 3 and a length of 116 days. Its curve falls more slowly than the dashed RBF of the same length. The draws and the fit look like those of the RBF"
}
:::

Go down with $\alpha$, and watch the tail of the curve and the shape of the draws.
::::

Here it doesn't help. The best we find is $\alpha$ = 3, and the error between the cruises is 1.48 °C, the same as the RBF. **One more knob is only useful if the data can say something about it**, and 43 readings in four years can't.

**Numbers check.** At one length and $\alpha$ = 3 we get $(1 + 1/6)^{-3}$ = 0.63, and the RBF has 0.61. At three lengths we get $(1 + 9/6)^{-3}$ = 0.064 against 0.011. So the difference is all in the tail ✓.

:::{dropdown} Code: a mean of RBFs

```python
print(errors(kl.RationalQuadratic(lengthscale=0.3, alpha=3.0), 0.03))  # 1.48, 3.14

# by hand: RBFs whose inverse squared lengths come from a gamma distribution
inverse = np.random.default_rng(0).gamma(3, 1 / 3, 200_000)
r = np.linspace(0, 3, 7)
mixed = np.exp(-0.5 * inverse[:, None] * r**2).mean(0)
rq = kl.RationalQuadratic(alpha=3.0)(jnp.zeros((1, 1)), jnp.asarray(r)[:, None])[0]
assert abs(mixed - rq).max() < 5e-3
```
:::

(kern-base-step-4)=
### Step 4: What comes back

All kernels until now say: far apart means unrelated. But this July is like the last July. The {term}`periodic kernel` takes the calendar, bends it to a circle, and uses an RBF on this circle. With the period $p$ of one year:

$$
k(x, x') = s^2 \exp\left( -\frac{2 \sin^2\left( \pi (x - x') / p \right)}{\ell^2} \right)
$$ (kern-base-eq-periodic)

Now the length has no unit, because it is a distance on a circle of radius one. For short distances you can translate it: $\ell$ = 0.5 is like an RBF with $p \, \ell / 2 \pi$ = 29 days.

::::{figure}
:label: fig-kern-base-again

:::{anywidget} figures/base.mjs
:css: figures/start.css

{
  "figure": "again",
  "alt": "Four pictures of the periodic kernel: a bell at every July, a matrix with many parallel bands, three curves that repeat exactly each year, and a fit that goes on through the hidden cruises until 2007"
}
:::

Each band in the matrix is one more year. Now the first cruise knows something about the last one.
::::

This helps twice. **Between the cruises** the error falls from 1.48 to 1.17 °C, because each July now has four Julys to learn from. **After the last cruise** the error is 1.20 °C over all six years, where the RBF had 3.05.

There is a price. Look at the draws: each year is an exact copy of the one before. This kernel can't believe in a warm summer. All that makes one year different from the next one goes into the noise.

:::{dropdown} Code: an RBF on a circle

```python
periodic = kl.Periodic(lengthscale=0.5, period=1.0)
print(errors(periodic, 0.1))  # 1.17, 1.20

circle = lambda t: jnp.concatenate([jnp.cos(2 * np.pi * t), jnp.sin(2 * np.pi * t)], 1)
on_circle = kl.RBF(lengthscale=0.5)(circle(X), circle(X))
assert abs(on_circle - periodic(X, X)).max() < 1e-12
```
:::

(kern-base-step-5)=
### Step 5: What keeps going

The last two are different. The {term}`linear kernel` and the {term}`polynomial kernel` don't look at a distance at all, but at a product:

$$
k(x, x') = s^2 \left( 1 + \frac{x \, x'}{\ell^2} \right)
\qquad \text{and} \qquad
k(x, x') = s^2 \left( 1 + \frac{x \, x'}{\ell^2} \right)^{d}
$$ (kern-base-eq-linear)

Their draws are straight lines, or polynomials of degree $d$. So this is nothing new: a ridge fit with the linear kernel is a straight line with a penalty on its slope.

::::{figure}
:label: fig-kern-base-grow

:::{anywidget} figures/base.mjs
:css: figures/start.css

{
  "figure": "grow",
  "alt": "Four pictures of the linear kernel: a straight line, a smooth matrix without a band, three straight lines, and a nearly flat line through the cruises. With the polynomial of degree 3 the fit leaves the picture after 2003"
}
:::

Point at the first curve and move the day. For all other kernels the curve moves along. Here it turns.
::::

Two things are special here.

- **They have an origin.** For the other kernels only the distance between two days counts. We call them {term}`stationary`. Here we also had to choose a zero, the year 2000. Around it the function is known best, and away from it the size grows without end.
- **They never forget.** A reading from 1998 has a say in 2007, and not a small one. Choose the polynomial in the figure. Between the cruises it is about as good as a line, but in the later years it is off by 69 °C.

Is there a trend in the four years? Leave-one-out says no. The best linear and the best cubic fit that we found are both the flat one, which is just the mean. We need the season first, and then the trend on top of it. This is [the next page](#kern-combine).

:::{dropdown} Code: straight lines and polynomials

```python
ell = 2.0  # years
line = kl.Linear(variance=1 / ell**2, bias=1.0)
cubic = kl.Polynomial(variance=1 / ell**6, bias=ell**2, degree=3)
print(errors(line, 0.1), errors(cubic, 0.1))  # (4.04, 3.49), (4.16, 69)

# by hand: a ridge fit with the features 1 and x / ell
phi = jnp.concatenate([jnp.ones((N, 1)), X / ell], 1)
assert abs(phi @ phi.T - line(X, X)).max() < 1e-12
```
:::

(kern-base-solved)=
### Running example: Six years later

In the steps we moved the sliders by hand. Now each kernel gets its best settings. We try 15 lengths and 11 ratios of noise to size, and take the pair with the smallest leave-one-out error. The hidden years have no say in this.

::::{figure}
:label: fig-kern-base-forecast

:::{anywidget} figures/base.mjs
:css: figures/start.css

{
  "figure": "forecast",
  "alt": "The fit of a chosen kernel through the cruises of 1998 to 2001 and into the hidden years. Below, two bars per kernel. Between the cruises the RBF, the Matérns and the rational quadratic have errors of about 1.5 degrees, the periodic 1.17. In the later years the periodic has 1.20 and two waves a year 1.05. All others have 3 to 4.5"
}
:::

Choose a kernel. The black bar is the error between the cruises, and the orange one the error of the later years.
::::

| Kernel | Its length | Each cruise from the others | Later cruises |
|:--|--:|--:|--:|
| RBF | 73 days | 1.48 °C | 3.05 °C |
| Matérn 5/2 | 0.7 years | 1.49 | 4.47 |
| Matérn 3/2 | 183 days | 1.52 | 3.25 |
| Matérn 1/2 | 3 years | 1.61 | 3.35 |
| Rational quadratic | 110 days | 1.48 | 3.14 |
| **Periodic** | 0.5 | **1.17** | **1.20** |
| Linear, cubic | — | 3.97 | 3.18 |
| Only the mean | — | 3.97 | 3.18 |
| Two waves a year, plain least squares | — | 1.25 | 1.05 |

**Between the readings nearly every kernel is fine.** From the RBF to the Matérn 3/2 there are only 0.04 °C. If you only fill gaps, don't lose a week over this choice.

**After the last reading a kernel only has its beliefs.** The RBF, the Matérns and the rational quadratic fall back to the mean after a while, and then they are as good as the mean. On the way there some do worse. The Matérn 5/2 has a long length and a size of 20 °C, and so it swings far out in 2002. The leave-one-out error can't warn us, because it never asks about the future.

**A simple model wins.** A mean and two waves a year, five numbers in plain least squares, give 1.05 °C in the later years. The periodic kernel can bend more, and here this didn't pay. In the figure of [Step 4](#kern-base-step-4) you can make its length long. Then it becomes stiff, nearly a single wave, and the later error falls to 0.91 °C.

**And 1 °C is about the floor.** The buoy says that the temperature at the surface is typically 1.2 °C away from its season. This is the weather. Nobody can know in 2001 how windy a week in 2006 will be.

(kern-base-cost)=
## What it costs

The kernel is the cheap part. All eight need $N^2$ numbers for the matrix, here 1,849, and the solve needs $N^3 / 3$ operations, whatever the kernel. But some have a shortcut:

| Kernel | Shortcut | Work for $N$ readings |
|:--|:--|:--|
| Linear, polynomial of degree $d$ | $d + 1$ features | $N (d + 1)^2$ |
| Periodic | a few waves of the period as features ([chapter 2](#kern-ch2)) | $N$ times a small number |
| Matérn in time | a chain with 1, 2 or 3 numbers for each reading ([page 6.1](https://jejjohnson.github.io/pyrox/gp-stream/)) | $N$ times a small number |
| RBF, rational quadratic | approximate ones only ([Part V](#kern-part-5)) | — |

(kern-base-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#kern-base-a1), one mean | the sea gets warmer | errors with the same sign in the last years | [add a trend](#kern-combine-step-1) |
| [A2](#kern-base-a2), noise is independent | readings are closer than 9 days | an error bar that is too small | [a second, short kernel](#kern-combine-step-1) for the weather |
| Smooth enough | the RBF on a rough function with dense readings | waves between the readings, a matrix that can't be solved | Matérn 3/2 or 1/2 |
| The same everywhere | summer varies more than winter | too sure in summer, not sure enough in winter | [an amplitude that changes](#kern-combine-step-3) |
| It comes back exactly | a warm summer | errors that stay for weeks | [multiply](#kern-combine-step-2) the periodic kernel with a slow one |

(kern-base-which)=
## Which one to use

| You believe | Kernel | In kernellib |
|:--|:--|:--|
| Smooth, and I only fill gaps | RBF or Matérn 5/2 | `RBF`, `Matern(nu=2.5)` |
| It has a slope, but is not that smooth | Matérn 3/2 | `Matern(nu=1.5)` |
| Random pushes and slow forgetting | Matérn 1/2 | `Matern(nu=0.5)` |
| Short and long changes together, and I have many readings | rational quadratic | `RationalQuadratic` |
| It comes back after a known period | periodic | `Periodic` |
| It goes on in the same direction | linear, and rarely a polynomial | `Linear`, `Polynomial` |

When you don't know, take a Matérn 3/2 or 5/2, make a plot of a few draws, and ask yourself if one of them could be your data. If you have dense readings, compute the variogram first. It is ten lines of code and tells you the smoothness and the length.

(kern-base-chapter)=
## The rest of the chapter

No base kernel is right for this station. The sea has a season, *and* weather that forgets in 9 days, *and* maybe a slow warming. [The next page](#kern-combine) puts these together with a plus and a times. After this come new inputs, features, spectra and several outputs, always with the same station.

(kern-base-reference)=
## Words and symbols

{term}`Kernel ridge regression` and {term}`RBF` are explained on [the first page](#kern-readings-reference). New here are:

:::{glossary}
Length
: How far a reading reaches. Called lengthscale in the code, $\ell$ in the equations.

Size
: How far the function goes from its mean. Its square is the variance in the code.

Matérn
: A family of kernels with a knob $\nu$ for the smoothness. Its draws can be differentiated once for $\nu$ = 3/2, twice for 5/2, and not at all for 1/2.

Rational quadratic
: A mean of RBFs with many lengths.

Periodic kernel
: An RBF on a circle. Its functions repeat exactly.

Linear kernel
: The product of two inputs. Its functions are straight lines.

Polynomial kernel
: A power of the linear kernel. Its functions are polynomials.

Stationary
: Only the distance between two inputs counts, not where they are.

Variogram
: Half of the mean squared difference between two readings, as a function of their distance. A stationary kernel upside down.

Leave-one-out
: Guess each reading from all others, and look at the errors.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$ | cruises that we fit | — | — |
| $x_n$, $y_n$, $\bar{y}$ | time of a cruise since 2000, its temperature, the mean | $\mathbb{R}$ | year, °C, °C |
| $k$, $\mat{K}$ | kernel, and its values between the cruises | —, $\mathbb{R}^{N \times N}$ | °C² |
| $\ell$, $s$, $\sigma_{\varepsilon}$ | length, size, noise | $\mathbb{R}$ | year, °C, °C |
| $r$ | distance in lengths | $\mathbb{R}$ | — |
| $\nu$, $\alpha$, $p$, $d$ | smoothness, spread of the lengths, period, degree | $\mathbb{R}$ | —, —, year, — |
| $\gvect{\alpha}$ | weights of the fit | $\mathbb{R}^{N}$ | 1/°C |
| $f$ | the fitted curve | $\mathbb{R} \to \mathbb{R}$ | °C |
| $\tau$, $\gamma$ | lag, variogram | $\mathbb{R}$, $\mathbb{R} \to \mathbb{R}$ | hour, °C² |
:::

The numbers, the checks and the drawing code are in GeoBench, in [`reports/kern-ligurian-sea/`](https://github.com/jejjohnson/geobench/tree/main/reports/kern-ligurian-sea).
