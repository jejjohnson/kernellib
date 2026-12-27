---
title: "2.5 · Work on the spectrum"
subtitle: "Kernel tutorials · build one"
short_title: "2.5 Work on the spectrum"
description: "Every stationary kernel is a mix of waves. We put weight on frequencies, with a spike, a bump or a long tail, and see which kernel comes out. Then we read the weights from the spectrum of an hourly buoy off Nice, and fill a gap of a day and a half."
label: "kern-spectrum"
date: "2026-12-27"
keywords: ["kernel", "spectrum", "spectral density", "Bochner", "spectral mixture", "sparse spectrum", "random Fourier features", "harmonizable", "diurnal cycle", "sea surface temperature", "Mediterranean", "DYFAMED", "kernellib"]
abbreviations:
  RBF: Radial basis function, the kernel that looks like a bell
  DYFAMED: A station in the Ligurian Sea, visited by ships since 1991
  UTC: Coordinated universal time
---

+++ {"part": "abstract"}

In this tutorial we build a kernel from frequencies. We say how much weight each frequency gets, and the kernel follows. One spike gives a cosine, a bump at zero gives an RBF, a bump somewhere else gives a wave that slowly forgets, and a long tail gives a rough Matérn. The nice thing is that we can measure these weights: they are the spectrum of the data. The buoy off Nice shows a long tail and a sharp peak at one day, so we build exactly this kernel. When the buoy is silent for a day and a half, it fills the gap with an error of 0.36 °C, where an RBF has 0.68 °C.

+++

(kern-spectrum-problem)=
## The problem

On [the last page](#kern-basis-step-3) we made an RBF from sines. Each sine needed a weight, and we took it from a formula, the {term}`spectral density`. Now we turn this around. If you work with the ocean, you have probably looked at a hundred spectra: a red background, a peak for the tide, another one for the day. You know what they mean. **Can we draw a spectrum and get the kernel that belongs to it?**

### Running example: A buoy that goes silent

At our station off Nice there is a buoy that measures the temperature of the sea surface every hour [@marty2010]. In summer the sun warms the upper metres during the day, and at night they cool again. Buoys often fail for some time, because of the battery, the satellite link, or a ship. Say that the buoy is silent for a day and a half. What was the temperature in these 36 hours?

We cut the summers into windows of ten days. We learn on the summers of 2008 to 2012 and test on those of 2013 to 2015. The buoy has no good window in 2010, so we learn on four summers. In each test window we hide the 36 hours in the middle.

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Hours in a window | $N$ | 240 | — |
| Windows to learn from, 2008 to 2012 |  | 32 | — |
| Windows to test, 2013 to 2015 |  | 23 | — |
| Hidden hours in a window |  | 36 | — |

A straight line from the last hours before the gap to the first hours after it is wrong by 0.45 °C. It knows nothing about the day. If we add the mean daily cycle of the other 8.5 days, the error is 0.39 °C. This is our simple rival.

:::{dropdown} Code: download the buoy and cut the windows

It reads about 13 MB and needs the package `netCDF4`.

```python
import urllib.request

import netCDF4
import numpy as np

SITE = "https://www.ncei.noaa.gov/data/oceans/ndbc/oceansites/DATA/DYFAMED/"

# the buoy, hour by hour
time, surface = [], []
for year in range(2007, 2017):
    link = SITE + f"OS_DYFAMED_{year}_R.nc"
    raw = urllib.request.urlopen(link, timeout=600).read()
    with netCDF4.Dataset("memory", memory=raw) as nc:
        get = lambda c: np.ma.filled(nc[c][:].astype(float), np.nan)
        day = get("TIME")
        value = np.where(np.isin(get("TEMP_QC"), (1, 2)), get("TEMP"), np.nan)
    time.append(day)
    surface.append(value.reshape(len(day), -1)[:, 0])
time, surface = np.concatenate(time), np.concatenate(surface)
good = np.isfinite(surface) & (surface > 11) & (surface < 31)
hour, where = np.unique(np.round(24 * time[good]).astype(int), return_index=True)
surface = surface[good][where]

# an hour that is 2 °C off the median around it is a fault of the sensor
around = np.lib.stride_tricks.sliding_window_view(np.pad(surface, 6, mode="edge"), 13)
fine = abs(surface - np.median(around, axis=1)) <= 2
row = np.full(hour[-1] - hour[0] + 1, np.nan)
row[hour[fine] - hour[0]] = surface[fine]
hour = np.arange(len(row)) + hour[0]  # hours since 1950
year = 1950 + hour / 24 / 365.2422


def windows(years, long=240, step=240):
    """Pieces of the summers that start at midnight and miss at most 2 %."""
    out = []
    for y in years:
        inside = np.flatnonzero((year >= y + 0.42) & (year < y + 0.72))
        if len(inside) == 0:
            continue
        first = inside[0] + (-hour[inside[0]]) % 24
        cuts = [row[a : a + long] for a in range(first, inside[-1] - long + 2, step)]
        out += [w for w in cuts if np.isfinite(w).mean() >= 0.98]
    return out


learn, test = windows(range(2008, 2013)), windows(range(2013, 2016))
print(len(learn), len(test))  # 32 23
```
:::

(kern-spectrum-idea)=
## The idea

**ELI5: a recipe for a sound.** A synthesizer has one slider for each tone. Push up only one slider, and you hear a pure tone that goes on forever. Push up a few that are close to each other, and you hear a tone that swells and fades. Push up all the low ones, and you hear a deep rumble. Push all of them up, and it is noise. The sliders don't say *when* a tone starts. They only say how loud each tone is.

The sliders are the spectrum. The kernel is what all the sounds of one setting have in common.

In formulas: take a weight $S(f) \ge 0$ for each frequency $f$. The kernel is the sum of all cosines with these weights:

$$
k(x, x') = \int_{-\infty}^{\infty} S(f) \, \cos\left( 2 \pi f \, (x - x') \right) \mathrm{d}f
$$ (kern-spectrum-eq-bochner)

Bochner's theorem says that this goes both ways [@rahimi2007rff]. Every stationary and continuous kernel has such weights, and every choice of weights gives a valid kernel, as long as none of them is negative and their sum is finite. **So to invent a stationary kernel, you only have to draw a curve that is never below zero.**

:::{prf:algorithm} A kernel from a spectrum
**Input:** data on a line, or your knowledge about the frequencies.

1. Compute the spectrum of the data and look at it: peaks, background, tail.
2. Take one part for each thing that you see: a spike ([Step 1](#kern-spectrum-step-1)), a bump ([Step 2](#kern-spectrum-step-2)) or a long tail ([Step 3](#kern-spectrum-step-3)). Add the parts.
3. Learn the sizes and widths with the {term}`evidence`.
4. If you need features and not a kernel, draw random frequencies from the weights ([Step 4](#kern-spectrum-step-4)).

**Output:** a stationary kernel.
:::

(kern-spectrum-model)=
## The model

:::{prf:assumption} Only the time between two readings counts
:label: kern-spectrum-a1
:enumerator: A1

The kernel is {term}`stationary`: 7 o'clock and 16 o'clock are the same to it. In return, one weight for each frequency is enough.
:::

:::{aside}
**A1 breaks** at our buoy. On most days the sea is warmest in the afternoon. We come back to this in [Step 5](#kern-spectrum-step-5).
:::

:::{prf:assumption} The next summers have the same spectrum
:label: kern-spectrum-a2
:enumerator: A2

The weights that we learn from 2008 to 2012 are also right for 2013 to 2015.
:::

:::{aside}
**A2 breaks** between summer and winter. In winter the peak at one day is 14 times smaller.
:::

(kern-spectrum-step-1)=
### Step 1: Spikes

Put all the weight on one frequency $f$. Then the integral has only one term, and the kernel is a cosine:

$$
k(x, x') = \sigma^2 \cos\left( 2 \pi f \, (x - x') \right)
$$ (kern-spectrum-eq-spike)

::::{figure}
:label: fig-kern-spectrum-place

:::{anywidget} figures/spectrum.mjs
:css: figures/start.css

{
  "figure": "place",
  "alt": "Three pictures for one spike at one cycle per day. The weight is one vertical line, the kernel is a cosine that never fades, and the curve drawn from it is a perfect sine"
}
:::

Go through the buttons from left to right. Always look at how long the curve below remembers its rhythm.
::::

A curve drawn from this kernel is a perfect sine. We don't know its height or its phase, but once we have seen a bit of it, we know it forever.

With a few spikes we get a sum of a few waves. In the literature this is called the *sparse spectrum* [@lazaro2010sparse]. It is the right kernel for a tide, because the frequencies of the moon and the sun are known to many digits. For everything else be careful. This kernel has only two features for each spike, so it has the same problem as the short list of [the last page](#kern-basis-step-1). It is sure about the next century after one good week.

(kern-spectrum-step-2)=
### Step 2: Bumps

Now make the spike wider. Take a normal distribution with its centre at zero and with the width $s$. Its integral is an RBF:

$$
S(f) = \mathcal{N}(f \mid 0, s^2)
\quad \Longrightarrow \quad
k(x, x') = \exp\left( -\frac{(x - x')^2}{2 \ell^2} \right), \qquad \ell = \frac{1}{2 \pi s}
$$ (kern-spectrum-eq-rbf)

**A narrow bump is a long memory, and a wide bump is a short one.** If you know this from the uncertainty principle, it is the same thing.

Then move the bump away from zero. The weights have to be the same at $f$ and at $-f$, so there are two bumps, each with half of the weight. The kernel is a cosine inside an RBF:

$$
k(x, x') = \exp\left( -\frac{(x - x')^2}{2 \ell^2} \right) \cos\left( 2 \pi f \, (x - x') \right)
$$ (kern-spectrum-eq-bump)

This is a daily cycle that changes. Tomorrow looks like today, but a few weeks later the wind is different, and so is the height of the wave. It is the "season × slow" of [page 2.2](#kern-combine), but now we see why it works: **multiplying a cosine with a slow kernel makes its spike a bit wider.**

If we add several bumps, with free centres, widths and sizes, we get the *spectral mixture* [@wilson2013]. With enough bumps it comes close to every spectrum. In one dimension, you don't need a new class for it:

:::{dropdown} Code: spikes and bumps

```python
import gaussx_linalg
import jax
import jax.numpy as jnp
import kernellib as kl

jax.config.update("jax_enable_x64", True)

largest = lambda a, b: float(abs(a - b).max())

t = jnp.arange(240)[:, None] / 24.0  # ten days, hour by hour

# one spike: rank 2
spike = kl.Cosine(period=1.0)
print(jnp.linalg.matrix_rank(spike(t, t)))  # 2

# a bump: the integral of the weights against the formula
s, f = 0.1, 1.0  # width and centre, cycles per day
bump = kl.RBF(lengthscale=1 / (2 * jnp.pi * s)) * kl.Cosine(period=1 / f)
v = jnp.linspace(-3, 3, 6001)
bell = lambda c: jnp.exp(-0.5 * ((v - c) / s) ** 2) / (s * jnp.sqrt(2 * jnp.pi))
S = (bell(f) + bell(-f)) / 2
total = jnp.cos(2 * jnp.pi * t * v) @ S * (v[1] - v[0])
print(largest(total, bump(t, t[:1])[:, 0]) < 1e-9)  # True


# a spectral mixture: add them up
def mixture(sizes, centres, widths):
    k = None
    for size, c, w in zip(sizes, centres, widths):
        part = kl.RBF(lengthscale=1 / (2 * jnp.pi * w)) * kl.Cosine(period=1 / c)
        k = size**2 * part if k is None else k + size**2 * part
    return k


k = mixture([1.0, 0.5], [1.0, 2.0], [0.1, 0.05])
print(k(t, t)[0, 0])  # 1.25
```
:::

(kern-spectrum-step-3)=
### Step 3: A long tail

What does the sea want? We don't have to guess, because we can measure it. Take windows of 20 days, take out a straight line, and compute the squared Fourier transform. We only use the years that we learn from. The mean over 27 windows is the black line:

::::{figure}
:label: fig-kern-spectrum-measured

:::{anywidget} figures/spectrum.mjs
:css: figures/start.css

{
  "figure": "measured",
  "alt": "The spectrum of the sea surface temperature in summer, from periods of 20 days to 2 hours, on two logarithmic axes. It falls along an almost straight line, with a sharp peak at one day and a small one at 12 hours. The purple curve, a long tail plus a peak at one day plus noise, follows it roughly, without the small peak at 12 hours"
}
:::

The purple line is not fitted to the black one. Its numbers come from the evidence of the 32 windows. It shows what windows of 20 days would measure if our kernel were true. Look at the winter, too.
::::

We see two things. First, a line that falls and falls, over more than a factor of a thousand, without an edge. This is a power law, about $f^{-1.7}$ here. **An RBF can't do this.** Its weights are a normal distribution, so after a few widths there is nothing left. If it is right for the weeks, it says that the sea surface doesn't change within an hour.

The Matérn 1/2 has a long tail:

$$
S(f) = \sigma^2 \, \frac{2 \ell}{1 + (2 \pi f \ell)^2}
\quad \Longrightarrow \quad
k(x, x') = \sigma^2 \exp\left( -\frac{|x - x'|}{\ell} \right)
$$ (kern-spectrum-eq-matern)

Far from zero it falls like $f^{-2}$. In general, a Matérn falls like $f^{-(2\nu + 1)}$ in one dimension. So **the slope of the spectrum tells you how rough the function is**, and here it says about the same as the variogram on [page 2.1](#kern-base-step-2): $\nu$ is close to 1/2, or a bit less.

Second, there is a peak at one cycle per day. It is 17 times higher than the spectrum next to it. It holds only 5 % of the variance, but 41 % of everything that is faster than two days. There is also a small peak at 12 hours, because the daily cycle is not a perfect sine.

And the green line? In the open sea, a current that was pushed by the wind turns in circles, here with a period of 17.4 hours. Oceanographers look for this *inertial* peak in every spectrum of a current. In our temperature there is only a small hill near it.

So this is our kernel, with a daily peak that has the shape of a Matérn 1/2, too:

$$
k(x, x') = \sigma_0^2 \, e^{-|x - x'| / \ell_0} + \sigma_1^2 \, e^{-|x - x'| / \ell_1} \cos\left( 2 \pi (x - x') \right)
$$ (kern-spectrum-eq-ours)

The evidence chooses $\sigma_0$ = 1.1 °C with 3.4 days for the weather, $\sigma_1$ = 0.20 °C with 120 days for the daily cycle, and a noise of 0.05 °C. In a window of ten days, 120 days means "forever". The windows can't tell this peak from a spike, and 120 days is also the longest length that we allowed.

:::{dropdown} Code: the measured spectrum

```python
n = 480  # 20 days
h = np.arange(n)
soft = np.hanning(n)  # soft ends, or the jump there leaks into the whole spectrum
power = []
for w in windows(range(2008, 2013), n, n // 2):
    g = np.isfinite(w)
    w = np.interp(h, h[g], w[g])
    w = (w - np.polyval(np.polyfit(h, w, 1), h)) * soft
    power.append(abs(np.fft.rfft(w)) ** 2 / (soft**2).sum() / 24)
print(len(power))  # 27
power, cycles = np.mean(power, 0), np.fft.rfftfreq(n) * 24
print(power[20] / power[[18, 22]].mean())  # 17 times; one cycle per day is number 20

calm = ((cycles > 0.3) & (cycles < 0.8)) | ((cycles > 2.2) & (cycles < 6))
print(np.polyfit(np.log(cycles[calm]), np.log(power[calm]), 1)[0])  # -1.7
```
:::

(kern-spectrum-step-4)=
### Step 4: Draw the frequencies at random

If all weights together are one, then $S(f)$ is a probability density. So we can *draw* frequencies from it. Take $R$ of them, and give each the same weight [@rahimi2007rff]:

$$
k(x, x') \approx \frac{1}{R} \sum_{r=1}^{R} \cos\left( 2 \pi f_r (x - x') \right), \qquad f_r \sim S(f)
$$ (kern-spectrum-eq-random)

This gives $2R$ features, a cosine and a sine for each frequency. For an RBF you draw from a normal distribution, and for a Matérn 1/2 from a Cauchy distribution, which is one normal number divided by another one.

::::{figure}
:label: fig-kern-spectrum-random

:::{anywidget} figures/spectrum.mjs
:css: figures/start.css

{
  "figure": "random",
  "alt": "On the left the kernel from 100 random waves, which wobbles around the dashed Matérn. On the right the largest error against the number of waves on two logarithmic axes: a straight line from 0.37 for 10 waves to 0.013 for 10,000"
}
:::

Take other waves several times, first with 100 and then with 1,000.
::::

**It works, but it is slow.** For ten times less error you need a hundred times more waves: 0.12 with 100 waves, and 0.013 with 10,000. In one dimension, the 20 sines of the last page did better than this for an RBF.

Why does anybody use it? Because the error for a given number of waves hardly depends on the number of dimensions. If the input has 20 channels of a satellite, a box of sines needs a grid in 20 dimensions, which is hopeless. Random frequencies don't need a grid.

:::{dropdown} Code: random frequencies

```python
tail = kl.Matern(lengthscale=4.0, nu=0.5)
exact = tail(t, t[:1])[:, 0]

# by hand: a Cauchy law, 200 tries
key = jax.random.key(0)
for R in (10, 100, 1000):
    draws = jax.random.cauchy(key, (200, R)) / (2 * jnp.pi * 4.0)
    about = jnp.stack([jnp.cos(2 * jnp.pi * t * g).mean(1) for g in draws])
    print(R, float(abs(about - exact).max(1).mean()))  # 0.38, 0.13, 0.04

# today
features = kl.RandomFourierFeatures(1000, key).fit(tail, t)
F = features(t)
print(F.shape, largest(F @ F.T, tail(t, t)) < 0.1)  # (240, 2000) True
```
:::

(kern-spectrum-step-5)=
### Step 5: Weight on pairs of frequencies

Our kernel has a daily cycle, but it doesn't know what time it is. To it, a day with its maximum at 4 in the morning is as good as any other. The sea doesn't do this:

::::{figure}
:label: fig-kern-spectrum-clock

:::{anywidget} figures/spectrum.mjs
:css: figures/start.css

{
  "figure": "clock",
  "alt": "On the left the mean of 320 summer days, coldest at 7 and warmest at 16 to 17 hours UTC, with a grey band. On the right eight daily cycles drawn from the kernel that knows the hour: all have their top or their bottom at 18 hours"
}
:::

Change to "Weight on one frequency". Now the maximum can be at any hour.
::::

For a stationary kernel, the waves at different frequencies are independent. The cosine and the sine at the same frequency are independent, too, and have the same size. To give the day a favourite hour, we have to break this. We give the wave with its top at the hour $h$ another size than the wave that comes six hours later:

$$
k(x, x') = e^{-|x - x'| / \ell_1} \left[ \sigma_a^2 \, c_h(x) \, c_h(x') + \sigma_b^2 \, c_{h+6}(x) \, c_{h+6}(x') \right], \quad c_h(x) = \cos\left( 2 \pi (x - h/24) \right)
$$ (kern-spectrum-eq-pair)

With $\sigma_a = \sigma_b$ we are back at the daily part of [](#kern-spectrum-eq-ours). If they are different, the kernel is not stationary any more. In the spectrum this means that the waves at $f$ and at $-f$ move together. The general form has a weight for each *pair* of frequencies, so a surface and not a curve. Such kernels are called *harmonizable*, and there are spectral mixtures for them, too [@remes2017]. A stationary kernel is the case with all the weight on the diagonal of this surface.

The evidence likes the idea. It finds 18 hours UTC, puts almost everything on this one wave, and gains 39 nats over 32 windows. This wave still has a top *or* a bottom at this hour, because a kernel says nothing about the sign. For "warm in the afternoon" you need a mean function. We see below if the hour helps.

### And in two dimensions?

A frequency has a direction then. A wave with straight crests is $\cos(2 \pi \, \vect{f}^\top (\vect{x} - \vect{x}'))$, with a vector $\vect{f}$, and this is always valid. But `Cosine` uses the distance $\lVert \vect{x} - \vect{x}' \rVert$, and **the cosine of a distance is not a kernel in two dimensions.** Build the wave from its two features instead:

:::{dropdown} Code: a wave with a direction

```python
X = jax.random.uniform(key, (60, 2)) * 4
wrong = kl.Cosine(period=1.0)(X, X)
print(jnp.linalg.eigvalsh(wrong).min() < -1)  # True: a negative variance

direction = jnp.array([0.8, 0.6])  # one cycle per unit


def wave(p):
    a = 2 * jnp.pi * direction @ p
    return jnp.array([jnp.cos(a), jnp.sin(a)])


swell = kl.FeatureKernel(wave) * kl.RBF(lengthscale=2.0)
print(jnp.linalg.eigvalsh(swell(X, X)).min() > -1e-9)  # True
```
:::

(kern-spectrum-solved)=
### Running example: Fill the gap

Now we hide 36 hours in the middle of each of the 23 windows, and fill them. As the mean we take the mean of the hours that we see.

::::{figure}
:label: fig-kern-spectrum-gap

:::{anywidget} figures/spectrum.mjs
:css: figures/start.css

{
  "figure": "gap",
  "alt": "Hourly temperature over ten days in August 2015 with 36 hidden hours in the middle. The blue curve goes through the gap with a small daily wave, close to the open circles, and its band is widest in the middle"
}
:::

Begin with the RBF and then go to the right. Then move through the windows.
::::

| Method | Weights | Error | Evidence, nats |
|:--|:--|--:|--:|
| RBF | a bump at zero | 0.68 °C | 720 |
| A straight line |  | 0.45 | — |
| Matérn 1/2 | a long tail | 0.44 | 1,543 |
| A straight line and the mean day |  | 0.39 | — |
| Matérn 1/2 + day | a tail and a peak | 0.36 | 1,764 |
| The same, with a favourite hour | a pair | 0.36 | **1,803** |
| Three RBF bumps | a spectral mixture | **0.35** | 1,658 |

**The RBF is worse than a straight line.** It has to follow the fast changes from hour to hour, so its bump becomes wide and its length short, 0.23 days. After half a day it has forgotten nearly everything, and in the gap it falls back to the mean of the window.

**The peak at one day helps**, in 20 of 23 windows. The error goes from 0.44 to 0.36 °C. This is also better than the straight line with the mean day, but only in 14 of 23 windows. So the simple rival is not bad at all.

**The favourite hour doesn't help here**, although the evidence likes it. We see 8.5 days around each gap, and they already show at which hour the sea is warm.

**The three bumps are the best in the gap, but don't read too much into it.** The difference is 0.01 °C. On the 32 windows to learn from, their evidence is more than 100 nats lower. Bumps can't make a long tail, so they call the rest noise (0.12 °C instead of 0.05). The mixture also didn't find the bumps that we would have drawn. One is at zero, one at one day, and the third is so wide that its centre doesn't matter: the evidence is the same for 0.05 and for 0.14 cycles per day. This one plays the tail. If you give the mixture free frequencies, start them at the peaks of the measured spectrum. How to learn them well comes in [chapter 9](#kern-ch9).

The 90 % bands of our kernel hold 96 % of the hidden hours, so they are a bit too wide.

:::{dropdown} Code: fill the gaps

```python
hidden = np.zeros(240, bool)
hidden[102:138] = True

# sizes and lengths from the evidence of the 32 windows
weather = lambda size, days: size**2 * kl.Matern(lengthscale=days, nu=0.5)
daily = lambda size, days: weather(size, days) * kl.Cosine(period=1.0)
models = {
    "RBF": (0.87**2 * kl.RBF(lengthscale=0.23), 0.14),
    "Matérn 1/2": (weather(1.1, 2.7), 0.0041),
    "Matérn 1/2 + day": (weather(1.1, 3.4) + daily(0.2, 120.0), 0.05),
}


def miss(k, noise, y):
    """The error at the hidden hours of one window."""
    g = np.isfinite(y)
    a, b = np.flatnonzero(g & ~hidden), np.flatnonzero(g & hidden)
    A = kl.to_operator(k, t[a], noise=noise**2)
    alpha = gaussx_linalg.solve(A, jnp.asarray(y[a] - y[a].mean()))
    return y[a].mean() + k(t[b], t[a]) @ alpha - y[b]


for name, (k, noise) in models.items():
    all_ = jnp.concatenate([miss(k, noise, y) for y in test])
    print(name, float(jnp.sqrt((all_**2).mean())))  # 0.68, 0.44, 0.36
```
:::

(kern-spectrum-cost)=
## What it costs

The kernel itself costs nothing extra. With random waves you solve for $2R$ weights, which costs about $N (2R)^2$ operations and not $N^3 / 3$. **Numbers check.** For a year of hourly values, $N$ = 8,766, and 500 waves: $8.8 \times 10^9$ against $2.2 \times 10^{11}$, so 25 times less ✓.

But in time you can do better. The Matérns, the cosine, and their sums and products can be written as a [small state that moves from hour to hour](https://jejjohnson.github.io/pyrox/gp-state-space/). Then the cost is proportional to $N$, without an approximation.

(kern-spectrum-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#kern-spectrum-a1), only the time between two readings counts | the hour, the season or the place matters | the mean over many days is not flat | a mean function, pairs of frequencies, or an [amplitude](#kern-combine-step-3) |
| [A2](#kern-spectrum-a2), the same spectrum later | another season, or another place | bands that are too narrow or too wide | learn the weights for each season |
| The spectrum has an end | the signal has a long tail | a very short length, and a fit that goes to the mean in gaps | a Matérn as the first part, bumps on top |
| Enough random waves | $R$ is small | a kernel that wobbles | more waves, or sines on a box |

(kern-spectrum-which)=
## Which weights to use

| You see in the spectrum | Use | In kernellib |
|:--|:--|:--|
| a line at a frequency that is known exactly, like a tide | a spike | `Cosine`, one dimension only |
| a sharp peak, like the day or the season | a narrow bump | `Cosine` × a slow `Matern` or `RBF` |
| a wide hill | a bump with its own width | `RBF` × `Cosine` |
| a background that falls like a power | a long tail | `Matern`, $\nu$ from the slope |
| many peaks, and a lot of data | a mixture of several bumps | sums of `RBF` × `Cosine`, started at the peaks |
| no spectrum, but many input dimensions and readings | random waves | `RandomFourierFeatures` |

(kern-spectrum-chapter)=
## The rest of the chapter

Until now our kernels had one output: a temperature. But the ship measures more than this, and the outputs know something about each other. [The last page of this chapter](#kern-output) puts a second kernel on the outputs.

(kern-spectrum-reference)=
## Words and symbols

{term}`Spectral density` is explained on [the last page](#kern-basis-reference), {term}`evidence` on [page 2.2](#kern-combine), {term}`stationary` and {term}`Matérn` on [page 2.1](#kern-base-reference). New here are:

:::{glossary}
Spectral mixture
: A stationary kernel whose weights on the frequencies are a sum of bumps.

Harmonizable kernel
: A kernel with a weight for each pair of frequencies. If only the pairs of equal frequencies have weight, it is stationary.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$, $R$ | readings, random waves | — | — |
| $x$ | time | $\mathbb{R}$ | days |
| $f$, $\vect{f}$ | frequency, with a direction | $\mathbb{R}$, $\mathbb{R}^{D}$ | cycles per day, per unit |
| $S(f)$ | weight on the frequency, spectral density | $\mathbb{R}_{\ge 0}$ | °C² days |
| $s$, $\ell$ | width of a bump, length of the kernel | $\mathbb{R}_{>0}$ | cycles per day, days |
| $\sigma_0$, $\ell_0$ | size and length of the weather | $\mathbb{R}_{>0}$ | °C, days |
| $\sigma_1$, $\ell_1$ | size and length of the daily cycle | $\mathbb{R}_{>0}$ | °C, days |
| $c_h$, $\sigma_a$, $\sigma_b$ | daily wave with its top at the hour $h$, sizes of this wave and of the one six hours later | $\mathbb{R}$ | —, °C, °C |
:::

On [the last page](#kern-basis) we used the angular frequency $\omega = 2 \pi f$, and here cycles per day, since this is what we read from a spectrum.

The numbers, the checks and the drawing code are in GeoBench, in [`reports/kern-buoy-gaps/`](https://github.com/jejjohnson/geobench/tree/main/reports/kern-buoy-gaps).
