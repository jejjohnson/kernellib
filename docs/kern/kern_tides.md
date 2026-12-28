---
title: "9.2 · Don't know the frequencies? Learn them"
subtitle: "Kernel tutorials · learn the kernel"
short_title: "9.2 Learn the frequencies"
description: "60 days of sea level at San Francisco, and we want the next eight weeks. A bell-shaped kernel forgets the tide after a few hours. A kernel made of nine waves remembers it, if the frequencies are right. We read a first guess from the spectrum, and let a gradient correct it: the main tide of the moon comes out as 12.42 hours, and the error is 16 cm, against 19 cm for the first guess and 55 for the mean. From random starts, the gradient never finds the tide."
label: "kern-tides"
date: "2026-12-28"
keywords: ["kernel", "spectral mixture", "frequency", "periodogram", "local optimum", "extrapolation", "forecast", "tide", "tide gauge", "San Francisco", "cross-validation", "kernellib"]
abbreviations:
  RBF: Radial basis function, the bell-shaped kernel
  L-BFGS: A method that goes downhill with gradients, and remembers the last few steps
---

+++ {"part": "abstract"}

On the [last page](#kern-lengths), the data chose the lengths of a kernel. Here they choose its frequencies. This is a harder problem, because the error is no smooth valley any more: it is flat nearly everywhere, with one narrow hole. We forecast the tide at San Francisco from 60 days of readings, without telling the kernel anything about the moon or the sun. Astronomers know the true frequencies, so at the end we can check what the kernel found. We see why the start decides everything, why it matters *what* we hide, and why 60 days can't tell some tides apart.

+++

(kern-tides-problem)=
## The problem

An RBF says: what is near in time is alike. After the last reading, it knows the next few hours and then falls back to the mean. But the tide comes back. What was high 12 hours and 25 minutes ago is high again. A kernel can say this, with a wave in it, as on [page 2.5](#kern-spectrum). There we chose the frequencies by hand. **What if we don't know them?**

### Running example: The Golden Gate

The tide gauge of San Francisco has measured since 1854. We take one height every three hours. We learn from 60 days and forecast the 60 days after them, for six stretches of the year 2023.

| Quantity | Symbol | Value |
|:--|:--|--:|
| Readings that we learn from | $N$ | 480, in 60 days |
| Spread of the sea level | | 55 cm |
| Waves in the kernel | $Q$ | 9 |
| Dials: weight, frequency and width of each wave, and the ridge | $\vect{\theta}$ | 28 numbers |

::::{figure}
:label: fig-kern-tides-ahead

:::{anywidget} figures/tides.mjs
:css: figures/start.css

{
  "figure": "ahead",
  "alt": "Forecast of the sea level at San Francisco for two weeks after the last reading. With one RBF the forecast is flat after a day. With nine learned frequencies it follows the two unequal high waters of each day, with an error of 14 centimetres in the first two weeks"
}
:::

The first of the six stretches. The kernel has seen no reading of these days.
::::

(kern-tides-idea)=
## The idea

**ELI5: a swing in the dark.** You push a child on a swing, and you can't see it. If you push at nearly the right rhythm, you feel it: a bit too early, a bit too late. You can correct. But if you push at a completely wrong rhythm, you feel nothing at all. Nothing tells you if you should be faster or slower. So first you *listen* for the rhythm. Then you correct it.

The listening is the spectrum of the readings, and the correcting is the gradient.

:::{prf:algorithm} Learn the frequencies of a kernel
**Input:** a record in time, and the number of waves $Q$.

1. Compute the spectrum of the record, and take its $Q$ highest peaks.
2. Start each wave at a peak, with a small width.
3. Hide one stretch after the other, as long as the forecast that you need.
4. Follow the gradient of this error for all weights, frequencies and widths.

**Output:** a kernel that knows the rhythms.
:::

(kern-tides-model)=
## What we assume

:::{prf:assumption} A few steady rhythms
:label: kern-tides-a1
:enumerator: A1

The signal is made of a few waves that keep their frequency, during the record and after it.
:::

:::{prf:assumption} The record is long enough
:label: kern-tides-a2
:enumerator: A2

Two waves that matter differ by at least about one cycle over the whole record.
:::

:::{prf:assumption} A start near the truth
:label: kern-tides-a3
:enumerator: A3

Each first guess of a frequency lies within about one cycle per record of the true one.
:::

(kern-tides-step-1)=
### Step 1: A kernel made of waves

$$
k(\tau) = \sum_{q=1}^{Q} w_q \, \exp\!\big( {-\tfrac{1}{2}} (2 \pi v_q \tau)^2 \big) \cos(2 \pi \mu_q \tau)
$$ (kern-tides-eq-mixture)

Here $\tau$ is the time between two readings. Each term is an RBF times a cosine. Such a kernel is called a spectral mixture [@wilson2013], because its spectrum is a sum of bumps: bump $q$ sits at the frequency $\mu_q$, with the width $v_q$ and the weight $w_q$. The width has a simple meaning. A wave with the width $v$ forgets its rhythm after about $1 / (2 \pi v)$ days. With $v = 0.002$ cycles a day, this is 80 days.

(kern-tides-step-2)=
### Step 2: Listen first

::::{figure}
:label: fig-kern-tides-spectrum

:::{anywidget} figures/tides.mjs
:css: figures/start.css

{
  "figure": "spectrum",
  "alt": "Spectrum of 60 days of sea level, with high peaks near one and near two cycles a day. The learned frequencies lie on the known tides M2, O1, N2 and Q1. Near one cycle a day, the tides K1 and P1 share one broad peak, and one learned frequency lies between them"
}
:::

The spectrum of the first 60 days. The orange marks are the learned frequencies, and the dashed lines are the tides of the astronomers.
::::

The peaks are easy to find. The highest is the tide of the moon, M2, with 12.42 hours. We take the nine highest peaks, with their heights as the first weights.

Look at the peak at one cycle a day. Two tides lie under it, K1 with 23.93 hours and P1 with 24.07. In 60 days, one of them makes only a third of a turn more than the other. So the record can't tell them apart. This is [A2](#kern-tides-a2), and no kernel can repair it.

(kern-tides-step-3)=
### Step 3: Why the start decides

::::{figure}
:label: fig-kern-tides-needle

:::{anywidget} figures/tides.mjs
:css: figures/start.css

{
  "figure": "needle",
  "alt": "Held-out error against the frequency of the strongest wave. It is flat at 47 centimetres, with one narrow hole down to 15 centimetres at 1.93 cycles a day, and hills on both sides of it"
}
:::

We move only the frequency of the largest wave, and leave everything else as learned. Move the slider and look where the gradient points.
::::

The error is a flat field with one hole. The hole is about 0.03 cycles a day wide, two turns in 60 days. Outside it, there is nothing to follow, and right next to it there is even a hill: a nearly right rhythm runs against the tide after some weeks, and that is worse than no rhythm.

So we tried eight random starts with five waves each. **None of them found the tide**: their errors are 48 to 52 cm, as bad as the mean. From five peaks of the spectrum it is 19 cm. The longer the record, the narrower the hole. More data make this problem harder, not easier.

(kern-tides-step-4)=
### Step 4: Hide what you want to forecast

We use the held-out error of [page 9.1](#kern-lengths-step-1), and hide stretches of the record. How long should they be? We tried 10 and 20 days:

| Hidden at a time | Error that the fit reports | Error of the next eight weeks |
|:--|--:|--:|
| 10 days | 12.2 cm | 22.8 cm |
| **20 days** | 11.6 cm | **16.0 cm** |
| The starting values, not learned | 14.4 cm | 19.4 cm |

**With 10 days, learning makes the forecast worse than the first guess.** A gap of 10 days has readings on both sides, so a slightly wrong frequency hardly shows. After eight weeks it does. With 20 days, the errors of the frequencies count more. We only have 60 days, so we can't hide 60.

:::{dropdown} Code: learn five waves with `RBF`, `Cosine` and `KRR`

This is the first stretch, one of the two where the first guess is already as good as the learned waves.

```python
import base64
import json
import re
import urllib.request

import jax
import jax.numpy as jnp
import kernellib as kl
import numpy as np
from scipy.optimize import minimize

jax.config.update("jax_enable_x64", True)
HOME = "https://raw.githubusercontent.com/jejjohnson/kernellib/main/docs/kern/"
page = urllib.request.urlopen(HOME + "figures/tides.mjs", timeout=60).read().decode()
found = json.loads(re.search(r"JSON\.parse\(`(.*?)`\)", page, re.S)[1])
height = np.frombuffer(base64.b64decode(found["height"]), "<i2") / 10  # cm
t = np.arange(960)[:, None] / 8  # days
y = height - height[:480].mean()
fold = np.arange(480) // 160  # three pieces of 20 days
Q = 5

# the first guess: the highest peaks of the spectrum
size = np.abs(np.fft.rfft(y[:480] * np.hanning(480), 8 * 480))
f = np.fft.rfftfreq(8 * 480, 1 / 8)
top = [i for i in range(1, len(f) - 1) if size[i] > max(size[i - 1], size[i + 1])]
top = sorted([i for i in top if f[i] > 0.5], key=lambda i: -size[i])[:Q]
weight = np.log(1000 * (size[top] / size[top[0]]) ** 2)  # cm²
start = np.concatenate([weight, f[top], np.full(Q, np.log(0.002)), [np.log(100)]])


def forecast(dials, rows, new):
    w, middle, v = jnp.exp(dials[:Q]), dials[Q : 2 * Q], jnp.exp(dials[2 * Q : 3 * Q])
    waves = [
        kl.RBF(lengthscale=1 / (2 * jnp.pi * v[q]), variance=w[q])
        * kl.Cosine(period=1 / middle[q])
        for q in range(Q)
    ]
    kernel = sum(waves[1:], waves[0])
    model = kl.KRR(kernel, regularization=jnp.exp(dials[-1]) / len(rows))
    return model.fit(jnp.asarray(t[rows]), jnp.asarray(y[rows])).predict(t[new])


def error(dials):
    parts = [
        forecast(dials, np.flatnonzero(fold != k), np.flatnonzero(fold == k))
        - y[:480][fold == k]
        for k in range(3)
    ]
    return jnp.sqrt((jnp.concatenate(parts) ** 2).mean())


both = jax.jit(jax.value_and_grad(error))
limits = [(-5, 15)] * Q + [(0.5, 4)] * Q + [(-9, 1)] * Q + [(-5, 10)]
best = minimize(
    lambda d: [np.asarray(v) for v in both(jnp.asarray(d))],
    start,
    jac=True,
    method="L-BFGS-B",
    bounds=limits,
    options={"maxiter": 100},
)
for name, dials in (("start", start), ("learned", best.x)):
    miss = forecast(jnp.asarray(dials), np.arange(480), np.arange(480, 960)) - y[480:]
    hours = np.sort(24 / np.asarray(dials[Q : 2 * Q])).round(2)
    print(name, hours, f"next 60 days {jnp.sqrt((miss**2).mean()):.1f} cm")
# start [12.   12.41 12.66 23.95 25.83] next 60 days 16.2 cm
# learned [11.99 12.42 12.66 23.98 25.82] next 60 days 17.0 cm
```
:::

(kern-tides-checks)=
## Does it work?

| Means of six stretches | First two weeks | All eight weeks |
|:--|--:|--:|
| The mean | 53.8 cm | 54.5 cm |
| One RBF, with a learned length | 54.4 cm | 54.6 cm |
| Nine peaks of the spectrum, nothing learned | 14.5 cm | 19.4 cm |
| … only the weights learned | 14.4 cm | 19.6 cm |
| **… everything learned** | **12.5 cm** | **16.0 cm** |
| Ten tides with known frequencies | 9.1 cm | 9.9 cm |

::::{figure}
:label: fig-kern-tides-windows

:::{anywidget} figures/tides.mjs
:css: figures/start.css

{
  "figure": "windows",
  "alt": "Error of the forecast against the time since the last reading, for six stretches of the year. With learned frequencies it grows from 12 to 20 centimetres. With the known tides it stays at 9 to 11 centimetres"
}
:::

The error grows with time when a frequency is slightly wrong.
::::

- **The waves are nearly everything.** From 55 to 19 cm, by looking at the spectrum. The gradient brings the next 3 cm, and not always: it wins in four of the six stretches.
- **Learning only the weights brings nothing.** The heights of the peaks were good enough. It is the frequencies that must be sharp.
- **The main tide is found nearly exactly.** The period of M2 is 12.421 hours. The peaks of the spectrum miss it by 0.007 hours each time. After learning, four of six stretches are within 0.001 hours, or four seconds, and the worst one is off by a minute.
- **Not every frequency gets better.** The learned K1 is mostly 0.04 to 0.06 hours too long, and further off than at the start. P1 pulls at it.
- **Knowledge beats learning.** With the frequencies of astronomy, a simple least-squares fit has 9.9 cm. Wind and air pressure move the sea, too, and no tide knows them. If you know the rhythm, don't learn it.

How many waves? For the first stretch, one wave gives 37 cm, two 32, three 24, five 19, seven 17, and nine or twelve the same 17. Too many do no harm here, as they start with small weights.

(kern-tides-cost)=
## What it costs

| Step | Work | Memory |
|:--|:--|:--|
| The spectrum | $N \log N$ | |
| One error with its gradient | about $3 N^3$, and $Q N^2$ for the tables | $8 Q N^2$ bytes |
| $T$ steps | $3 T N^3$ | |

**Numbers check.** $N = 480$, $Q = 9$ and $T = 225$: $3 \times 225 \times 480^3 = 7.5 \times 10^{10}$ operations and $8 \times 9 \times 480^2$ bytes = 17 MB. We measured 60 seconds on one core, so 1.2 billion operations a second ✓. The exponentials and cosines of the nine tables take a large part of it.

All fits of this page took five minutes on four cores.

(kern-tides-breaks)=
## When it breaks

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#kern-tides-a1), steady rhythms | cycles that change, like El Niño | wide bumps, and a forecast that fades to the mean | that is the honest answer |
| [A2](#kern-tides-a2), a long record | two close rhythms, a short record | one frequency between two true ones | a longer record, or known frequencies |
| [A3](#kern-tides-a3), a good start | random starts | the error stays where the mean is | the peaks of the spectrum |
| … | hidden stretches that are too short | a small reported error, a bad forecast | hide as much as you forecast |

(kern-tides-which)=
## Which one to take

| You know | Take |
|:--|:--|
| the period (a day, a year) | a periodic kernel, on [page 2.1](#kern-base) |
| all frequencies | plain least squares on their waves |
| that there are rhythms, but not which | the peaks of the spectrum, then the gradient |
| nothing about rhythms | look at the spectrum first |

**Next.** On this page and the last one, we learned a few numbers in a kernel that we wrote down. On the [next page](#kern-reef), a small network decides what the kernel sees.

(kern-tides-reference)=
## Words and symbols

New here are:

:::{glossary}
Periodogram
: The size of each frequency in a record, from a Fourier transform. We also call it the spectrum of the record.

Local optimum
: A place where each small step makes things worse, although there is a better place further away.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape |
|:--|:--|:--|
| $\tau$ | the time between two readings, in days | scalar |
| $w_q$, $\mu_q$, $v_q$ | weight, frequency and width of wave $q$ | scalars |
| $Q$ | the number of waves | scalar |
| $\vect{\theta}$ | all dials | $\mathbb{R}^{3Q + 1}$ |
| $N$, $T$ | readings, and steps of the gradient | scalars |
:::

The numbers, the checks and the drawing code are in GeoBench, in [`reports/kern-next-tide/`](https://github.com/jejjohnson/geobench/tree/main/reports/kern-next-tide). The heights are NOAA's verified hourly water levels.
