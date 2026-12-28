---
title: "2.2 · Add, multiply, scale"
subtitle: "Kernel tutorials · build one"
short_title: "2.2 Add, multiply, scale"
description: "No single base kernel describes the sea off Nice. We build one from parts: a season plus weather, a season that slowly changes, and weather that is stronger in summer than in winter. For each we look at what the new kernel believes, and test it on six hidden years and on daily forecasts of a buoy."
label: "kern-combine"
date: "2026-12-27"
keywords: ["kernel", "sum of kernels", "product of kernels", "amplitude", "nonstationary kernel", "additive model", "seasonal forecast", "sea surface temperature", "Mediterranean", "DYFAMED", "kernellib"]
abbreviations:
  RBF: Radial basis function, the kernel that looks like a bell
  DYFAMED: A station in the Ligurian Sea, visited by ships since 1991
---

+++ {"part": "abstract"}

On the last page no base kernel was right for our station off Nice. The sea there has a season, and it has weather that is forgotten in nine days. In this tutorial we put base kernels together. There are three tools for this: a plus, a times, and an amplitude that changes from place to place. Each of them has a simple meaning, and the result is always a valid kernel again. We see that the plus makes a good forecast for the next two weeks, that the times is nice between the readings and dangerous after them, and that the amplitude finds something about the sea that we did not know before: in February it is almost ten times more predictable than in August.

+++

(kern-combine-problem)=
## The problem

On [the last page](#kern-base) we fitted eight base kernels to the temperature at the DYFAMED station. The best one was the periodic kernel. But it can only do one thing: repeat the same year. The hourly buoy told us that there is also weather, which looks like a Matérn 1/2 with a length of 9 days. So we know two things about this sea, and each kernel can only say one of them. **How can one kernel say both?**

### Running example: The same 43 cruises

We use the same data as before: the temperature at a depth of 10 m, 50 km off Nice [@marty2010], 43 cruises from 1998 to 2001 for the fit and 54 cruises from 2002 to 2007 to test it. In a second test we use the buoy at the same place and make forecasts for each day.

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Cruises that we fit | $N$ | 43 | — |
| Hidden cruises, 2002 to 2007 |  | 54 | — |
| Forecasts of the buoy, 2012 to 2016 |  | 141 | — |
| How fast the weather is forgotten, from the buoy |  | 9 | day |

:::{dropdown} Code: download the cruises

This is the code of the last page without the buoy. It reads about 9 MB and needs the package `netCDF4`.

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

(kern-combine-idea)=
## The idea

**ELI5: who is like you?** You are looking for children who are like you, and you have two questions: "Is your birthday close to mine?" and "Do you live near me?".

- If you **add** the points of both questions, then a child is like you when *one* of the answers is yes. The neighbour counts, and the birthday twin in another town counts too.
- If you **multiply** them, then *both* answers must be yes. Only a birthday twin in your street is left.
- And you can ask with a **louder voice** in some places. You turn all points up in summer and down in winter.

You have not made up a new question. You only put old ones together, and so nothing can go wrong with the table.

| You write | You say about the function | Two days are alike if |
|:--|:--|:--|
| $k_1 + k_2$ | it is one thing **and** another thing on top | one **or** the other says so |
| $k_1 \, k_2$ | it is one thing, **while** another thing holds | one **and** the other say so |
| $a(x) \, k(x, x') \, a(x')$ | it is the same thing, larger here and smaller there | the same as before |

:::{prf:algorithm} Build a kernel from parts
**Input:** what you know about your function, in words.

1. Write one base kernel for each part ([page 2.1](#kern-base)).
2. If the parts lie on top of each other, **add** ([Step 1](#kern-combine-step-1)).
3. If one part changes slowly with another, **multiply** ([Step 2](#kern-combine-step-2)).
4. If a part is larger in some places, give it an **amplitude** ([Step 3](#kern-combine-step-3)).
5. Draw a few functions, fit, and look at the readings that you have hidden.

**Output:** one kernel. All methods that work with a kernel work with this one too.
:::

(kern-combine-model)=
## The model

:::{prf:assumption} The parts don't know about each other
:label: kern-combine-a1
:enumerator: A1

The season and the weather are independent: a warm week says nothing about how the season goes on. And the weather is of the same size on every day of the year.
:::

:::{aside}
**The second part of A1 breaks** in [Step 3](#kern-combine-step-3). The weather is stronger in summer. The amplitude repairs this. The two parts are still independent.
:::

:::{prf:assumption} The settings come from the 43 cruises
:label: kern-combine-a2
:enumerator: A2

Only the 9 days are from the buoy, because monthly cruises can't see them. For all other settings we take those that make the 43 readings most likely. This number is called the {term}`evidence`, and we give its logarithm in nats. One nat more means that the readings are $e$ = 2.7 times more likely.
:::

:::{aside}
**A2 breaks** when there are many settings and few readings. Then the most likely settings can be strange.
:::

We need error bars on this page, so we read the kernel as a covariance, as in [page 1.1](#kern-readings-step-3). The prediction is the same ridge fit as always, and its variance is

$$
v(x) = k(x, x) + \sigma_{\varepsilon}^2 - \vect{k}_*^\top \left( \mat{K} + \sigma_{\varepsilon}^2 \mat{I} \right)^{-1} \vect{k}_*
$$ (kern-combine-eq-variance)

where $\vect{k}_*$ holds $k(x, x_n)$ for all cruises. In 90 % of the cases a new reading should lie within $1.645 \sqrt{v}$ of the prediction.

(kern-combine-step-1)=
### Step 1: Add, for one thing on top of another

Our first kernel is a season plus weather:

$$
k(x, x') = \underbrace{s_1^2 \exp\left( -\frac{2 \sin^2(\pi (x - x') / p)}{\ell^2} \right)}_{\text{season}}
+ \underbrace{s_2^2 \exp\left( -\frac{|x - x'|}{9 \text{ days}} \right)}_{\text{weather}}
$$ (kern-combine-eq-sum)

Why is this allowed? Take a random season $f_1$ and random weather $f_2$ which don't know about each other. For their sum, the covariances add up: $\mathrm{cov}(f_1 + f_2) = k_1 + k_2$. So the sum is the covariance of a real function, and this is all that a kernel has to be.

::::{figure}
:label: fig-kern-combine-add

:::{anywidget} figures/combine.mjs
:css: figures/start.css

{
  "figure": "add",
  "alt": "Four pictures of season plus weather. The curve is a wave of one year with a small peak on top of the chosen day. The matrix has soft bands and a sharp diagonal. The draws are seasons with jagged weather on them, and the fit goes on through the hidden years"
}
:::

For this picture the weather is made larger and slower than it is (2 °C and 40 days), so that you can see it. Press "Season" and "Weather" to see the parts alone.
::::

Look at the first curve. Next July is as alike as the season says. But next week is *more* alike than this, because it also has the same weather.

**A sum comes apart again.** The weights $\gvect{\alpha}$ are the same for both parts, so we can compute each part with its own kernel:

$$
f(x) = \bar{y} + \sum_n \alpha_n \, k_1(x, x_n) + \sum_n \alpha_n \, k_2(x, x_n)
$$ (kern-combine-eq-parts)

For the ship's cruises the weather part does nearly nothing. They are a month apart, and after 31 days only $e^{-31/9}$ = 3 % of the weather is left. The error of the later cruises goes from 1.16 °C to 0.99 °C, but this is because the season gets smoother, not because we know the weather.

To see what the second part is good for, we need readings that are closer together. So we go to the buoy. We learn the season and the weather from 2007 to 2011 (in these years alone, the weather is forgotten in 7.5 days). Then we make a forecast every ten days from 2012 to 2016. Each one sees the last 20 days and looks 30 days ahead.

::::{figure}
:label: fig-kern-combine-lead

:::{anywidget} figures/combine.mjs
:css: figures/start.css

{
  "figure": "lead",
  "alt": "On the left one forecast: the blue line starts at the last value and goes back to the season in two or three weeks. On the right the typical error against the days ahead. The season alone has 1.5 degrees at every lead, season plus weather starts at 0.4 and reaches the season after three weeks, and staying as today starts at 0.4 as well and grows to 2.8"
}
:::

Go through the forecasts. The computation is done ahead; the numbers are in GeoBench.
::::

| Days ahead | Season alone | As today | Season + weather |
|--:|--:|--:|--:|
| 1 | 1.49 °C | 0.41 °C | **0.40 °C** |
| 3 | 1.58 | **0.85** | 0.88 |
| 7 | 1.40 | 1.27 | **1.08** |
| 14 | 1.60 | 1.87 | **1.49** |
| 30 | 1.63 | 2.82 | **1.62** |

**The sum takes the better of both.** For one day ahead, "the same as today" is a very good forecast, and we don't win anything. For a month ahead the season is all we can know. In between, the sum goes slowly from one to the other, and nobody told it how. It comes out of the two lengths.

:::{dropdown} Code: a sum and its parts

```python
import gaussx_linalg
import jax
import jax.numpy as jnp
import kernellib as kl

jax.config.update("jax_enable_x64", True)

X, X_later = jnp.asarray(x)[:, None], jnp.asarray(x_later)[:, None]
N, middle = len(x), y.mean()
rms = lambda v: float(jnp.sqrt((v**2).mean()))


def fit(k, noise):
    """The weights, the evidence, and a function for the mean and spread of a new reading."""
    K = kl.to_operator(k, X, noise=noise**2)  # the matrix K + noise² I
    alpha = gaussx_linalg.solve(K, y - middle)
    evidence = -0.5 * (y - middle) @ alpha - 0.5 * gaussx_linalg.logdet(K)
    evidence -= 0.5 * N * jnp.log(2 * jnp.pi)

    def new(Z):
        row = k(Z, X)
        known = jax.vmap(lambda r: r @ gaussx_linalg.solve(K, r))(row)
        return middle + row @ alpha, jnp.sqrt(k.diag(Z) + noise**2 - known)

    return alpha, float(evidence), new


season = 5.6**2 * kl.Periodic(lengthscale=1.9, period=1.0)
weather = 1.2**2 * kl.Matern(lengthscale=9 / 365.2422, nu=0.5)
both = season + weather
alpha, evidence, new = fit(both, 0.05)
print(evidence, rms(new(X_later)[0] - y_later))  # -78.0, 0.99

# the parts add up to the whole
parts = season(X_later, X) @ alpha + weather(X_later, X) @ alpha
assert abs(middle + parts - new(X_later)[0]).max() < 1e-9

# the season alone, with its own best settings
alone = 3.2**2 * kl.Periodic(lengthscale=0.57, period=1.0)
print(fit(alone, 1.0)[1], rms(fit(alone, 1.0)[2](X_later)[0] - y_later))  # -79.0, 1.16
```
:::

(kern-combine-step-2)=
### Step 2: Multiply, for a thing that slowly changes

The season does not come back exactly. Some summers are long, and some springs are late. So this July should be like last July, but less like the July of ten years ago. In words: a season, *while* the years are close. This is a product.

$$
k(x, x') = k_{\text{season}}(x, x') \, \exp\left( -\frac{(x - x')^2}{2 \ell_{\text{slow}}^2} \right)
$$ (kern-combine-eq-product)

This is allowed for the same reason. If $f_1$ and $f_2$ are independent and have mean zero, then the function $f_1 \cdot f_2$ has the covariance $k_1 k_2$.

::::{figure}
:label: fig-kern-combine-times

:::{anywidget} figures/combine.mjs
:css: figures/start.css

{
  "figure": "times",
  "alt": "Four pictures of a season times a slow kernel. The curve has a bell at each July, and the bells get lower with the years, under a dashed envelope. In the draws each year is a bit different from the one before. The fit follows the years 1998 to 2001, and then the season gets smaller and smaller"
}
:::

The dashed line is the slow kernel. Move its length from 1 to 30 years, and watch the later years in the last picture.
::::

Between the cruises this is the best kernel of all. Together with the weather, it guesses each cruise from the others to 1.06 °C, and the sum has 1.25.

But look at the years after 2002. **The product forgets the season itself.** The similarity to 2001 falls every year, and so the forecast goes back to the mean, as if there were no summer in 2007. The error is 2.26 °C, more than twice that of the sum. We asked for a season that changes, and we got a season that disappears.

The way out is another sum: a season that stays forever, plus a product for what changes from year to year. In general, **a product is as short as its shortest part**. If you want to keep something, put it into its own term.

**Numbers check.** The slow length is 3.3 years. After one year the season keeps $\exp(-0.5 / 3.3^2)$ = 0.96 of its similarity, after three years 0.66, and after six years 0.19 ✓.

:::{dropdown} Code: a product

```python
slow = kl.RBF(lengthscale=3.3)
changing = 2.9**2 * kl.Periodic(lengthscale=0.46, period=1.0) * slow
changing = changing + 0.73**2 * kl.Matern(lengthscale=9 / 365.2422, nu=0.5)
print(fit(changing, 0.05)[1], rms(fit(changing, 0.05)[2](X_later)[0] - y_later))
# -77.8, 2.26
```
:::

(kern-combine-step-3)=
### Step 3: Give it an amplitude

Now look at what the season leaves over, month by month.

::::{figure}
:label: fig-kern-combine-months

:::{anywidget} figures/combine.mjs
:css: figures/start.css

{
  "figure": "months",
  "alt": "On the left the 97 cruises after two waves a year are taken out, against the month. They lie close to zero from January to April and spread by up to 3 degrees in summer. On the right the spread per month as bars, 0.2 degrees in February and 2.1 in August, with the blue amplitude curve on top"
}
:::

All 97 cruises. We only look at the bars here. The blue curve comes from the 43 fitted cruises alone.
::::

In February the cruises are 0.2 °C away from the season, and in August 2.1 °C. This is physics. In winter the storms mix the sea down to hundreds of metres. The water at 10 m is the same as below, and one more storm changes nothing. In summer a thin warm layer lies on water of 14 °C. If the wind pushes it away or mixes it, the thermometer at 10 m jumps by some degrees.

A stationary kernel can't know this. It has one size for all days. So we multiply the weather with an {term}`amplitude` $a(x)$ on both sides:

$$
k(x, x') = k_{\text{season}}(x, x') + a(x) \, k_{\text{weather}}(x, x') \, a(x'),
\qquad
a(x) = \exp\left( c \cos(2 \pi (x - x_{\text{Aug}})) \right)
$$ (kern-combine-eq-amplitude)

If $f$ has the kernel $k$, then $a \cdot f$ has the kernel $a \, k \, a$. The exponential makes sure that $a$ is never negative, though a sign would also be allowed. There is only one new setting, $c$. For $c$ = 0 we are back at Step 1.

::::{figure}
:label: fig-kern-combine-amplitude

:::{anywidget} figures/combine.mjs
:css: figures/start.css

{
  "figure": "amplitude",
  "alt": "The fit through the cruises with its 90 percent band, from 1998 to 2007. With one size the band is 2.1 degrees up and down on every day. With the amplitude it is narrow each winter and wide each summer"
}
:::

Switch between the two. The line hardly moves, but the band does.
::::

The cruises choose $c$ = 1.1. This means a weather of $0.75 \, e^{1.1}$ = 2.3 °C in August and $0.75 \, e^{-1.1}$ = 0.25 °C in February, nearly the same as the bars. The evidence goes up by 15 nats. This is a lot for one setting.

**The prediction stays, but now we know when to trust it.** With one size, the band is ± 2.1 °C on each day. In winter this is far too careful: from December to April it holds 19 of 19 later cruises. With the amplitude the winter band is ± 0.6 °C and holds 16 of 19, and the rest of the year has ± 2.5 °C and 32 of 35. If you want to find an unusual winter, only the second band can help you.

:::{dropdown} Code: an amplitude

```python
swing = lambda t: jnp.exp(1.1 * jnp.cos(2 * jnp.pi * (t[0] - 0.6)))
stormy = kl.Modulated(0.75**2 * kl.Matern(lengthscale=9 / 365.2422, nu=0.5), swing)
sea = 5.5**2 * kl.Periodic(lengthscale=1.9, period=1.0) + stormy
_, evidence, new = fit(sea, 0.05)
guess, spread = new(X_later)
print(evidence, rms(guess - y_later))  # -62.5, 0.96

month = (12 * x_later) % 12
winter = (month < 4) | (month >= 11)
held = abs(guess - y_later) < 1.645 * spread
print(held[winter].sum(), winter.sum(), held[~winter].sum(), (~winter).sum())
# 16 of 19, 32 of 35
print(1.645 * spread[winter].mean(), 1.645 * spread[~winter].mean())  # 0.6, 2.5
```
:::

(kern-combine-step-4)=
### Step 4: What you may do, and what not

Now we can write down the rules. In the last column you see the same thing with features, where $k(x, x') = \gvect{\phi}(x)^\top \gvect{\phi}(x')$.

| You may | Why | In features |
|:--|:--|:--|
| add: $k_1 + k_2$ | the sum of two independent functions | put both lists behind each other |
| multiply: $k_1 k_2$ | the product of two independent functions | each feature of one times each of the other |
| scale: $c \, k$ with $c \ge 0$ | $\sqrt{c}$ times the function | every feature times $\sqrt{c}$ |
| use an amplitude: $a(x) \, k \, a(x')$ | $a(x)$ times the function | every feature times $a(x)$ |

**You may not subtract.** $k_1 - k_2$ would be a function from which something is taken away that it perhaps never had. If you try it, the matrix gets negative eigenvalues, and this means a negative variance. The solve can still give you numbers, but they mean nothing. [Page 3.1](#kern-valid) is about how to test this.

:::{dropdown} Code: three valid kernels and one that isn't

```python
smallest = lambda k: float(jnp.linalg.eigvalsh(k(X, X)).min())
print(smallest(season + weather), smallest(season * slow), smallest(sea))  # all ≥ 0

# a difference
wrong = season(X, X) - weather(X, X)
print(jnp.linalg.eigvalsh(wrong).min())  # -1.9
```
:::

(kern-combine-solved)=
### Running example: Which one for the sea off Nice?

| Kernel | Evidence, nats | Each cruise from the others | Later cruises | Later cruises, nats each |
|:--|--:|--:|--:|--:|
| Season | −79.0 | 1.18 °C | 1.16 °C | −1.58 |
| Season + weather | −78.0 | 1.25 | 0.99 | −1.47 |
| Season + weather + slow trend | −78.0 | 1.25 | 0.99 | −1.47 |
| Season × slow + weather | −77.8 | **1.06** | 2.26 | −2.23 |
| Season + amplitude · weather | **−62.5** | 1.22 | **0.96** | **−1.28** |

The last column asks how likely the later cruises are under the predicted bands, so it looks at the line and at the band. Larger is better.

**The amplitude wins, and not because of the line.** The errors in °C are nearly the same for the three sums, and two waves a year in plain least squares had 1.05 °C on [the last page](#kern-base-solved). What we gained is an honest band.

**The slow trend finds nothing.** Its size goes to the smallest value that we allow, 0.05 °C. Four years are too short to see a warming under a season of 10 °C. When you add a part and its size goes to zero, the data say "not needed", and this is a good answer.

**Two numbers did not see the problem of the product.** Its evidence is fine, and its error between the cruises is the best. Both only ask about the four years. Only the hidden years show it.

(kern-combine-cost)=
## What it costs

The matrix has the same size, however many parts the kernel has. With $J$ parts we compute $J$ matrices, and this is $J N^2$ operations. The solve stays at $N^3 / 3$. So a sum of five kernels costs almost the same as one.

The settings are the real price. Our five kernels have 3, 4, 6, 5 and 5 of them. Each part brings one to three more, and with 43 readings we should not have many more than this. How to learn them well is in [chapter 9](#kern-lengths).

(kern-combine-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#kern-combine-a1), the weather has one size | the weather is stronger in one season | bands that are too wide in winter and too narrow in summer | an amplitude |
| [A2](#kern-combine-a2), the data know the settings | two parts have similar lengths | the parts go up and down against each other, only their sum is stable | fix one from other data, as we did with the 9 days |
| The product keeps what you need | you look further than its shortest length | a forecast that goes back to the mean | add a term that stays |

(kern-combine-which)=
## Which one to use

| You say | You write | In kernellib |
|:--|:--|:--|
| "a season and weather" | a sum | `season + weather` |
| "a season that slowly changes" | a product, plus the season itself | `season + season * slow` |
| "a trend, and the season gets stronger with it" | linear + linear times periodic | `line + line * season` |
| "more variable in summer, near the coast, in the mixed layer" | an amplitude | `Modulated(weather, swing)` |
| "twice as large" | a number | `4.0 * season` |

Start with a sum. Then plot the parts, and look at what is left over. If the rest shows a pattern in its size, use an amplitude.

(kern-combine-chapter)=
## The rest of the chapter

We changed the output of a kernel, and the inputs stayed the same. For the next step, look again at the periodic kernel. It was an RBF, but on a circle. So it changes the *input* and then uses an old kernel. [The next page](#kern-input) makes a tool out of this: one length for each column, tilted axes, a globe, and a logarithm of the depth.

(kern-combine-reference)=
## Words and symbols

{term}`Stationary`, {term}`periodic kernel` and {term}`Matérn` are explained on [the last page](#kern-base-reference). New here are:

:::{glossary}
Evidence
: How likely the readings are under a kernel, before any fit. Also called marginal likelihood. We give its logarithm, in nats.

Amplitude
: A function that makes a kernel larger in some places and smaller in others. The result is not stationary any more.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$ | cruises that we fit | — | — |
| $x_n$, $y_n$, $\bar{y}$ | time of a cruise since 2000, its temperature, the mean | $\mathbb{R}$ | year, °C, °C |
| $k_1$, $k_2$, $\mat{K}$ | two kernels, and the matrix of the whole kernel | —, $\mathbb{R}^{N \times N}$ | °C² |
| $s_1$, $s_2$ | size of the season and of the weather | $\mathbb{R}$ | °C |
| $\ell$, $\ell_{\text{slow}}$, $p$ | length of the season on its circle, length of the slow kernel, period | $\mathbb{R}$ | —, year, year |
| $a$, $c$, $x_{\text{Aug}}$ | amplitude, how much it swings, its peak at 0.6 of the year | $\mathbb{R} \to \mathbb{R}$, $\mathbb{R}$, $\mathbb{R}$ | —, —, year |
| $\gvect{\alpha}$, $\vect{k}_*$ | weights, similarities of a new day to the cruises | $\mathbb{R}^{N}$ | 1/°C, °C² |
| $v$, $\sigma_{\varepsilon}$ | variance of a new reading, noise | $\mathbb{R}$ | °C², °C |
| $\gvect{\phi}$ | features | $\mathbb{R} \to \mathbb{R}^{R}$ | °C |
:::

The numbers, the checks and the drawing code are in GeoBench, in [`reports/kern-season-weather/`](https://github.com/jejjohnson/geobench/tree/main/reports/kern-season-weather).
