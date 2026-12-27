---
title: "1.1 · One kernel, read four ways"
subtitle: "Kernel tutorials · what is a kernel?"
short_title: "1.1 One kernel, four readings"
description: "A ship crosses the Gulf Stream and sends 19 temperatures. We draw one curve through them four times: with similarities, with features, with a covariance and with a penalty. The four curves are the same to 14 digits, and each way makes something else easy to see."
label: "kern-readings"
date: "2026-12-27"
keywords: ["kernel", "kernel ridge regression", "RBF", "features", "covariance", "Gaussian process", "RKHS", "representer theorem", "Gulf Stream", "kernellib"]
abbreviations:
  RBF: Radial basis function, the kernel that looks like a bell
  SAMOS: Shipboard Automated Meteorological and Oceanographic System
---

+++ {"part": "abstract"}

A kernel is a function that takes two inputs and gives one number. That is all it is. But people read this number in four different ways: as how alike the two inputs are, as a product of features, as a covariance, and as the price of a rough curve. On this page we take one kernel and 19 temperatures from a ship in the Gulf Stream, and compute the same prediction in all four ways. The curves agree to rounding error. So why do we need four? Because each one makes something obvious that is hard to see in the other three.

+++

(kern-readings-problem)=
## The problem

We have measured something at a few places and want to know it in between. A kernel $k(x, x')$ helps with this. The one we use on this page is the {term}`RBF`:

$$
k(x, x') = s^2 \exp\left( -\frac{(x - x')^2}{2 \ell^2} \right)
$$ (kern-readings-eq-rbf)

It is high if $x$ and $x'$ are close to each other, and falls to zero when they are some lengths $\ell$ apart. But what does the number *mean*? If you open a book on support vector machines, it is a similarity. In a paper on neural networks it is a product of features. In geostatistics it is a covariance, and in a book on splines it comes from a penalty. **Are these four methods, or one?**

### Running example: Across the Gulf Stream

On 7 December 2022 the research ship *Ronald H. Brown* left the warm water south of the Gulf Stream and sailed north towards New England. A thermometer in its hull measured the water all the time. We pretend that the ship only sent a reading every 37 km (20 nautical miles), which is about every two hours. This gives 19 temperatures on 667 km. **Where did the ship cross the edge of the Gulf Stream, and how warm was the water between the readings?**

::::{figure}
:label: fig-kern-readings-crossing

:::{anywidget} figures/readings.mjs
:css: figures/start.css

{
  "figure": "crossing",
  "alt": "On the left a map of the sea between Cape Hatteras and Cape Cod, with 19 dots on a nearly straight line from 35 degrees north to 40.6 degrees north. The first twelve are warm, the last seven cold. On the right the temperature against the distance: about 23 to 25 degrees for 410 km, then 18.9 at the next reading, falling to 13.3 at the end"
}
:::

The 19 readings. Point at one to find it in both pictures.
::::

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Readings | $N$ | 19 | — |
| Distance between two of them |  | 37 | km |
| Coldest, warmest |  | 13.3, 25.2 | °C |
| Mean of the readings | $\bar{y}$ | 20.8 | °C |
| Length and size of the kernel | $\ell$, $s$ | 40, 4 | km, °C |
| Noise of a reading | $\sigma_\varepsilon$ | 0.3 | °C |

We chose the last three by hand, and they stay the same on the whole page. The 0.3 °C is more than the error of the thermometer. It also stands for the small eddies that no curve through these 19 points can know.

The ship measured once per minute, and all 2,221 minutes are in the public archive of the SAMOS programme [@samos2018]. We hide them until [the test](#kern-readings-test).

:::{dropdown} Code: download the crossing

A small text file, without a login.

```python
import csv
import io
import urllib.request

import numpy as np

SHIP = (
    "https://coastwatch.pfeg.noaa.gov/erddap/tabledap/fsuNoaaShipWTEC.csv"
    "?time,latitude,longitude,seaTemperature"
    "&time%3E=2022-12-07T10:00:00Z&time%3C=2022-12-08T23:00:00Z"
)
text = urllib.request.urlopen(SHIP, timeout=600).read().decode()
rows = list(csv.reader(io.StringIO(text)))[2:]  # names and units come first
lat, lon, every_t = np.array([r[1:4] for r in rows], float).T

# km along the track
east = np.diff(lon) * 111.2 * np.cos(np.radians(38))
every_x = np.r_[0, np.cumsum(np.hypot(np.diff(lat) * 111.2, east))]

# one reading every 37.04 km
sent = [abs(every_x - v).argmin() for v in np.arange(0, every_x[-1], 37.04)]
x, y = every_x[sent], every_t[sent]
```
:::

(kern-readings-idea)=
## The idea

**ELI5: guessing how warm the water is.** Four sailors look at the same 19 numbers and want to guess the temperature at a place in between.

- The first one says: "I look at which readings are **like** this place, because they are close. They count most."
- The second one says: "I have a box of **bumps**. I put them next to each other along the track, and make each one higher or lower until their sum fits."
- The third one says: "I have made a thousand such crossings. When it is warm here, it is **usually** warm there too. So I know what goes with these 19 numbers."
- The fourth one says: "Water doesn't jump for no reason. So I take the **calmest** curve that still passes close to the points."

They start to argue who is right. Then they draw their curves on top of each other, and there is only one line. The kernel is what they have in common: how like, which bumps, what usually goes together, what counts as calm. If you say one of these, you have said all four.

:::{prf:algorithm} One prediction, four ways
:label: kern-readings-alg

**Input:** readings $x_n, y_n$, a kernel $k$, a ridge $\lambda$ with $\lambda N = \sigma_\varepsilon^2$. Subtract the mean of $\vect{y}$ first and add it back at the end.

1. **Similarity:** compare all readings with each other and solve for one weight per reading ([Step 1](#kern-readings-step-1)).
2. **Features:** describe each place with $R$ numbers and solve for one weight per feature ([Step 2](#kern-readings-step-2)).
3. **Covariance:** draw many made-up curves and learn from them how the readings predict the rest ([Step 3](#kern-readings-step-3)).
4. **Penalty:** give each curve a price and look for the best trade between price and misfit ([Step 4](#kern-readings-step-4)).

**Output:** the same curve $f$, four times.
:::

(kern-readings-model)=
## The model

:::{prf:assumption} Close places are alike
:label: kern-readings-a1
:enumerator: A1

How alike two places are depends only on their distance along the track, with the same length $\ell$ = 40 km everywhere.
:::

:::{aside}
**A1 breaks** at the edge of the Gulf Stream. There the water changes within 10 km, and on both sides within 100 km or more.
:::

:::{prf:assumption} The readings have a small error of their own
:label: kern-readings-a2
:enumerator: A2

$y_n = \bar{y} + f(x_n) + \varepsilon_n$, and the $\varepsilon_n$ know nothing of each other. They have a standard deviation of $\sigma_\varepsilon$ = 0.3 °C.
:::

:::{aside}
**A2 breaks** if the thermometer drifts. Then the errors of neighbours are the same.
:::

:::{prf:assumption} The kernel is a valid one
:label: kern-readings-a3
:enumerator: A3

For any set of places, the matrix $\mat{K}$ with $K_{nm} = k(x_n, x_m)$ has no negative eigenvalue.
:::

:::{aside}
**A3 breaks** for many functions that look like a good similarity. [Chapter 3](#kern-ch3) has examples.
:::

A3 looks like a detail for mathematicians, but it is the reason why the four ways are one. A matrix with a negative eigenvalue can't be a covariance (some mix of temperatures would have a negative variance), there are no real features for it, and some curves would have a negative price.

(kern-readings-step-1)=
### Step 1: Read it as a similarity

Uses [A1](#kern-readings-a1).

Two places at the same spot have $k = s^2 = 16$ °C². At 40 km it is 9.7, at 80 km 2.2 and at 160 km 0.005. So $k$ says how much one reading has to say about another place. We give each reading a weight $\alpha_n$ and add up:

$$
f(x_*) = \sum_{n=1}^{N} \alpha_n \, k(x_*, x_n), \qquad (\mat{K} + \lambda N \, \mat{I}) \, \gvect{\alpha} = \vect{y} - \bar{y}
$$ (kern-readings-eq-similarity)

This is {term}`kernel ridge regression`. Move the place, and look at which readings do the work:

::::{figure}
:label: fig-kern-readings-similar

:::{anywidget} figures/readings.mjs
:css: figures/start.css

{
  "figure": "similar",
  "alt": "Above, the 19 readings, a smooth curve through them, and a bell of similarity around the chosen place. Readings under the bell are drawn larger. Below, one bar for each reading. In the edge of the Gulf Stream at 435 km the two closest readings add 19 degrees and take away 20, and further ones add or take away about 5. Everything beyond 150 km adds nothing"
}
:::

Computed in your browser. In the edge of the current, at 435 km, large bars cancel each other.
::::

Two things that we can see here. A place that is far from all readings is like none of them, so all bars go to zero and the prediction falls back to the mean. And the bars are not shares of 100 %. Some of them are negative. **So this is not a weighted average of the readings.** The solve has already taken into account that neighbours say almost the same thing, and what remains are the differences. (If you want the plain average, it has its own page in [chapter 5](#kern-ch5).)

**Numbers check.** At 435 km the bars add up to −0.31 °C, and with the mean of 20.82 °C we get 20.5 °C. The neighbours at 407 and 444 km have 25.2 and 18.9 °C ✓.

**What it makes obvious: the inputs can be anything.** Nothing in [Eq. %s](#kern-readings-eq-similarity) asks what an $x$ is. We only need a number for each pair. So the inputs can be whole profiles, spectra, graphs or places on a globe.

:::{dropdown} Code: one weight per reading

```python
import jax
import jax.numpy as jnp
import kernellib as kl

jax.config.update("jax_enable_x64", True)

N, ell, size, noise = len(x), 40.0, 4.0, 0.3
X, level = jnp.asarray(x)[:, None], y.mean()
z = jnp.asarray(y - level)
new = jnp.linspace(0, x[-1], 1351)[:, None]

rbf = kl.RBF(variance=size**2, lengthscale=ell)
ridge = noise**2 / N  # λ, so that λN is the variance of the noise

# by hand
alpha = jnp.linalg.solve(rbf(X, X) + ridge * N * jnp.eye(N), z)
similar = rbf(new, X) @ alpha

# today (kernellib)
fit = kl.KRR(rbf, regularization=ridge).fit(X, z)
assert abs(fit.predict(new) - similar).max() < 1e-12
```
:::

(kern-readings-step-2)=
### Step 2: Read it as a product of features

Uses [A3](#kern-readings-a3).

Now we describe each place with $R$ numbers, its **features** $\gvect{\phi}(x)$, and fit a straight line in these numbers. For the RBF we can take bumps that stand next to each other along the track, at the places $u_r$ with a spacing $h$:

$$
\phi_r(x) = s \sqrt{h} \left( \frac{2}{\pi \ell^2} \right)^{1/4} \exp\left( -\frac{(x - u_r)^2}{\ell^2} \right), \qquad k(x, x') \approx \sum_{r=1}^{R} \phi_r(x) \, \phi_r(x')
$$ (kern-readings-eq-bumps)

The product of two bumps is again a bump, and the sum over all $u_r$ gives us the kernel back. The smaller $h$, the better, and in the limit there are infinitely many of them. With the $N \times R$ table $\gmat{\Phi}$ of all features at all readings, the ridge regression is

$$
f(x_*) = \gvect{\phi}(x_*)^\top \vect{w}, \qquad (\gmat{\Phi}^\top \gmat{\Phi} + \lambda N \, \mat{I}) \, \vect{w} = \gmat{\Phi}^\top (\vect{y} - \bar{y})
$$ (kern-readings-eq-features)

::::{figure}
:label: fig-kern-readings-bumps

:::{anywidget} figures/readings.mjs
:css: figures/start.css

{
  "figure": "bumps",
  "alt": "Above, thin purple bumps of different heights along the track, and their thick sum. The sum runs close to the curve from the kernel. Below, the kernel that these bumps make at one place, on top of the exact one. With a bump every 40 km the kernel looks right already, but the curve is still up to 0.37 degrees off. With one every 10 km both are the same"
}
:::

Computed in your browser. Make the spacing 60 km, then 40, then 20.
::::

Look at 40 km. The kernel below looks perfect already, but the curve is still off by 0.37 °C in some places. The readings are close to each other compared to $\ell$, so the weights are large and cancel, and a small error in the kernel becomes a larger one in the curve.

Why are the two solves the same? In the first one we have $\mat{K} = \gmat{\Phi} \gmat{\Phi}^\top$, and then there is an identity that is true for any table $\gmat{\Phi}$ and any $c > 0$:

$$
\gmat{\Phi}^\top (\gmat{\Phi} \gmat{\Phi}^\top + c \, \mat{I})^{-1} = (\gmat{\Phi}^\top \gmat{\Phi} + c \, \mat{I})^{-1} \gmat{\Phi}^\top
$$ (kern-readings-eq-push)

(Multiply by the bracket on each side, and both sides become $\gmat{\Phi}^\top \gmat{\Phi} \gmat{\Phi}^\top + c \, \gmat{\Phi}^\top$.) So $\vect{w} = \gmat{\Phi}^\top \gvect{\alpha}$, and **we can choose between $N$ unknowns and $R$ unknowns.** This is all there is to the {term}`kernel trick`.

**Numbers check.** At $x = x'$ the sum has to give $s^2$. It is $s^2 h \sqrt{2 / \pi} / \ell \cdot \sum_r e^{-2 (x - u_r)^2 / \ell^2}$. The sum of a bell on a grid is its area over the spacing, $\ell \sqrt{\pi / 2} / h$. Multiply, and only $s^2$ = 16 °C² is left ✓.

**What it makes obvious: the cost.** Here we have 19 readings and 115 bumps, so similarities are cheaper. With a million readings and 500 features it is the other way round. Most of [chapter 17](#kern-ch17) comes from this.

:::{dropdown} Code: one weight per bump

```python
def bumps(spacing):
    centres = jnp.arange(-6 * ell, x[-1] + 6 * ell, spacing)
    height = size * jnp.sqrt(spacing) * (2 / jnp.pi / ell**2) ** 0.25
    return lambda p: height * jnp.exp(-(((p[0] - centres) / ell) ** 2))


phi = bumps(10.0)
P, P_new = jax.vmap(phi)(X), jax.vmap(phi)(new)
R = P.shape[1]  # 115
w = jnp.linalg.solve(P.T @ P + ridge * N * jnp.eye(R), P.T @ z)
featured = P_new @ w
assert abs(featured - similar).max() < 1e-12

# today (kernellib): any features as a kernel
built = kl.FeatureKernel(phi)
assert abs(built(X, X) - rbf(X, X)).max() < 1e-12
also = kl.KRR(built, regularization=ridge).fit(X, z).predict(new)
assert abs(also - similar).max() < 1e-12
```
:::

(kern-readings-step-3)=
### Step 3: Read it as a covariance

Uses [A2](#kern-readings-a2) and [A3](#kern-readings-a3).

Now we think of the curve as something random. Before we see any reading, many curves are possible, and the kernel says how the temperatures at two places vary together:

$$
\mathrm{cov}\left( f(x), f(x') \right) = k(x, x')
$$ (kern-readings-eq-covariance)

With this we can make up as many crossings as we like. In each of them we know everything, the 19 readings and the rest. So we can simply learn from them how to get from the one to the other, with least squares, as if they were an archive of old cruises. Then we put in the 19 real numbers.

::::{figure}
:label: fig-kern-readings-oceans

:::{anywidget} figures/readings.mjs
:css: figures/start.css

{
  "figure": "oceans",
  "alt": "On the left five made-up crossings as thin green waves, and a thick green curve that passes through the 19 real readings. On the right each made-up crossing is one dot: its temperature at the chosen place against its temperature at the nearest reading. The dots lie along a line. With 100 crossings the thick curve is a few tenths of a degree away from the one with similarities, with some thousands less than a tenth"
}
:::

Computed in your browser. Draw some thousand more, and watch the difference become smaller.
::::

No solve with a kernel here, only made-up data and a regression. With 100 crossings the curve is up to about 0.3 °C off, with 10,000 about 0.03 °C, and with 100,000 about 0.01 °C. A hundred times more crossings give one more digit, as always when we average.

With infinitely many crossings, the products in this regression become covariances. The readings among themselves have $\mat{K} + \sigma_\varepsilon^2 \mat{I}$, and the readings with the new place have the vector $\vect{k}_*$ with entries $k(x_n, x_*)$. So the coefficients are $(\mat{K} + \sigma_\varepsilon^2 \mat{I})^{-1} \vect{k}_*$, and we have the same formula as in [Step 1](#kern-readings-step-1), with

$$
\lambda N = \sigma_\varepsilon^2
$$ (kern-readings-eq-ridge)

The ridge is not just a knob. **It is the variance of the noise.** And a regression also has a residual, which tells us how wrong the prediction $\hat{f}(x_*)$ is on average over all made-up crossings:

$$
\mathbb{E}\left[ \left( f(x_*) - \hat{f}(x_*) \right)^2 \right] = k(x_*, x_*) - \vect{k}_*^\top (\mat{K} + \sigma_\varepsilon^2 \mat{I})^{-1} \vect{k}_*
$$ (kern-readings-eq-variance)

Its square root is our error bar. For the curve and for this average error, the covariances are enough. If the made-up crossings are also Gaussian, then we have a {term}`Gaussian process`, and the same number is the variance of $f(x_*)$ *given our 19 readings*. [pyrox has a whole series on it](https://jejjohnson.github.io/pyrox/gp-start/).

**What it makes obvious: the error bar.** Similarities, bumps and prices all give a curve, but none of them tells you by itself how wrong it is.

:::{dropdown} Code: made-up crossings, and the error bar

```python
few = new[::25]
every = jnp.concatenate([X, few])
values, vectors = jnp.linalg.eigh(rbf(every, every))
root = vectors * jnp.sqrt(jnp.maximum(values, 0))

keys = jax.random.split(jax.random.key(0))
made = jax.random.normal(keys[0], (100_000, len(every))) @ root.T
seen = made[:, :N] + noise * jax.random.normal(keys[1], (100_000, N))
learned = jnp.linalg.solve(seen.T @ seen, seen.T @ made[:, N:])
drawn = z @ learned
print(abs(drawn - similar[::25]).max())  # about 0.01 °C

# the error bar, with the exact covariances
k_new = rbf(X, new)
solved = jnp.linalg.solve(rbf(X, X) + noise**2 * jnp.eye(N), k_new)
sd = jnp.sqrt(size**2 - (k_new * solved).sum(0))
```
:::

(kern-readings-step-4)=
### Step 4: Read it as a penalty

Uses [A3](#kern-readings-a3).

The last way doesn't start with the readings, but with all curves that we could draw. Each curve gets a price, its squared **norm** ${\Vert f \Vert}_k^2$. Calm curves are cheap and wild ones are expensive. Then we want a curve that is cheap *and* close to the readings:

$$
\min_f \; \frac{1}{N} \sum_{n=1}^{N} \left( y_n - \bar{y} - f(x_n) \right)^2 + \lambda \, {\Vert f \Vert}_k^2
$$ (kern-readings-eq-penalty)

What does the RBF charge? We write $f$ as a sum of waves, $f(x) = \sum_j a_j \cos \omega_j x + b_j \sin \omega_j x$. We put the track on a ring of length $L$ = 1,200 km so that whole waves fit in, and it is so long that the ends don't notice each other. Then each wave has its own price $c_j$, and there is nothing else:

$$
{\Vert f \Vert}_k^2 = \sum_{j} c_j \, (a_j^2 + b_j^2), \qquad c_j = \frac{L}{2 \, s^2 \ell \sqrt{2 \pi}} \, e^{\omega_j^2 \ell^2 / 2}, \qquad \omega_j = \frac{2 \pi j}{L}
$$ (kern-readings-eq-price)

(For the constant, $j = 0$, it is twice as much.) So this is a ridge regression on 81 waves, where each wave has its own ridge.

**Numbers check.** The factor in front is $1200 / (2 \cdot 16 \cdot 40 \cdot 2.51)$ = 0.37 per °C². For a wave of 200 km ($j$ = 6) the exponential is 2.2, so 1 °C² costs 0.8. For 100 km it costs 9, for 75 km about 100, and for 50 km more than 100,000. **The RBF forbids short waves almost completely** ✓.

::::{figure}
:label: fig-kern-readings-prices

:::{anywidget} figures/readings.mjs
:css: figures/start.css

{
  "figure": "prices",
  "alt": "Above, the best curve through the readings. Below on the left, its misfit against its price: a line that falls steeply, with a dot for the chosen noise. With little noise the curve goes through every reading and costs 14. With 10 degrees of noise it is almost flat and costs less than 1. Below on the right, the price of a wave against its length, which rises from below 1 to a million for the shortest"
}
:::

Computed in your browser. The noise is the ridge, $\sigma_\varepsilon^2 = \lambda N$. Move it from one end to the other.
::::

But we looked among sums of 81 waves, and in truth there are infinitely many curves. How can 19 similarities be enough? Because of the {term}`representer theorem` [@kimeldorf1970]. Take any curve, and split it into a part that is a sum of $\alpha_n k(\cdot, x_n)$ and a rest that is zero at all readings. The rest doesn't change the misfit, but it costs something. So the best curve has no rest. For such a sum the price is easy to compute:

$$
{\Vert f \Vert}_k^2 = \gvect{\alpha}^\top \mat{K} \gvect{\alpha}
$$ (kern-readings-eq-norm)

Here it is 13.1, with the weights of [Step 1](#kern-readings-step-1) as well as with the prices of the waves.

**What it makes obvious: what the kernel forbids.** And also what a different penalty would do. If we charge for the squared slope, $\int f'(x)^2 \, dx$, instead, then the cheapest curve through all readings is the one that you get with a ruler: straight lines from dot to dot. This is a kernel method too, and its kernel is $\min(x, x')$. We will need it in a moment.

:::{dropdown} Code: a price for each wave, and straight lines as a kernel

```python
ring, J = 1200.0, 40
j = jnp.arange(J + 1)
omega = 2 * jnp.pi * j / ring
price = ring / (size**2 * ell * jnp.sqrt(2 * jnp.pi))
price = price * jnp.exp(0.5 * (omega * ell) ** 2) / jnp.where(j == 0, 1, 2)
price = jnp.concatenate([price, price[1:]])


def waves(p):
    angle = p * omega
    return jnp.concatenate([jnp.cos(angle), jnp.sin(angle[:, 1:])], 1)


B = waves(X)
c = jnp.linalg.solve(B.T @ B + ridge * N * jnp.diag(price), B.T @ z)
priced = waves(new) @ c
assert abs(priced - similar).max() < 1e-12

# the same price from both sides, 13.1
norm = alpha @ rbf(X, X) @ alpha
assert abs(price @ c**2 - norm) < 1e-9

# straight lines: min(x, x') is what kernellib calls the distance kernel.
# The track starts far from zero, so that the level is free
far = 1e5
ruler = kl.Distance()
weight = jnp.linalg.solve(ruler(X + far, X + far), jnp.asarray(y))
lines = ruler(new + far, X + far) @ weight
assert abs(lines - np.interp(new[:, 0], x, y)).max() < 0.02
```
:::

(kern-readings-solved)=
### Running example: Four curves, one line

We put all four on top of each other. You would only see one line, so we look at their differences instead:

::::{figure}
:label: fig-kern-readings-agree

:::{anywidget} figures/readings.mjs
:css: figures/start.css

{
  "figure": "agree",
  "alt": "Three lines on a logarithmic scale, the difference of features, simulated crossings and penalty from the curve with similarities. With little effort all are around a degree. At effort 5 features and penalty are at ten to the minus 14 degrees, which is rounding error, and the simulated crossings are at a few thousandths"
}
:::

Effort is the number of bumps, waves or made-up crossings. At 5 two of the three are at rounding error.
::::

| Way | Unknowns | Largest difference from the first |
|:--|--:|--:|
| Similarity | 19 weights | — |
| Features, a bump every 30 km | 39 | 0.02 °C |
| Features, a bump every 10 km | 115 | 1 × 10⁻¹⁴ °C |
| Penalty, 20 waves | 41 | 0.001 °C |
| Penalty, 40 waves | 81 | 1 × 10⁻¹⁴ °C |
| Covariance, 100,000 made-up crossings | 19 per place | 0.01 °C |
| Covariance, exact | 19 per place | 0, it is the same formula |

**It is one prediction, and four languages for it.** The curve falls below 20 °C at 438 km, which is our guess for the edge of the Gulf Stream.

(kern-readings-test)=
### Running example: Ask the ship

Four ways that agree with each other can still all be wrong. So now we look at the 2,221 minutes that we have hidden:

::::{figure}
:label: fig-kern-readings-test

:::{anywidget} figures/readings.mjs
:css: figures/start.css

{
  "figure": "test",
  "alt": "Above, the temperature of every minute as an orange line, and the predicted blue curve with a band. The orange line drops at the edge of the current within a few kilometres, faster than the curve. It wiggles by half a degree everywhere. Below, the typical error for 37 starting points: the kernel and straight lines overlap around 0.57 degrees, the nearest reading is worse at 0.72"
}
:::

Computed in your browser. Move the first reading, and the other 18 move too. Then try a length of 20 km or 80 km.
::::

One set of 19 places can be lucky. So we also moved the first reading by 1, 2, … 36 km, and took the mean over the 37 tests:

| Method | Typical error, mean of 37 | Best, worst |
|:--|--:|--:|
| RBF, 40 km | 0.58 °C | 0.48, 0.71 |
| Straight lines | 0.56 °C | 0.43, 0.65 |
| Nearest reading | 0.72 °C | 0.47, 0.88 |

- **The RBF is not better than a ruler.** Both are kernel methods, and they only differ in what they charge for. The penalty tells us why the ruler is fine here: the real water has sharp edges, and the RBF forbids them. Choosing the kernel is the subject of [chapter 2](#kern-ch2).
- **The ship crossed 20 °C at 430 km, and we said 438.** The real edge is steeper than a kernel with 40 km allows. Within 60 km of it the error is 0.99 °C, and elsewhere 0.43 °C.
- **The band holds 90 % of the minutes**, where two standard deviations should hold 95 %. But the ones outside are not spread evenly. They sit at the edge.

(kern-readings-cost)=
## What it costs

| Way | Table | Solve | For $N$ = 10⁵, $R$ = 10³ |
|:--|:--|:--|:--|
| Similarity, covariance | $N^2$ | $N^3 / 3$ | 80 GB, 3 × 10¹⁴ operations |
| Features, penalty | $N R$ | $N R^2 + R^3 / 3$ | 0.8 GB, 10¹¹ operations |

With 19 readings all of it takes less than a millisecond. For many readings the languages aren't equal any more, although the answer is. [Part V](#kern-part-5) is about this.

(kern-readings-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#kern-readings-a1), one length everywhere | there is a front | large errors in one place only, and waves next to it | a kernel for rough curves, or [a length that changes](#kern-ch12) |
| [A1](#kern-readings-a1), the length is right | $\ell$ is much too short or too long | with 10 km the curve falls to the mean between readings, with 120 km it misses the edge | [choose it](#kern-ch3) from the data |
| [A2](#kern-readings-a2), errors of their own | the thermometer drifts | a curve that follows the errors | put the drift into the kernel as a second term |
| [A3](#kern-readings-a3), a valid kernel | a similarity made up by hand | negative variances, a solve that fails | [test it](#kern-ch3), or build it from valid parts |

(kern-readings-which)=
## Which one to use

You always compute the same thing, so take the language in which your question is easy.

| Your question | Think of the kernel as | Because |
|:--|:--|:--|
| My inputs aren't numbers. Can I still do this? | a similarity | only pairs are compared |
| It has to run on ten million pixels | features | the unknowns don't grow with $N$ |
| My model is a network, where is its kernel? | features | its last layer *is* $\gvect{\phi}$ |
| How sure am I? Where should I measure next? | a covariance | there is an error bar, and it doesn't need the readings |
| What does $\lambda$ mean? | a covariance | $\lambda N$ is the variance of the noise |
| Why does my curve overshoot? | a penalty | look at what is expensive |
| I know the physics as an equation | a penalty | charge for breaking it |

In kernellib, `KRR` computes the first way, `FeatureKernel` turns any features into a kernel, and error bars are the job of [pyrox-gp](https://jejjohnson.github.io/pyrox/).

(kern-readings-chapter)=
## The rest of the chapter

Here we did one thing (predict) with one kernel, and looked at it from four sides. The [second half of chapter 1](#kern-ch1) turns this around. It takes one kernel matrix, and does four different things with it: average, solve, decompose and differentiate. More on how the four languages belong together is in @kanagawa2018, and where the penalty comes from is in @aronszajn1950.

(kern-readings-reference)=
## Words and symbols

:::{glossary}
RBF
: The kernel $s^2 \exp(-(x - x')^2 / 2 \ell^2)$. It is also called Gaussian or squared exponential kernel.

Kernel ridge regression
: Ridge regression that has one weight per reading instead of one per feature. It only needs the kernel between pairs.

Kernel trick
: Replace each product of features by a kernel. Then the features never have to be written down, and there can be infinitely many.

Gaussian process
: A random curve whose values at any set of places are Gaussian together. The kernel is its covariance.

Representer theorem
: The best curve for a misfit plus an increasing function of the norm is always a sum of kernels at the readings.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$, $R$ | readings, features | — | — |
| $x_n$, $x_*$ | place of a reading, a new place | $\mathbb{R}$ | km |
| $y_n$, $\bar{y}$ | temperature, mean of the readings | $\mathbb{R}$ | °C |
| $f$ | the curve, without the mean | $\mathbb{R} \to \mathbb{R}$ | °C |
| $k$, $\ell$, $s$ | kernel, its length and size | —, $\mathbb{R}$, $\mathbb{R}$ | °C², km, °C |
| $\mat{K}$, $\vect{k}_*$ | kernel between readings, and with the new place | $\mathbb{R}^{N \times N}$, $\mathbb{R}^{N}$ | °C² |
| $\gvect{\alpha}$ | one weight per reading | $\mathbb{R}^{N}$ | 1/°C |
| $\sigma_\varepsilon$, $\lambda$ | noise of a reading, ridge $\sigma_\varepsilon^2 / N$ | $\mathbb{R}$ | °C, °C² |
| $\gvect{\phi}$, $\gmat{\Phi}$, $\vect{w}$ | features, their table, their weights | $\mathbb{R}^{R}$, $\mathbb{R}^{N \times R}$, $\mathbb{R}^{R}$ | °C, °C, — |
| $u_r$, $h$ | place of a bump, spacing | $\mathbb{R}$ | km |
| $a_j$, $b_j$, $\omega_j$, $c_j$ | height of a wave, its frequency, its price | $\mathbb{R}$ | °C, °C, 1/km, 1/°C² |
| $L$ | length of the ring | $\mathbb{R}$ | km |
| ${\Vert f \Vert}_k^2$ | the price of the curve | $\mathbb{R}$ | — |
:::

The numbers, the checks and the drawing code are in GeoBench, in [`reports/kern-gulf-stream/`](https://github.com/jejjohnson/geobench/tree/main/reports/kern-gulf-stream).
