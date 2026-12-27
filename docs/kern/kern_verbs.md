---
title: "1.2 · One matrix, four verbs"
subtitle: "Kernel tutorials · what is a kernel?"
short_title: "1.2 One matrix, four verbs"
description: "We take 597 water bottles from off California and compute one kernel matrix between them. Then we do four things with it. The average says that the water changed between 2012 and 2015, the solve predicts nitrate, the decomposition finds the kinds of water, and the derivative says what a degree of warming does."
label: "kern-verbs"
date: "2026-12-27"
keywords: ["kernel", "kernel matrix", "kernel ridge regression", "kernel PCA", "maximum mean discrepancy", "kernel density", "sensitivity", "nitrate", "California Current", "kernellib"]
abbreviations:
  RBF: Radial basis function, the kernel that looks like a bell
  MMD: Maximum mean discrepancy, the distance between two averages of features
  PCA: Principal component analysis
  CalCOFI: California Cooperative Oceanic Fisheries Investigations
---

+++ {"part": "abstract"}

There are hundreds of kernel methods with long names. But almost all of them do the same thing first: they compare each sample with each other one, and write the answers into a square table, the kernel matrix. Then they do one of four things with it. They average it, solve with it, decompose it, or differentiate the result. On this page we build one table for 597 water bottles from the sea off California, and do all four, with a few lines each. Each verb answers another question about the same water. The page is also a map of the whole series, because every later chapter opens up one of these four.

+++

(kern-verbs-problem)=
## The problem

On [the last page](#kern-readings) we used a kernel for one thing, a prediction, and read it in four ways. Now we turn this around. We read the kernel in one way only, as "how alike", and ask **what else can we do with it?**

### Running example: What is in the water?

Since 1949, ships of the CalCOFI programme go up and down the same lines off southern California. At each station they lower a ring of bottles into the sea, close them at different depths, and measure what is inside. We take two cruises from the World Ocean Database [@wod2023], one from autumn 2012 and one from autumn 2015. The second one was a strange year. The sea was very warm, first from a marine heatwave and then from a strong El Niño [@jacox2016].

For each bottle we look at three numbers: the temperature, the salinity and the nitrate. Temperature and salinity say where the water comes from. Oceanographers draw one against the other and call it a **T-S diagram**. Nitrate is food for algae. They eat it in the light near the surface, and it comes back from the deep.

::::{figure}
:label: fig-kern-verbs-bottles

:::{anywidget} figures/verbs.mjs
:css: figures/start.css

{
  "figure": "bottles",
  "alt": "On the left a map of about 70 stations on lines off southern California. On the right a T-S diagram with one dot for each bottle: warm water of 15 to 20 degrees with little salt and no nitrate at the top, and a narrow tail to cold, salty water with 35 micromoles of nitrate per kilogram at the bottom right. In 2015 the warm part reaches 22 degrees and spreads to fresher water"
}
:::

The two cruises. Point at a bottle to see all bottles from its station.
::::

We have four questions:

1. **Was the water of 2015 other water than that of 2012?**
2. **Can we predict nitrate from temperature and salinity?** Thermometers are cheap, and bottles are not.
3. **How many kinds of water are there?**
4. **What does one degree of warming do to nitrate?**

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Bottles for the matrix (37 stations of 2012) | $N$ | 597 | — |
| Hidden bottles (the other 38 stations) |  | 610 | — |
| Bottles of 2015 (66 stations) |  | 1,054 | — |
| Temperature, mean and spread |  | 12.0 ± 4.0 | °C |
| Salinity, mean and spread |  | 33.68 ± 0.34 | — |
| Nitrate, lowest and highest |  | 0, 40 | µmol/kg |

We always hide whole stations, not single bottles. Two bottles from the same ring are 20 m apart and nearly the same water, so it would be too easy to guess one from the other.

:::{dropdown} Code: download the bottles

This reads 90 MB and 68 MB, without a login. It needs the package `netCDF4`.

```python
import urllib.request

import netCDF4
import numpy as np

WOD = "https://www.ncei.noaa.gov/data/oceans/ncei/wod/{0}/wod_osd_{0}.nc"
CRUISES = {2012: "US035485", 2015: "US038095"}
COLUMNS = "z", "Temperature", "Salinity", "Nitrate"


def cruise(year):
    """Station, temperature, salinity and nitrate of each bottle above 500 m."""
    raw = urllib.request.urlopen(WOD.format(year), timeout=600).read()
    rows = []
    with netCDF4.Dataset("memory", memory=raw) as nc:
        get = lambda name: np.ma.filled(nc[name][:].astype(float), np.nan)
        name = netCDF4.chartostring(nc["WOD_cruise_identifier"][:])
        size = {c: np.nan_to_num(get(f"{c}_row_size")).astype(int) for c in COLUMNS}
        first = {c: np.r_[0, np.cumsum(size[c])] for c in COLUMNS}
        # a flag that isn't zero marks a doubtful value
        good = {
            c: np.where(get(f"{c}_WODflag") == 0, get(c), np.nan) for c in COLUMNS
        }
    for s in np.flatnonzero(np.char.startswith(name, CRUISES[year])):
        n = size["z"][s]
        if all(size[c][s] == n for c in COLUMNS):
            z, *rest = (good[c][first[c][s] : first[c][s] + n] for c in COLUMNS)
            block = np.column_stack([np.full(n, s), *rest])
            rows.append(block[np.isfinite(z + block.sum(1)) & (z <= 500)])
    return np.concatenate(rows)


water, later = cruise(2012), cruise(2015)

# half of the stations of 2012 are hidden
stations = np.unique(water[:, 0])
np.random.default_rng(0).shuffle(stations)
mine = np.isin(water[:, 0], stations[: len(stations) // 2])

middle, spread = water[mine, 1:3].mean(0), water[mine, 1:3].std(0)
scaled = lambda rows: (rows[:, 1:3] - middle) / spread
X, y = scaled(water[mine]), water[mine, 3]
X_hidden, y_hidden = scaled(water[~mine]), water[~mine, 3]
X_later, y_later = scaled(later), later[:, 3]
```
:::

(kern-verbs-idea)=
## The idea

**ELI5: a table of who is like whom.** You have a class of 30 children, and you write down for each pair how much alike they are, from 0 to 1. Now you have a table with 30 rows and 30 columns, and nothing else. What can you do with it?

- You can take the **mean** of a row. It says whether this child is typical or special. And if you compare your class with another one, you can see whether they are different.
- You can **solve** a puzzle. You know the shoe size of all 30, and a new child comes in. It is very like Ana and a bit like Ben, so you make a good guess.
- You can **sort** the table into groups. You find that most of it comes from two or three things, for example age, and who plays football.
- You can **wiggle**. If the new child was one year older, how would your guess change?

You never look at the children again, only at the table. So if someone gives you a table for songs, for stars or for water bottles, you can do the same four things.

:::{prf:algorithm} One matrix, four verbs
:label: kern-verbs-alg

**Input:** samples $\vect{x}_1, \ldots, \vect{x}_N$, a kernel $k$, and for some questions a number $y_n$ for each sample.

1. Compute $\mat{K}$ with $K_{nm} = k(\vect{x}_n, \vect{x}_m)$ ([the matrix](#kern-verbs-matrix)).
2. **Average** its rows: how common is this sample, and are two groups the same? ([Step 1](#kern-verbs-step-1))
3. **Solve** $(\mat{K} + \lambda N \mat{I}) \gvect{\alpha} = \vect{y}$: what is $y$ somewhere else? ([Step 2](#kern-verbs-step-2))
4. **Decompose** $\mat{K} = \mat{U} \gmat{\Gamma} \mat{U}^\top$: what is it made of? ([Step 3](#kern-verbs-step-3))
5. **Differentiate** the result of 2 or 3: what matters? ([Step 4](#kern-verbs-step-4))

**Output:** a density or a test, a prediction, a few new coordinates, or a slope.
:::

(kern-verbs-model)=
## The model

:::{prf:assumption} Alike means close in temperature and salinity
:label: kern-verbs-a1
:enumerator: A1

We divide both by their spread over the $N$ bottles, and use the [RBF](#kern-readings-eq-rbf) with $s$ = 1 and $\ell$ = 0.7. This is 2.8 °C or 0.24 in salinity.
:::

:::{aside}
**A1 breaks** when something else matters too. The kernel doesn't know the year, the depth or the light.
:::

:::{prf:assumption} Stations are independent, bottles are not
:label: kern-verbs-a2
:enumerator: A2

Two stations of one cruise tell us different things. Two bottles of one station don't.
:::

:::{aside}
**A2 breaks** a bit between neighbours. Close to the coast the stations are only 20 km apart.
:::

Why do we need the spread? A kernel only sees distances. Without it, one degree would be the same distance as one unit of salinity, and so all salinities of this sea would be the same water. **What we call "alike" is our choice**, and [chapter 2](#kern-ch2) is about how to make it.

(kern-verbs-matrix)=
### The matrix

Now we compute the 597 × 597 numbers. After this we don't need the bottles any more.

::::{figure}
:label: fig-kern-verbs-matrix

:::{anywidget} figures/verbs.mjs
:css: figures/start.css

{
  "figure": "matrix",
  "alt": "On the left the kernel matrix, with the bottles sorted from warm to cold: a broad blue band along the diagonal, with a dense block of cold bottles at the lower right. On the right the T-S diagram, coloured by one row of the matrix. The colours fade with the distance from the chosen bottle"
}
:::

Computed in your browser. Move over the matrix, or over the bottles.
::::

Each row is one bottle and asks all others "how like me are you?". The table is symmetric, it has ones on the diagonal, and no row knows what the numbers mean.

:::{dropdown} Code: the matrix

```python
import jax
import jax.numpy as jnp
import kernellib as kl

jax.config.update("jax_enable_x64", True)

rbf = kl.RBF(variance=1.0, lengthscale=0.7)
X, y, X_hidden, X_later = map(jnp.asarray, (X, y, X_hidden, X_later))
K = rbf(X, X)
N = len(y)
```
:::

(kern-verbs-step-1)=
### Step 1: Average it

Uses [A2](#kern-verbs-a2).

The mean similarity of some water $\vect{x}$ to all bottles is

$$
\hat{\mu}(\vect{x}) = \frac{1}{N} \sum_{n=1}^{N} k(\vect{x}, \vect{x}_n)
$$ (kern-verbs-eq-average)

It is high where we have many bottles, and zero where there are none. If we divide by the volume under one bell, $2 \pi \ell^2$, then it is a probability density, the {term}`kernel density estimate`. So the simplest thing that we can do with the table already gives us a smooth histogram without bins.

Now we take one average for each year, and subtract. Here we use all bottles of both cruises, 1,207 and 1,054, because nothing has to be hidden. Where the difference is positive, there was more of this water in 2015. To get a single number, we compare the two groups with themselves and with each other:

$$
\mathrm{MMD}^2 = \overline{k(\text{2012}, \text{2012})} + \overline{k(\text{2015}, \text{2015})} - 2 \, \overline{k(\text{2012}, \text{2015})}
$$ (kern-verbs-eq-mmd)

The bar is the mean over all pairs. If both groups are the same water, then all three are equal and we get zero. This is the {term}`maximum mean discrepancy` [@gretton2012mmd].

::::{figure}
:label: fig-kern-verbs-average

:::{anywidget} figures/verbs.mjs
:css: figures/start.css

{
  "figure": "average",
  "alt": "On the left the difference of the two averages on the T-S diagram: more water of 15 to 23 degrees with salinity below 33.5 in 2015, and less water of 10 to 16 degrees with salinity around 33.6. On the right a histogram of the distance for 1,000 random shuffles, all below 0.013. The real distance, 0.034, is far to the right. The distance between two halves of 2012 lies in the middle of the shuffles"
}
:::

The averages are computed in your browser. Orange is water that 2015 had more of.
::::

But the number is never exactly zero, because each cruise has other bottles. Is 0.034 much? We mix the stations of both years, make two random groups out of them, and compute it again. In 5,000 such shuffles the largest value is 0.013. **So the water of 2015 was different, and this is not chance.** It was warmer and fresher. As a check we split 2012 into its two halves. This gives 0.001, and 91 % of the shuffles give more. So here the test finds no difference, as it should be.

**The trap.** If we shuffle single bottles and not stations, then 95 % of the values are below 0.003. With stations it is 0.005. So with bottles, we would find "differences" between two groups of stations that are none. The table doesn't know that bottles from one ring belong together. We have to know it.

*This verb in the series:* [chapter 8](#kern-ch8) (are two things related?) and [chapter 10](#kern-ch10) (are two groups the same?).

:::{dropdown} Code: two averages and their distance

```python
X_first = jnp.asarray(scaled(water))  # all of 2012

# by hand
within = rbf(X_first, X_first).mean() + rbf(X_later, X_later).mean()
gap = within - 2 * rbf(X_first, X_later).mean()  # 0.034

# today (kernellib)
assert abs(kl.mmd_squared(rbf, X_first, X_later) - gap) < 1e-12
kde = kl.KernelDensity(rbf).fit(X_first)
typical = rbf(X, X_first).mean(1) / (2 * jnp.pi * 0.7**2)
assert abs(kde.density(X) - typical).max() < 1e-12

# shuffle whole stations: sum the matrix over the pairs of stations first
names = np.r_[water[:, 0], later[:, 0] + 1e6]
station = np.unique(names, return_inverse=True)[1]
member = np.eye(station.max() + 1)[station]
both = jnp.concatenate([X_first, X_later])
pairs, bottles = member.T @ np.asarray(rbf(both, both)) @ member, member.sum(0)


def distance(flag):
    u = flag / (bottles @ flag) - (1 - flag) / (bottles @ (1 - flag))
    return u @ pairs @ u


flag = (np.arange(len(bottles)) < len(stations)).astype(float)
assert abs(distance(flag) - gap) < 1e-12
rng = np.random.default_rng(1)
shuffled = [distance(rng.permutation(flag)) for _ in range(5000)]
print(max(shuffled))  # 0.013
```

`kl.permutation_test` does this too, but it shuffles single rows.
:::

(kern-verbs-step-2)=
### Step 2: Solve with it

Uses [A1](#kern-verbs-a1).

Now we also have a number for each bottle, the nitrate $y_n$. This is the [kernel ridge regression](#kern-readings-step-1) from the last page, only that $\vect{x}$ has two numbers now:

$$
(\mat{K} + \lambda N \, \mat{I}) \, \gvect{\alpha} = \vect{y} - \bar{y}, \qquad f(\vect{x}) = \bar{y} + \sum_{n=1}^{N} \alpha_n \, k(\vect{x}, \vect{x}_n)
$$ (kern-verbs-eq-solve)

Compare it with [Eq. %s](#kern-verbs-eq-average). It is the same sum over a row, but each bottle has its own weight instead of $1 / N$. **An average asks where the bottles are, and a solve asks what they say.**

::::{figure}
:label: fig-kern-verbs-solve

:::{anywidget} figures/verbs.mjs
:css: figures/start.css

{
  "figure": "solve",
  "alt": "On the left the predicted nitrate for all water in the T-S diagram, high for cold salty water and zero for warm water, with the hidden bottles in matching colours on top. On the right predicted against measured nitrate. The hidden stations of 2012 lie close to the diagonal, with a typical error of 1.03. The bottles of 2015 scatter more, with an error of 1.92"
}
:::

Computed in your browser. Point at a dot that is far from the diagonal. Then change to 2015.
::::

| Typical error, µmol/kg | Hidden stations, 2012 | All of 2015 |
|:--|--:|--:|
| **Kernel, temperature and salinity** | **1.03** | **1.92** |
| Cubic polynomial of both | 1.29 | 2.55 |
| Plane | 2.20 | 3.40 |
| Kernel, temperature only | 2.26 | 2.56 |
| Always the mean | 13.6 | 13.2 |

So a thermometer and a salinity sensor know the nitrate to about 1 µmol/kg, on a scale from 0 to 40. We need both of them. But three years later the same weights are only half as good. Is this because the bottles of 2015 are at new places in the diagram, where we have no data? The averages of [Step 1](#kern-verbs-step-1) can tell. 23 % of the bottles of 2015 are in the thin parts of 2012, where only 5 % of our own bottles are. Their error is 2.2. But in the well-known parts it is still 1.8. So most of it is something else: **the same kind of water had more nitrate than before.** Between 10 and 15 °C, the bottles of 2015 have about 2 µmol/kg more than the prediction. No choice of kernel can repair this, because year isn't an input ([A1](#kern-verbs-a1)).

*This verb in the series:* [chapter 5](#kern-ch5) and most of [Part IV](#kern-part-4).

:::{dropdown} Code: nitrate from the weights

```python
ridge = 1e-4
alpha = jnp.linalg.solve(K + ridge * N * jnp.eye(N), y - y.mean())
nitrate = lambda new: y.mean() + rbf(new, X) @ alpha

# today (kernellib)
fit = kl.KRR(rbf, regularization=ridge).fit(X, y - y.mean())
assert abs(fit.predict(X_hidden) + y.mean() - nitrate(X_hidden)).max() < 1e-9

error = lambda new, truth: float(jnp.sqrt(((nitrate(new) - truth) ** 2).mean()))
print(error(X_hidden, y_hidden), error(X_later, y_later))  # 1.03, 1.92
```

We chose $\ell$ and $\lambda$ by hand. Between $\ell$ = 0.5 and 1 and for $\lambda$ up to 10⁻³ the error at the hidden stations stays between 1.0 and 1.25.
:::

(kern-verbs-step-3)=
### Step 3: Decompose it

Now we forget the nitrate again. The table has 597 × 597 numbers, but bottles are alike in only a few ways. We first take the means of all rows and columns out, $\tilde{\mat{K}} = \mat{H} \mat{K} \mat{H}$ with $\mat{H} = \mat{I} - \frac{1}{N} \vect{1} \vect{1}^\top$, and then split it into its eigenvectors:

$$
\tilde{\mat{K}} = \sum_{j=1}^{N} \gamma_j \, \vect{u}_j \vect{u}_j^\top, \qquad \gamma_1 \ge \gamma_2 \ge \ldots \ge 0
$$ (kern-verbs-eq-decompose)

Each $\vect{u}_j$ has one number per bottle, so it is a new coordinate. This is {term}`kernel PCA` [@scholkopf1998kpca]. A normal PCA can only turn the T-S diagram, because it has two inputs and so two components. Here we get up to 597, and they can be curved.

::::{figure}
:label: fig-kern-verbs-decompose

:::{anywidget} figures/verbs.mjs
:css: figures/start.css

{
  "figure": "decompose",
  "alt": "On the left the bottles, coloured by the first component: negative for the warm water and positive for the cold salty tail. On the right the shares of the components, which fall from 35 percent to almost nothing after 15, and a green curve for how much of each one the solve keeps, near one for the first 15 and near zero after 40"
}
:::

Computed ahead for the 597 bottles. Go through the components, and look how the pattern gets finer.
::::

The first component goes from the warm surface to the cold deep water. The second one bends, so that the water in the middle, at 10 to 15 °C, is on one side and both ends are on the other one. The third one has one more bend, and only the fourth one splits the warm part into more and less salty water. Together the first four hold 77 % of the matrix. But don't look for four "real" kinds of water in them. In this diagram the water is one long bent band, and most of the components are waves along it, with more and more bumps.

**Numbers check.** The first component has never seen nitrate, but its correlation with nitrate is 0.94, and $0.94^2$ = 0.88. So one number for each bottle holds 88 % of the variance of nitrate. With four components it is 96 % ✓.

And here two verbs meet. If we put the pieces into [Eq. %s](#kern-verbs-eq-solve), with the means taken out, then the solve does this:

$$
\hat{\vect{f}} = \bar{y} + \sum_{j=1}^{N} \frac{\gamma_j}{\gamma_j + \lambda N} \, \vect{u}_j \, (\vect{u}_j^\top \vect{y})
$$ (kern-verbs-eq-shrink)

**So solving is decomposing, shrinking and putting together again.** Coordinates with large $\gamma_j$ stay as they are, and those with small ones disappear. This is the green line in the figure. Only 27 of the 597 are kept by more than one half. We have 597 weights, but the fit is only as free as 30 or so numbers. [Chapter 3](#kern-ch3) uses this to say how much a kernel can hold, and [chapter 17](#kern-ch17) to save work.

*This verb in the series:* [chapter 6](#kern-ch6) and [chapter 7](#kern-ch7).

:::{dropdown} Code: the components, and the solve made out of them

```python
centre = jnp.eye(N) - 1 / N
gamma, U = jnp.linalg.eigh(centre @ K @ centre)
gamma, U = gamma[::-1], U[:, ::-1]
share = gamma / gamma.sum()  # 0.35, 0.22, 0.13, 0.08

# today (kernellib): the same, times the root of each eigenvalue
kpca = kl.KernelPCA(rbf, n_components=4).fit(X)
length = jnp.abs((kpca.embedding / jnp.sqrt(gamma[:4]) * U[:, :4]).sum(0))
assert abs(length - 1).max() < 1e-8

# solve = decompose, shrink, put together
kept = gamma / (gamma + ridge * N)
from_parts = U @ (kept * (U.T @ (y - y.mean())))
middle_K = centre @ K @ centre
direct = middle_K @ jnp.linalg.solve(middle_K + ridge * N * jnp.eye(N), y - y.mean())
assert abs(from_parts - direct).max() < 1e-6
print((kept > 0.5).sum())  # 27
```
:::

(kern-verbs-step-4)=
### Step 4: Differentiate it

The solve gave us a function $f$ of temperature and salinity. It is a sum of bells, and we know the slope of a bell. So we get the slope of $f$ with the same weights and one more table:

$$
\nabla f(\vect{x}) = \sum_{n=1}^{N} \alpha_n \, \nabla_{\vect{x}} k(\vect{x}, \vect{x}_n) = \frac{1}{\ell^2} \sum_{n=1}^{N} \alpha_n \, k(\vect{x}, \vect{x}_n) \, (\vect{x}_n - \vect{x})
$$ (kern-verbs-eq-slope)

::::{figure}
:label: fig-kern-verbs-differentiate

:::{anywidget} figures/verbs.mjs
:css: figures/start.css

{
  "figure": "differentiate",
  "alt": "On the left the slope of nitrate with temperature on the T-S diagram: strongly negative in a band between 7 and 14 degrees, near zero at 17 degrees, and positive at the upper edge where there are no bottles. On the right bars for five bands of temperature. Below 15 degrees nitrate falls by 2 to 3 for one degree and rises by 1 to 2 for 0.1 of salinity. Above 15 degrees both bars are zero"
}
:::

Computed in your browser. Point at a kind of water to read both slopes.
::::

| Water | Bottles | One degree warmer | 0.1 more salinity |
|:--|--:|--:|--:|
| 5 to 8 °C | 100 | −2.9 µmol/kg | +1.1 µmol/kg |
| 8 to 10 °C | 143 | −2.1 | +1.4 |
| 10 to 12 °C | 93 | −2.6 | +2.3 |
| 12 to 15 °C | 98 | −2.6 | +1.6 |
| above 15 °C | 163 | 0.0 | 0.0 |

**Warmer water has less nitrate, but only up to 15 °C. Above that there is none left to lose.** A single number for "the effect of temperature" would hide this. If we want one number for each input anyway, for example to choose sensors, then we take the mean of the squared slope over all bottles, per spread of the input. This is the **sensitivity**. Here temperature has 82 and salinity 30, so temperature matters more.

**Two warnings.** First, look at the orange region at the top of the figure. It says that very warm water gets *more* nitrate from warming. There are no bottles there. Far from the data the prediction falls back to the mean, 15 µmol/kg, and on the way it has to rise. So look at a slope only where the average of [Step 1](#kern-verbs-step-1) is high. Second, a slope is less certain than the value. We made two fits from two halves of our 37 stations. Their slopes with temperature agree well (correlation 0.94), those with salinity less (0.69).

And it is not a law of nature. The slope says what other bottles look like, not what happens if we heat this one. Water that warms up doesn't lose its nitrate. Algae eat it, near the surface, where it is also warm.

*This verb in the series:* [chapter 11](#kern-ch11), and learning the kernel itself in [chapter 9](#kern-ch9).

:::{dropdown} Code: slopes and sensitivity

```python
# by hand
steps = X[None] - X[:, None]  # N × N × 2
by_hand = jnp.einsum("mn,mnd,n->md", K, steps, alpha) / 0.7**2

# today: autodiff through the prediction
slopes = jax.vmap(jax.grad(lambda x: nitrate(x[None])[0]))(X)
assert abs(slopes - by_hand).max() < 1e-6
per_degree = slopes[:, 0] / spread[0]

# today (kernellib)
print(kl.sensitivity(nitrate, X))  # 82, 30
```
:::

(kern-verbs-solved)=
### Running example: Four answers from one table

| Question | Verb | Answer |
|:--|:--|:--|
| Was the water of 2015 other water? | average | yes, warmer and fresher: 0.034, and never above 0.013 by chance |
| Can we predict nitrate? | solve | to 1.0 µmol/kg in the same cruise, and to 1.9 three years later |
| How many kinds of water are there? | decompose | one long band, not separate kinds. One coordinate along it holds 88 % of the nitrate |
| What does one degree do? | differentiate | 2 to 3 µmol/kg less nitrate below 15 °C, nothing above |

The answers also help each other. The average told us where to trust the solve and its slopes. The decomposition told us how free the solve is.

(kern-verbs-cost)=
## What it costs

| Verb | Work after the matrix | $N$ = 597 | $N$ = 100,000 |
|:--|:--|--:|--:|
| The matrix | $N^2$ | 3 MB | 80 GB |
| Average | $N^2$ | 4 × 10⁵ | 10¹⁰ operations |
| Solve | $N^3 / 3$ | 7 × 10⁷ | 3 × 10¹⁴ |
| Decompose, all parts | about $10 \, N^3$ | 2 × 10⁹ | 10¹⁶ |
| Differentiate, at $N$ points | $N^2 D$ | 7 × 10⁵ | 2 × 10¹⁰ |

An average never needs the whole table at once, so it also works with many samples. The solve and the decomposition are the expensive ones. [Part V](#kern-part-5) is about them.

(kern-verbs-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#kern-verbs-a1), these inputs are enough | another year, another ocean | errors with the same sign for a whole kind of water | add the input that is missing, or fit again |
| [A1](#kern-verbs-a1), the length fits | $\ell$ is very short | each bottle is only like itself: a density of spikes, a solve that forgets, all components alike | [choose the length](#kern-ch3) |
| [A1](#kern-verbs-a1), the length fits | $\ell$ is very long | everything is like everything, all differences vanish | the same |
| [A2](#kern-verbs-a2), stations are independent | you shuffle or hide single bottles | differences that are none, errors that are too small | shuffle and hide whole groups |

(kern-verbs-which)=
## Which one to use

| You ask | Verb | In kernellib |
|:--|:--|:--|
| How common is this? What looks strange? | average | `KernelDensity` |
| Are these two groups the same? | average | `mmd_squared`, `permutation_test` |
| Are these two variables related? | average | `hsic` |
| What is the value here? | solve | `KRR`, for error bars [pyrox-gp](https://jejjohnson.github.io/pyrox/) |
| Can I draw this in two dimensions? | decompose | `KernelPCA` |
| How many samples do I really have? | decompose | the eigenvalues |
| Which input matters, and where? | differentiate | `sensitivity`, `gradient` |

If you meet a new kernel method, first look for its verb. For example, a support vector machine solves (with another loss), spectral clustering decomposes, and attention in a transformer averages.

(kern-verbs-chapter)=
## The rest of the chapter

This was the last page of [chapter 1](#kern-ch1). With [the first one](#kern-readings) you now have the whole series in a table: four ways to read a kernel, and four things to do with its matrix. What we did not ask is where the kernel comes from. We took the RBF because everybody does. [Chapter 2](#kern-ch2) builds other ones.

(kern-verbs-reference)=
## Words and symbols

{term}`Kernel ridge regression` and {term}`RBF` are explained on [the first page](#kern-readings-reference). New here are:

:::{glossary}
Kernel density estimate
: The mean of one kernel per sample, scaled so that it is a probability density.

Maximum mean discrepancy
: The distance between the mean features of two groups. It is zero if both come from the same distribution, and for a kernel like the RBF only then.

Kernel PCA
: The eigenvectors of the centred kernel matrix, used as new coordinates.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$, $D$ | bottles, inputs per bottle | — | — |
| $\vect{x}_n$ | temperature and salinity of a bottle, divided by their spread | $\mathbb{R}^{D}$ | — |
| $y_n$, $\bar{y}$ | nitrate, its mean | $\mathbb{R}$ | µmol/kg |
| $k$, $\ell$ | the RBF with size 1, its length | —, $\mathbb{R}$ | — |
| $\mat{K}$, $\tilde{\mat{K}}$ | kernel matrix, and with the means taken out | $\mathbb{R}^{N \times N}$ | — |
| $\mat{H}$, $\vect{1}$ | the matrix that takes out the mean, a vector of ones | $\mathbb{R}^{N \times N}$, $\mathbb{R}^{N}$ | — |
| $\hat{\mu}$ | mean similarity | $\mathbb{R}^{D} \to \mathbb{R}$ | — |
| $\gvect{\alpha}$, $\lambda$ | weights and ridge of the solve | $\mathbb{R}^{N}$, $\mathbb{R}$ | µmol/kg, — |
| $f$, $\hat{\vect{f}}$ | the prediction, and at the $N$ bottles | $\mathbb{R}^{D} \to \mathbb{R}$, $\mathbb{R}^{N}$ | µmol/kg |
| $\gamma_j$, $\vect{u}_j$, $\mat{U}$, $\gmat{\Gamma}$ | eigenvalues and eigenvectors, one and all | $\mathbb{R}$, $\mathbb{R}^{N}$, $\mathbb{R}^{N \times N}$ | — |
:::

The numbers, the checks and the drawing code are in GeoBench, in [`reports/kern-water-bottles/`](https://github.com/jejjohnson/geobench/tree/main/reports/kern-water-bottles).
