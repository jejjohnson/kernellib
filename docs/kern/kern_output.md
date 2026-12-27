---
title: "2.6 · Change the output"
subtitle: "Kernel tutorials · build one"
short_title: "2.6 Change the output"
description: "One kernel for two outputs. The number of the output becomes an input, and a small matrix says how the outputs belong together. With it we guess the salinity of the deep water off Nice from its temperature."
label: "kern-output"
date: "2026-12-27"
keywords: ["kernel", "multiple outputs", "coregionalization", "ICM", "LMC", "co-kriging", "multi-fidelity", "Kronecker product", "temperature", "salinity", "deep water", "Mediterranean", "DYFAMED", "kernellib"]
abbreviations:
  DYFAMED: A station in the Ligurian Sea, visited by ships since 1991
  ICM: Intrinsic coregionalization model, one kernel times one matrix between the outputs
  LMC: Linear model of coregionalization, a sum of such products
---

+++ {"part": "abstract"}

In this tutorial we have two outputs: the temperature and the salinity of the same water. We make the number of the output an input of the kernel, and a small matrix says how much the two belong together. Then the temperature of every cruise helps us to guess the salinity, which we only know on one cruise in six. In the deep water off Nice, the error goes down from 0.014 to 0.004. But we also see that a simple line does nearly the same, and that at the surface a wrong shared pattern makes the guess worse.

+++

(kern-output-problem)=
## The problem

All our kernels had one output until now. But a ship never measures only one thing. It comes back with temperature, salinity, oxygen, and many more. A satellite has several channels, and an ocean model gives you a coarse and a fine run. These outputs know something about each other. **How does one output tell a kernel something about another one?**

### Running example: A salinity sensor that needs care

A thermometer is cheap and reliable. Salinity is harder. The sensor gets dirty and drifts, so people also take bottles of water and measure them in the laboratory. Say that we have the temperature of every cruise at our station [@marty2010], but a salinity that we trust only on one cruise in six. What was the salinity on the other cruises?

We do this at 600 m, and later also at 800 m and at 10 m. There are six ways to choose "one in six", and we give the error over all of them.

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Cruises with both, 1998 to 2007 | $N$ | 93 | — |
| Cruises where we see the salinity |  | 15 or 16 | — |
| Spread of the temperature at 600 m |  | 0.11 | °C |
| Spread of the salinity at 600 m |  | 0.025 | — |

Salinity has no unit. It is about 38.5 here, so 38.5 g of salt in a kilogram of water.

::::{figure}
:label: fig-kern-output-together

:::{anywidget} figures/output.mjs
:css: figures/start.css

{
  "figure": "together",
  "alt": "On the left the temperature and the salinity at 600 metres from 1998 to 2007, each in units of its own spread: the two lines lie nearly on each other, with a big drop in early 2006. On the right one against the other, all cruises close to a line"
}
:::

Change to 10 m. There the two have nothing to do with each other.
::::

At 600 m the two move together, with a correlation of 0.99. This water is warm and salty, because it comes from the eastern Mediterranean. In a cold winter, colder and fresher water from above and below is mixed into it. This is what happened in early 2006. **It is the same mixing that changes both, so one of them tells us about the other.** At 10 m, the sun warms the water and doesn't change the salt. There the correlation is 0.10.

:::{dropdown} Code: download the temperature and the salinity

It reads about 7 MB and needs the package `netCDF4`.

```python
import urllib.request

import netCDF4
import numpy as np

SITE = "https://www.ncei.noaa.gov/data/oceans/ndbc/oceansites/DATA/DYFAMED/"
DEPTHS = (10, 600, 800)  # m


def mean(v):
    return v[np.isfinite(v)].mean() if np.isfinite(v).any() else np.nan


# one row per cast: the day, and the mean of the readings close to each depth
days, casts = [], []
for year in range(1998, 2008):
    link = SITE + f"OS_DYFAMED_{year}_TSOF.nc"
    raw = urllib.request.urlopen(link, timeout=600).read()
    with netCDF4.Dataset("memory", memory=raw) as nc:
        get = lambda c: np.ma.filled(nc[c][:].astype(float), np.nan)
        good = lambda c: np.where(np.isin(get(f"{c}_QC"), (1, 2)), get(c), np.nan)
        table = zip(get("TIME"), good("PRES"), good("TEMP"), good("PSAL"))
        for day, depth, degrees, salt in table:
            near = [abs(depth - d) <= max(2, 0.01 * d) for d in DEPTHS]
            days.append(day)
            casts.append([[mean(v[n]) for n in near] for v in (degrees, salt)])
order = np.argsort(days)
days, casts = np.array(days)[order], np.array(casts)[order]

# casts that are less than three days apart are one cruise
cruise = np.cumsum(np.r_[0, np.diff(days) > 3])
count = range(cruise[-1] + 1)
when = np.array([1950 + days[cruise == c].mean() / 365.2422 - 2000 for c in count])
both = np.array(
    [
        [[mean(casts[cruise == c, i, d]) for d in range(3)] for i in (0, 1)]
        for c in count
    ]
)


def series(d):
    """Time in years, temperature and salinity of the cruises that have both."""
    g = np.isfinite(both[:, :, d]).all(1)
    return when[g], both[g, 0, d], both[g, 1, d]


for d in range(3):
    x, T, S = series(d)
    print(DEPTHS[d], len(x), np.corrcoef(T, S)[0, 1])  # 0.10, 0.99, 0.98
```
:::

(kern-output-idea)=
## The idea

**ELI5: two friends.** You want to know how Anna is, but she never answers. Her friend Ben answers every day. If you know that they always do everything together, then Ben's day tells you a lot about Anna's. If they only have the same address, it tells you nothing. So you need two things: how much today is like yesterday, and how much Anna is like Ben.

In formulas: give every output a number, $o = 0$ for the temperature and $o = 1$ for the salinity, and let the kernel look at this number, too. The easiest way is a product [@alvarez2012]:

$$
k\big((x, o), (x', o')\big) = B_{o o'} \; k(x, x')
$$ (kern-output-eq-icm)

The old kernel says how alike two times are. The matrix $\mat{B}$ says how alike two outputs are. It has one row for each output. That is all. **There is no new kind of model, only one more column in the input.** On [page 2.2](#kern-combine-step-2) we saw that a product of two kernels is a kernel, so this is valid if $\mat{B}$ is a valid covariance.

:::{prf:algorithm} A kernel for many outputs
**Input:** several outputs, not always at the same places.

1. Bring each output to mean zero and size one.
2. Put all readings in one long list, with the number of the output as an extra input ([Step 1](#kern-output-step-1)).
3. Choose how the outputs share: one pattern, one more for each of them ([Step 2](#kern-output-step-2)), the noise ([Step 3](#kern-output-step-3)), or a coarse and a fine one ([Step 4](#kern-output-step-4)).
4. Learn $\mat{B}$ together with the other settings, and compare with each output alone ([Step 5](#kern-output-step-5)).

**Output:** a kernel on pairs of a place and an output.
:::

(kern-output-model)=
## The model

:::{prf:assumption} The outputs share the same patterns
:label: kern-output-a1
:enumerator: A1

Each output is a sum of the same hidden functions of time, only with other numbers in front.
:::

:::{aside}
**A1 breaks** at 10 m. If we force the two outputs to share one pattern there, the guess gets worse than without the temperature.
:::

:::{prf:assumption} They belong together in the same way all the time
:label: kern-output-a2
:enumerator: A2

The matrix $\mat{B}$ doesn't change from 1998 to 2007.
:::

:::{aside}
**A2 breaks** when other water arrives. Then the salinity for the same temperature is another one, and all guesses move to one side.
:::

(kern-output-step-1)=
### Step 1: The output is an input

Write first all readings of the temperature and then all readings of the salinity. The matrix $\mat{K}$ gets four blocks:

$$
\mat{K} =
\begin{bmatrix}
B_{00} \, k(\mat{X}_T, \mat{X}_T) & B_{01} \, k(\mat{X}_T, \mat{X}_S) \\
B_{10} \, k(\mat{X}_S, \mat{X}_T) & B_{11} \, k(\mat{X}_S, \mat{X}_S)
\end{bmatrix}
$$ (kern-output-eq-blocks)

Two outputs don't have to be measured at the same times. Here $\mat{X}_T$ has 93 rows and $\mat{X}_S$ has 15 or 16.

::::{figure}
:label: fig-kern-output-blocks

:::{anywidget} figures/output.mjs
:css: figures/start.css

{
  "figure": "blocks",
  "alt": "On the left a matrix of four blocks, each with a dark diagonal. The two blocks beside the diagonal are a bit lighter. On the right two curves over ten years, one for the temperature and one for the salinity, that go up and down together"
}
:::

Here $\mat{B}$ has ones on its diagonal, and you choose the other entry $b$. Try 1, 0 and −1.
::::

With $b = 0$ the two blocks beside the diagonal are empty, and these are two separate models. With $b = 1$ both outputs are the same curve. With −1, one goes up when the other one goes down.

(kern-output-step-2)=
### Step 2: One pattern, or one more

Which matrices $\mat{B}$ are allowed? All that we can write as

$$
\mat{B} = \mat{A} \mat{A}^\top
$$ (kern-output-eq-root)

So we learn $\mat{A}$, and nothing can go wrong. Read its columns as patterns, like in [the features of page 2.4](#kern-basis). With one column $\vect{a}$ there is one hidden function $g(x)$, and both outputs are this function with another number in front:

$$
y_T = a_T \, g(x) + \text{noise}, \qquad y_S = a_S \, g(x) + \text{noise}
$$ (kern-output-eq-one)

With a second column, the salinity also gets a pattern of its own.

In the literature this is called ICM. If you add several of these products, each with its own kernel in time, it is called LMC. For example, a slow part that both outputs share, and a fast part that they don't.

At 600 m, with one shared pattern, the error goes from 0.0142 to **0.0060**. The second column doesn't change this (0.0059). In three of the six fits the evidence made it practically zero, and in the others it stayed small.

:::{dropdown} Code: one shared pattern

```python
import gaussx_linalg
import jax
import jax.numpy as jnp
import kernellib as kl

jax.config.update("jax_enable_x64", True)

rms = lambda v: float(jnp.sqrt((v**2).mean()))


def between(A):
    """The kernel of the outputs, B = A Aᵀ, on the second column of the input."""
    A = jnp.asarray(A, float)
    return kl.FeatureKernel(lambda p: A[p[0].astype(int)]).select((1,))


def weather(years):
    """The kernel in time, on the first column."""
    return kl.Matern(lengthscale=years, nu=0.5).select((0,))


def stack(d, offset):
    """All temperatures and one salinity in six, each with mean 0 and size 1."""
    x, T, S = series(d)
    seen = np.arange(len(x)) % 6 == offset
    middle, size = S[seen].mean(), S[seen].std()
    X = np.r_[np.c_[x, 0 * x], np.c_[x[seen], 0 * x[seen] + 1]]
    y = np.r_[(T - T.mean()) / T.std(), (S[seen] - middle) / size]
    new = np.c_[x[~seen], 0 * x[~seen] + 1]
    return map(jnp.asarray, (X, y, new, S[~seen])), (middle, size)


def error(k, d, offset):
    """The kernel k holds the noise, too."""
    (X, y, new, truth), (middle, size) = stack(d, offset)
    K = kl.to_operator(k, X, noise=1e-8)
    return middle + size * k(new, X) @ gaussx_linalg.solve(K, y) - truth


same = kl.White().select((0,))  # one if it is the same cruise

# settings from the evidence, if we see the salinity of cruise 4, 10, 16, ...
a = jnp.array([[0.971], [0.913]])
noise = jnp.diag(jnp.array([0.265, 0.061]))
one = between(a) * weather(0.977) + between(noise) * same
print(rms(error(one, 1, 3)))  # 0.0060

separate = jnp.diag(jnp.array([1.065, 0.885]))
noise = jnp.diag(jnp.array([0.301, 0.0067]))
alone = between(separate) * weather(1.517) + between(noise) * same
print(rms(error(alone, 1, 3)))  # 0.0147
```
:::

(kern-output-step-3)=
### Step 3: Share the noise, too

Look at the noise that the evidence found for the temperature: 0.26 of its spread, which is 0.03 °C. A thermometer on a research ship is much better than this. So it isn't an error of the thermometer. It is the sea. An eddy or a wave deep in the water passes the station, and next month it is gone.

But then the salinity has seen the same eddy! In our kernel, this part is independent for the two outputs. It smooths the temperature first, and throws away exactly what would help us. So we also need a matrix for the part that only belongs to one cruise:

$$
k\big((x, o), (x', o')\big) = B_{o o'} \, k(x, x') + C_{o o'} \, [x = x'], \qquad
\mat{C} = \vect{c} \vect{c}^\top + \mathrm{diag}(\text{noise})
$$ (kern-output-eq-cruise)

The error at 600 m goes down again, to **0.0054**. At 800 m it stays the same. **If you see your outputs at the same time, never forget that their noise can be shared.** In most programs it is not.

(kern-output-step-4)=
### Step 4: Coarse and fine

There is another way to think about two outputs. One of them is cheap and we have a lot of it. The other one is expensive and we have little. This happens all the time: a coarse ocean model and a fine one, a satellite and a buoy, a quick sensor and a bottle. Then we don't treat them as equal. We take the cheap one, multiply it with a number, and add what is left [@kennedy2000]:

$$
y_S(x) = \rho \; y_T(x) + \delta(x)
$$ (kern-output-eq-fine)

$\delta$ is a function of its own, with its own kernel. It is independent of the temperature.

::::{figure}
:label: fig-kern-output-parts

:::{anywidget} figures/output.mjs
:css: figures/start.css

{
  "figure": "parts",
  "alt": "Above the salinity at 600 metres and the temperature times 0.22, which follows it closely. Below what is left: small numbers around zero, with only a slow and weak change over the years"
}
:::

Move $\rho$. At zero, what is left is the salinity itself. Around 0.23 it is nearly flat.
::::

**What is left is easy.** It is six times smaller than the salinity, and a few readings are enough for it.

Is this a new kernel? No. If we write down the covariance, we find the same form again, with

$$
\mat{B} = \sigma^2 \begin{bmatrix} 1 & \rho \\ \rho & \rho^2 \end{bmatrix}, \qquad
\text{a second product with} \quad \begin{bmatrix} 0 & 0 \\ 0 & \sigma_\delta^2 \end{bmatrix}
$$ (kern-output-eq-fine-b)

and the noise of the temperature goes into the salinity with $\rho$, too. But there is a shortcut. If the temperature is known at every time where we see or need the salinity, you don't have to build this at all. Take $\rho$ times the temperature, and fit $\delta$ to what is left. With the same settings, both ways give the same guess. And if you take $\rho$ from a simple line through the pairs, the guess is nearly as good.

:::{dropdown} Code: coarse and fine, in one step and in two

```python
# both outputs have size one here, so ρ is 0.90 and not 0.22 per °C
rho, ell, rest, ell_rest = 0.8976, 1.153, 0.1896, 0.1612
n_T, n_S, size = 0.2953, 0.0067, 0.9569

pair = jnp.array([[1.0], [rho]])
only_S = jnp.array([[0.0], [1.0]])
fine = (
    between(size * pair) * weather(ell)
    + between(rest * only_S) * weather(ell_rest)
    + between(jnp.c_[n_T * pair, n_S * only_S]) * same
)
print(rms(error(fine, 1, 3)))  # 0.0037

# two steps: ρ times the temperature, and a fit of what is left
(X, y, new, truth), (middle, size_S) = stack(1, 3)
at_all, at_seen = X[X[:, 1] == 0, 0], X[X[:, 1] == 1, 0]
warm, salt = y[X[:, 1] == 0], y[X[:, 1] == 1]
warm_at = lambda t: warm[jnp.searchsorted(at_all, t)]

delta = rest**2 * kl.Matern(lengthscale=ell_rest, nu=0.5)
K = kl.to_operator(delta, at_seen[:, None], noise=n_S**2)
left = gaussx_linalg.solve(K, salt - rho * warm_at(at_seen))
guess = rho * warm_at(new[:, 0]) + delta(new[:, :1], at_seen[:, None]) @ left
same_guess = middle + size_S * guess - truth
print(abs(same_guess - error(fine, 1, 3)).max() < 1e-6)  # True
```
:::

(kern-output-step-5)=
### Step 5: When sharing doesn't help

There are two cases, and both are easy to miss.

**The outputs have nothing in common.** At 10 m, one shared pattern has an error of 0.152, and the salinity alone 0.133. The one pattern has to follow the 97 temperatures, because there are so many of them, and the salinity becomes pure noise. This is worse than not knowing the temperature at all. With the second column it is as good as alone again (0.134). So take at least one own pattern for each output, if you don't know that they belong together.

**Everything is measured everywhere.** Say that we have both outputs on all cruises, without noise, and want to know them at a time in between. Then the product kernel gives exactly the same answer as each output alone. It doesn't matter how large $b$ is, as long as the two are not exactly the same curve. You can see it in the matrix. It is a Kronecker product, $\mat{K} = \mat{B} \otimes k(\mat{X}, \mat{X})$, and then $\mat{B}$ goes away in the forecast:

$$
(\mat{B} \otimes \vect{k}_*^\top) (\mat{B} \otimes \mat{K}_x)^{-1} = \mat{I} \otimes \vect{k}_*^\top \mat{K}_x^{-1}
$$ (kern-output-eq-cancel)

**Sharing helps where an output is missing, or where the readings are noisy and each output has its own noise.** Our example is the first case.

:::{dropdown} Code: the other output says nothing new

```python
t = jnp.linspace(0, 5, 20)
X = jnp.concatenate([jnp.c_[t, 0 * t], jnp.c_[t, 0 * t + 1]])
new = jnp.array([[0.12, 1.0], [3.3, 1.0]])
y = jax.random.normal(jax.random.key(0), (40,))

two = between(jnp.array([[1.0, 0.0], [0.9, 0.5]])) * weather(1.0)
K = kl.to_operator(two, X, noise=1e-12)
shared = two(new, X) @ gaussx_linalg.solve(K, y)

time = kl.Matern(lengthscale=1.0, nu=0.5)
K = kl.to_operator(time, t[:, None], noise=1e-12)
single = time(new[:, :1], t[:, None]) @ gaussx_linalg.solve(K, y[20:])
print(abs(shared - single).max() < 1e-6)  # True
```
:::

(kern-output-solved)=
### Running example: The salinity of every cruise

::::{figure}
:label: fig-kern-output-share

:::{anywidget} figures/output.mjs
:css: figures/start.css

{
  "figure": "share",
  "alt": "The salinity at 600 metres over ten years. 15 filled dots are seen and 78 open circles are hidden. The blue line from one shared pattern follows the hidden circles also in the drop of early 2006, with a narrow band"
}
:::

Begin with "Each alone" and look at early 2006. Then press the other buttons, and change the depth.
::::

| Method | 10 m | 600 m | 800 m |
|:--|--:|--:|--:|
| Straight lines in time | 0.141 | 0.0142 | 0.0121 |
| Each alone | **0.133** | 0.0142 | 0.0120 |
| One shared pattern | 0.152 | 0.0060 | 0.0049 |
| A shared one and one of its own | 0.134 | 0.0059 | 0.0044 |
| Shared pattern and shared cruise | 0.152 | 0.0054 | 0.0049 |
| A line through temperature and salinity | 0.152 | 0.0044 | 0.0043 |
| Coarse and fine | 0.137 | **0.0042** | **0.0040** |

**In the deep water, the temperature is worth a lot.** It makes the error more than three times smaller. Alone, the salinity can't know what happened between two of its cruises.

**But the line is nearly as good as the best kernel.** Fit a line through 15 pairs, put in the temperature, done. It is even better than one shared pattern, because it doesn't smooth the temperature. "Coarse and fine" is this line plus a small correction, and it is only 5 to 8 % better. If your cheap output is known everywhere, start with the line. The kernel is for the other cases: the thermometer failed on some cruises, too, or you want the salinity in a month without a ship.

**The bands are a bit too narrow.** The 90 % bands hold between 79 and 85 % of the hidden values in the deep water. With 15 salinities, we don't know the settings well, and the bands don't know this.

(kern-output-cost)=
## What it costs

One long list is one large matrix. With $P$ outputs at $N$ places each, a direct solve costs $(P N)^3 / 3$ operations. If all outputs are seen at all places, and without noise, the matrix is the Kronecker product of [Step 5](#kern-output-step-5), and it costs $P^3 / 3 + N^3 / 3$ plus a few products. **Numbers check.** For $P$ = 10 outputs and $N$ = 1,000 places: $3.3 \times 10^{11}$ operations against $3.3 \times 10^8$, so 1,000 times less ✓. The [grid page of the GP tutorials](https://jejjohnson.github.io/pyrox/gp-grid/) shows how this works, also with noise. Then you need the eigenvectors of both small matrices, which costs roughly twenty times more, but still much less than the direct solve.

And $\mat{B}$ has $P (P + 1) / 2$ numbers to learn. For ten outputs these are 55. With $R$ shared patterns, there are at most $P R$.

(kern-output-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#kern-output-a1), shared patterns | the outputs have other reasons to change | worse than each output alone | an own pattern for each output, or separate models |
| [A2](#kern-output-a2), the same $\mat{B}$ all the time | other water, another season | all errors have the same sign for some years | a slow function for $\delta$ |
| The noise is independent | outputs are measured together | a "noise" that is much larger than the sensor's | share the noise, [Step 3](#kern-output-step-3) |
| The outputs have one length in time | one is fast and the other one is slow | a length that fits neither | a sum of products, each with its own length |

(kern-output-which)=
## Which form to use

| You have | Use | In kernellib |
|:--|:--|:--|
| similar outputs, some values missing | $\mat{B} \otimes k$, with a shared and an own part | `FeatureKernel` on the output, `*`, kernel in time |
| outputs measured together, with a lot of fast change | the same, and a shared noise | `White` on the time × `FeatureKernel` on the output |
| a cheap output everywhere, an expensive one sometimes | coarse and fine: a line, and a fit of what is left | two steps, no new kernel |
| slow and fast parts that are shared differently | a sum of products | `+` |
| all outputs at all places, little noise | each output alone | nothing |

(kern-output-chapter)=
## The end of the chapter

We have now five ways to make a new kernel: combine two, change the input, start from features, put weight on frequencies, and add an output. In all of them the rules kept us safe, and the result was always valid. [The next chapter](#kern-valid) is about the kernels that don't come from these rules. Is a formula that you wrote yourself really a kernel? How much can it hold? And how far does it reach?

(kern-output-reference)=
## Words and symbols

{term}`Evidence` is explained on [page 2.2](#kern-combine), {term}`Matérn` on [page 2.1](#kern-base-reference), and {term}`rank` on [page 2.4](#kern-basis-reference). New here are:

:::{glossary}
Coregionalization
: Another word for "the outputs share patterns". The matrix $\mat{B}$ says how much.

Kronecker product
: $\mat{B} \otimes \mat{K}$ is a large matrix of blocks. Each block is $\mat{K}$ times one entry of $\mat{B}$.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$, $P$, $R$ | cruises, outputs, shared patterns | — | — |
| $x$, $o$ | time, number of the output | $\mathbb{R}$, $\{0, \dots, P-1\}$ | years, — |
| $\mat{X}_T$, $\mat{X}_S$ | times of the temperatures and of the salinities | $\mathbb{R}^{93 \times 1}$, $\mathbb{R}^{15 \times 1}$ | years |
| $\mat{B}$, $\mat{A}$, $b$ | covariance between the outputs, its root, its entry beside the diagonal | $\mathbb{R}^{P \times P}$, $\mathbb{R}^{P \times R}$, $\mathbb{R}$ | — |
| $\mat{C}$, $\vect{c}$ | covariance of the part that belongs to one cruise, its shared pattern | $\mathbb{R}^{P \times P}$, $\mathbb{R}^{P}$ | — |
| $g$ | shared function of time | $\to \mathbb{R}$ | — |
| $\rho$, $\delta$, $\sigma_\delta$ | number in front of the cheap output, what is left, its size | $\mathbb{R}$ | 1/°C, —, — |
:::

The numbers, the checks and the drawing code are in GeoBench, in [`reports/kern-salt-from-heat/`](https://github.com/jejjohnson/geobench/tree/main/reports/kern-salt-from-heat).
