---
title: "8.2 · Regression → fair regression: forget the angle"
subtitle: "Kernel tutorials · dependence"
short_title: "8.2 Forget it in a regression"
description: "We predict the water vapour over the Pacific from four microwave channels. The mean error is +1.9 mm near the edges of the satellite's track and −1.9 mm in the middle: the angle leaks into the map. We add HSIC to kernel ridge regression as a penalty, and it stays one linear system. The stripes shrink from 1.3 to 0.7 mm, and a typical error grows from 3.0 to 3.1 mm. Giving the angle to the regression as an input is better, if you have it. And with data from a single pass, forgetting the angle means forgetting the weather."
label: "kern-forget"
date: "2026-12-28"
keywords: ["kernel", "HSIC", "kernel ridge regression", "fairness", "penalty", "dependence", "water vapour", "microwave sounder", "ATMS", "remote sensing", "kernellib"]
abbreviations:
  RBF: Radial basis function, the bell-shaped kernel
  HSIC: Hilbert–Schmidt independence criterion
  RMSE: Root mean squared error
---

+++ {"part": "abstract"}

A satellite measures microwaves, and we predict the water vapour from them with kernel ridge regression. But the measurements also depend on the viewing angle, and so the error does too: +1.9 mm near the edges of the track and −1.9 mm in the middle. We want predictions that don't depend on the angle. So we take HSIC from the last page as a penalty, with a kernel for the angle and a plain product for the predictions. Then the solution is still one linear system, with one more term. The stripes shrink to a half, and the typical error grows by 5 %. But if we know the angle when we predict, it is better to use it as an input: that has smaller stripes and a smaller error. And if weather and angle go together by chance in the training data, the penalty throws away the weather.

+++

(kern-forget-problem)=
## The problem

Sometimes a prediction should **not depend** on something. A map of the air should not show the path of the satellite. A forecast should not depend on which ship took the measurement. And in the social sciences, a credit score should not depend on the sex of a person: there it is called *fairness*, and it is where this method comes from [@perezsuay2017fair].

It isn't enough to leave the variable out of the inputs. The other inputs know it too.

### Running example: The stripes

We continue with the satellite of [page 8.1](#kern-link-problem). It looks at 96 places across its track, up to 53° to the side. We predict the water vapour $y$ from four of its channels, which see the water in the air and the sea below it. The angle $s$ is *not* an input. We learn from 1,000 looks from the first six passes (1 to 11 March 2023), and test on 4,000 looks from the last six (16 to 26 March).

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Channels 1, 2, 3 and 16, brought to one scale | $\vect{x}$ | 4 numbers | — |
| Water vapour | $y$ | 5 to 62 | mm |
| Angle, standardised | $s$ | −1.8 to 1.7 | — |
| Looks to learn from | $N$ | 1,000 | — |

::::{figure}
:label: fig-kern-forget-stripes

:::{anywidget} figures/forget.mjs
:css: figures/start.css

{
  "figure": "stripes",
  "alt": "Mean error against the angle. Without a penalty it is a valley, 1.9 mm near the left edge, minus 1.9 in the middle and 1.7 near the right edge. With a price of 100 it stays within 0.7 mm, and with the angle as an input within 0.5"
}
:::

The mean error in ten pieces of the track, on later days. We repeat all of it for ten draws of the looks.
::::

Without a penalty, our estimate is up to 1.9 mm too wet near the edges and 1.9 mm too dry in the middle. That is small next to the typical error of one look, 3.0 mm. But it is always in the same place. Average a month of such maps, and the weather goes away and the stripes stay. We call the spread of this curve **the stripes**: 1.31 mm here.

::::{figure}
:label: fig-kern-forget-maps

:::{anywidget} figures/forget.mjs
:css: figures/start.css

{
  "figure": "maps",
  "alt": "Two maps of one pass over the North Pacific: the estimated water vapour, and the estimate minus the weather model. The error has patches of the size of the weather, 10 mm and more. The stripes are hard to see among them"
}
:::

One pass, which we did not learn from here. The errors of the weather patterns are larger than the stripes, so you hardly see the stripes in a single map.
::::

:::{dropdown} Code: some looks, and the regression

The figures carry 1,200 looks with them: 600 to learn from, and 600 from later days.

```python
import base64
import json
import re
import urllib.request

import jax
import jax.numpy as jnp
import kernellib as kl
import numpy as np

jax.config.update("jax_enable_x64", True)

HOME = "https://raw.githubusercontent.com/jejjohnson/kernellib/main/docs/kern/"
page = urllib.request.urlopen(HOME + "figures/forget.mjs", timeout=60).read().decode()
looks = json.loads(re.search(r"JSON\.parse\(`(.*?)`\)", page, re.S)[1])["looks"]
numbers = lambda text: np.frombuffer(base64.b64decode(text), "<i2") / 100

heat = np.stack([100 + numbers(v) for v in looks["heat"]], axis=1)  # (1200, 4), K
water, angle = numbers(looks["water"]), numbers(looks["angle"]) / 100
s = jnp.asarray((angle - angle.mean()) / angle.std())[:, None]

# the channels, on their principal components and about equally spread
z = (heat - heat[:600].mean(0)) / heat[:600].std(0)
size, turn = np.linalg.eigh(np.cov(z[:600].T))
z = jnp.asarray(z @ (turn / np.sqrt(size + 0.02)))
X, y, S, Xnew = z[:600], jnp.asarray(water[:600]), s[:600], z[600:]


def judge(name, guess):
    error = np.asarray(guess) - water[600:]
    piece = np.clip(((angle[600:] + 1) / 2 * 6).astype(int), 0, 5)
    stripes = np.std([error[piece == j].mean() for j in range(6)])
    print(f"{name}: error {np.sqrt((error**2).mean()):.2f}, stripes {stripes:.2f} mm")


kernel, ridge = kl.RBF(lengthscale=4.0), 0.1 / 600
mean = y.mean()
judge(
    "no penalty",
    mean + kl.KRR(kernel, regularization=ridge).fit(X, y - mean).predict(Xnew),
)
# no penalty: error 2.78, stripes 1.13 mm
```
:::

(kern-forget-idea)=
## The idea

**ELI5: the accent.** You want to know what people say, not where they come from. But you can hear it from their accent. So you ask an actor to read all the texts. If anyone can still hear where a text comes from, the actor pays a fine. The larger the fine, the flatter the voice. At some point it is so flat that you don't understand the words.

:::{prf:algorithm} Kernel ridge regression that forgets
**Input:** samples $(\vect{x}_n, y_n)$, the variable to forget $s_n$, and a price $\mu$.

1. Write down the table $\mat{K}$ of the inputs, and $\mat{K}_s$ of the variable to forget.
2. Centre $\mat{K}_s$. This is the penalty $\mat{M}$.
3. Solve one linear system for the weights.
4. Look at the error and at the stripes on held-out samples, and change the price.

**Output:** a function of $\vect{x}$ alone. We don't need $s$ any more when we predict.
:::

(kern-forget-model)=
## What we assume

:::{prf:assumption} Only the average has to forget
:label: kern-forget-a1
:enumerator: A1

It is enough if the *mean* of the predictions is the same at each angle. Their spread may still change with it.
:::

:::{prf:assumption} What we predict doesn't depend on the variable
:label: kern-forget-a2
:enumerator: A2

In the training data, $y$ and $s$ are independent. Here: the weather doesn't know where the satellite is.
:::

:::{aside}
**A2 is the dangerous one.** With few passes it fails by chance. See [the trap](#kern-forget-trap).
:::

(kern-forget-step-1)=
### Step 1: A fine for the link

Kernel ridge regression ([page 5.1](#kern-dials)) looks for weights $\vect{\alpha}$ with predictions $\vect{f} = \mat{K} \vect{\alpha}$. It pays for errors and for a wild function. We let it pay for a link too:

$$
\min_{\vect{\alpha}} \; \underbrace{\frac{1}{N} \lVert \vect{y} - \mat{K} \vect{\alpha} \rVert^2}_{\text{errors}} + \underbrace{\lambda \, \vect{\alpha}^\top \mat{K} \vect{\alpha}}_{\text{a wild function}} + \underbrace{\mu \, \mathrm{HSIC}(\vect{f}, \vect{s})}_{\text{a link with the angle}}
$$ (kern-forget-eq-loss)

HSIC needs two kernels. For the angle we take an RBF, since we have seen that a product misses the valley. For the predictions we take the **product**, $k(f, f') = f f'$. Then HSIC is quadratic in $\vect{f}$:

$$
\mathrm{HSIC}(\vect{f}, \vect{s}) = \frac{1}{N^2} \operatorname{tr}\big( \vect{f} \vect{f}^\top \mat{H} \mat{K}_s \mat{H} \big) = \vect{f}^\top \mat{M} \vect{f}, \qquad \mat{M} = \frac{1}{N^2} \mat{H} \mat{K}_s \mat{H}
$$ (kern-forget-eq-penalty)

### Step 2: Still one linear system

Everything in [](#kern-forget-eq-loss) is quadratic in $\vect{\alpha}$. So we set the derivative to zero, and divide by $2 \mat{K}$:

$$
\big( \mat{K} + \lambda N \mat{I} + \mu N \, \mat{M} \mat{K} \big) \, \vect{\alpha} = \vect{y}
$$ (kern-forget-eq-solve)

With $\mu = 0$ this is kernel ridge regression. **The penalty is one more term in the solve.** We take the mean out of $\vect{y}$ first, and add it again at the end.

:::{dropdown} Code: the solve by hand, and in one line from kernellib

```python
N, price = len(y), 30.0
K = kernel(X, X)
H = jnp.eye(N) - 1 / N
M = H @ kl.RBF(lengthscale=0.5)(S, S) @ H / N**2

system = K + ridge * N * jnp.eye(N) + price * N * M @ K
by_hand = kernel(Xnew, X) @ jnp.linalg.solve(system, y - mean)

model = kl.KRR(kernel, regularization=ridge, penalty_weight=price)
penalty = kl.hsic_penalty(kl.RBF(lengthscale=0.5), S)
forgets = model.fit(X, y - mean, penalty=penalty).predict(Xnew)
print("largest difference", f"{jnp.abs(by_hand - forgets).max():.0e} mm")
# largest difference 3e-12 mm
judge("price 30", mean + forgets)
# price 30: error 3.05, stripes 0.58 mm
```
:::

(kern-forget-step-3)=
### Step 3: Why the product sees only averages

In [](#kern-forget-eq-penalty), $\mat{M}$ meets the predictions only as $\sum_n f_n \, \tilde{k}_s(s_n, s_m)$. This is a sum of the predictions near one angle, so the penalty is about the mean of $f$ at each angle, and nothing else.

You see it in the numbers. The predictions spread more near the left edge of the track (11.3 mm) than in the middle (9.6 mm). A part of this is in the weather too. With a price of 100, the *means* follow the weather model to within 0.7 mm at each angle, and the spreads hardly change: 11.0 and 9.6 mm.

To forget the spread too, the predictions need a curved kernel. Then the loss isn't quadratic any more, and we have to train step by step. We do it on [page 8.4](#kern-train).

(kern-forget-step-4)=
### Step 4: What does it cost?

::::{figure}
:label: fig-kern-forget-price

:::{anywidget} figures/forget.mjs
:css: figures/start.css

{
  "figure": "price",
  "alt": "Typical error against stripes for prices from 0 to 1000. The curve is flat from 1.3 to 1.0 mm of stripes, rises slowly to a price of 30, and then goes straight up. The angle as an input and the angle taken out first lie below the curve"
}
:::

Each orange point is a price, the mean of ten draws. Bottom left is best.
::::

- **Up to a price of 3 it is free.** The stripes go from 1.31 to 1.03 mm, and the error stays at 2.98 mm.
- **From 3 to 30 we pay a little.** At 30 the stripes are 0.62 mm, and the error is 3.21 mm.
- **Above 100 it only gets worse.** The stripes on new days don't shrink any more, and the error grows. A part of the last 0.5 mm is just scatter from draw to draw. And a part is the weather: in these six passes, the true water vapour is itself a little higher on the left side of the track than on the right.

**How to choose the price.** The error alone always says "hardly any". So we first decide what we would pay, and then take the largest price that stays below it on held-out looks. We accepted 10 % more error on 1,000 held-out looks from the first six passes. This gave prices from 10 to 100. On the later days, the error is then 3.12 mm (5 % more), and the stripes are 0.66 mm.

(kern-forget-checks)=
## Does it work?

The stripes are half of what they were. But is it the best way? We compare two others, which are also in the figure. Both *use* the angle:

| On later days, mean of ten draws | Error | Stripes | Needs the angle to predict? |
|:--|--:|--:|:--|
| No penalty | 2.98 mm | 1.31 mm | no |
| Penalty, price chosen as above | 3.12 mm | 0.66 mm | no |
| Angle taken out of each channel first | 2.32 mm | 0.67 mm | yes |
| **Angle as a fifth input** | **2.15 mm** | **0.24 mm** | yes |

**Telling the regression the angle is much better than forbidding it.** It can then read a warm channel 3 as "at the edge" or "a lot of water". The penalty can't: it can only look for a mix of the channels that doesn't show the angle. And a satellite always knows its angle.

So when do we need the penalty? If you don't have $s$ when you predict, or if you may not use it. Then the last two rows aren't possible. An old archive without its angles is like this, and so is the credit score.

(kern-forget-trap)=
### The trap: a link by chance

Now learn from 500 looks of a **single pass**. We know from [page 8.1](#kern-link-trap) what is wrong with it: on this day there is wet air on one side and dry air on the other, so weather and angle go together.

::::{figure}
:label: fig-kern-forget-single

:::{anywidget} figures/forget.mjs
:css: figures/start.css

{
  "figure": "single",
  "alt": "Error on later days against the price. Learned from six passes, it goes from 3.1 to 3.8 mm at a price of 100. Learned from one pass, it goes from between 3.2 and 4.0 mm to between 4.0 and 6.1 mm"
}
:::

Each blue line is learned from one pass, and the orange one from the first six (mean of six draws). All are tested on the last six.
::::

At a price of 100, the error grows from 3.5 to 5.2 mm (mean of the six passes). With as many looks from all six passes, it grows from 3.1 to 3.8 mm. The penalty can't know which part of the link is the satellite and which part is the weather. It throws both away. This breaks [A2](#kern-forget-a2).

**So first check whether $y$ and $s$ are linked in your training data.** If they are, forgetting $s$ costs you $y$.

(kern-forget-cost)=
## What it costs

| Step | Work | Memory |
|:--|:--|:--|
| Two tables | $2 N^2$ | $16 N^2$ bytes |
| $\mat{M} \mat{K}$ | $2 N^3$ | $8 N^2$ bytes |
| The solve (not symmetric, so LU and no Cholesky) | $\tfrac{2}{3} N^3$ | $8 N^2$ bytes |

**Numbers check.** 1,000 looks: $2.7 \times 10^9$ operations for each price ✓, less than a tenth of a second. If you have many samples, write the kernel of the angle with $R$ features (`approx=` in `kl.hsic_penalty`): then the penalty has rank $R$, and you need only the usual solve and $R$ more right-hand sides.

All fits of this page, about 220 of them, and their tests took less than a minute.

(kern-forget-breaks)=
## When it breaks

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#kern-forget-a1), only the average | the spread matters too | equal means, and the angle is still in the spread | a curved kernel and training, [page 8.4](#kern-train) |
| [A2](#kern-forget-a2), $y$ doesn't know $s$ | few passes, few years, one region | the error grows fast with the price | more passes, or choose samples so that $y$ is the same at each $s$ |
| … | the kernel on $s$ is too long | the plain slope goes, the valley stays | a shorter one |

(kern-forget-which)=
## Which one to take

| Your case | Take |
|:--|:--|
| you know $s$ when you predict, and may use it | $s$ as an input |
| you know *how* $s$ changes the inputs | correct the inputs first |
| you don't have $s$ later, or may not use it | the penalty |
| $y$ really depends on $s$ | none of them: ask what you want to forget, and why |

**Next.** Here we had to know what we predict. Often we don't: we want one clean, short description of the 22 channels, for many uses. On [page 8.3](#kern-steer) we take the angle out of kernel PCA.

(kern-forget-reference)=
## Words and symbols

New here is:

:::{glossary}
Fair regression
: A regression that pays a fine if its predictions depend on a given variable.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\vect{x}_n$ | the channels of a look | $\mathbb{R}^{4}$ | — |
| $y_n$, $f_n$ | water vapour, and its prediction | scalar | mm |
| $s_n$ | the angle | scalar | — |
| $\vect{\alpha}$ | the weights | $\mathbb{R}^{N}$ | mm |
| $\lambda$, $\mu$ | ridge, and the price of a link | scalar | — |
| $\mat{K}$, $\mat{K}_s$ | the kernels of the channels and of the angle | $\mathbb{R}^{N \times N}$ | — |
| $\mat{M}$ | the penalty | $\mathbb{R}^{N \times N}$ | — |
:::

The numbers, the checks and the drawing code are in GeoBench, in [`reports/kern-edge-of-track/`](https://github.com/jejjohnson/geobench/tree/main/reports/kern-edge-of-track).
