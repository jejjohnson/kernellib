---
title: "8.4 · A price in any training: a network that must not know"
subtitle: "Kernel tutorials · dependence"
short_title: "8.4 In a training loop"
description: "A small network reads four microwave channels, squeezes them into three numbers, and predicts the water vapour. The three numbers also know the viewing angle: a kernel regression finds 69 % of it. We add HSIC or CKA to the loss, with a kernel that sees every link and not only averages, and train as always. Then 5 % is left, and the typical error grows from 2.71 to 2.78 mm. We compare HSIC with CKA, watch the two losses compete, and see that small batches report links that aren't there."
label: "kern-train"
date: "2026-12-28"
keywords: ["kernel", "HSIC", "CKA", "penalty", "neural network", "training", "fair representation", "mini-batch", "bias", "dependence", "water vapour", "microwave sounder", "ATMS", "remote sensing", "kernellib"]
abbreviations:
  RBF: Radial basis function, the bell-shaped kernel
  HSIC: Hilbert–Schmidt independence criterion
  CKA: Centred kernel alignment
  PCA: Principal component analysis
---

+++ {"part": "abstract"}

On the last two pages, one solve gave the answer, and the price was that we could only hide averages. Here we give up the solve and train step by step. Then the penalty can use any kernel, and it fits any model whose loss we can differentiate. We take a small network that squeezes four microwave channels into three numbers, and predicts the water vapour from them. The three numbers must not know the viewing angle. With kernel PCA this failed: a kernel regression still found 63 % of the angle. With a penalty in the training, it finds 5 %, and the water vapour is nearly as good as before. We compare HSIC and CKA as penalties, and look at a detail that matters: both are computed on a small batch in each step, and small batches report links that aren't there.

+++

(kern-train-problem)=
## The problem

[Page 8.3](#kern-steer-checks) ended with a failure. From four channels, we made three numbers that hide the angle of the satellite. A line found nothing of it. But a kernel ridge found 63 %, as much as before, because we had only hidden *averages*. For more, the penalty needs a curved kernel, and then there is no formula for the best answer.

But there is another way to find good answers: take small steps downhill. This is how networks are trained. And a loss with one more term is still a loss.

### Running example: Three numbers in the middle

We continue with the satellite of [page 8.1](#kern-link-problem), and with channels 1, 2, 3 and 16. The network has a narrow place in its middle:

```text
 4 channels ──▶ 32 units ──▶ 3 numbers z ──▶ 32 units ──▶ water vapour
                                  │                            │
                                  ▼                            ▼
                        link with the angle?                 error?
                                  └─────── the loss ───────────┘
```

Think of $\vect{z}$ as what we would hand on to other people. We learn from 2,000 looks from five of the first six passes, and test on 2,000 looks from the last six. All numbers are means of five trainings, each with new looks and a new start.

| Quantity | Symbol | Value |
|:--|:--|--:|
| Channels, brought to one scale | $\vect{x}$ | 4 numbers |
| What the network hands on | $\vect{z}$ | 3 numbers |
| Water vapour, standardised | $y$ | 1 number |
| Angle, standardised | $s$ | 1 number |
| Looks in a batch | $B$ | 256 |

::::{figure}
:label: fig-kern-train-maps

:::{anywidget} figures/train.mjs
:css: figures/start.css

{
  "figure": "maps",
  "alt": "Two maps of one pass. A regression guesses from the three numbers how far to the side the satellite looked. Without a penalty the guess is high along both edges of the track and low in the middle. With the penalty the map is much flatter, with a weak trace of the track"
}
:::

We ask a kernel ridge: *from these three numbers, how far to the side did the satellite look?* One pass that the network has not seen. The penalty on the right is CKA, with a price of 10.
::::

Without a penalty, the three numbers draw the track. The network was only asked for the water vapour. Nobody told it to leave the angle out, and it is useful: to know the angle helps to read the channels.

(kern-train-idea)=
## The idea

**ELI5: two judges.** An ice skater trains for a show. One judge gives points for the jumps. The second one takes points away when the skater looks at the clock. After each try, the skater changes a little, in the direction that gives more points in total. Nobody has a formula for the best show. But after a thousand tries, it is good, and the skater doesn't look at the clock.

:::{prf:algorithm} A training with a price on a link
**Input:** samples $(\vect{x}_n, y_n, s_n)$, a network, two kernels, and a price $\mu$.

1. Draw a batch.
2. Compute the predictions and the three numbers $\vect{z}$ of the batch.
3. The loss is the error, plus $\mu$ times HSIC or CKA between $\vect{z}$ and $s$.
4. Take a step downhill, and go back to 1.

**Output:** a network that needs only $\vect{x}$.
:::

(kern-train-model)=
## What we assume

:::{prf:assumption} The kernel sees the link
:label: kern-train-a1
:enumerator: A1

A link that the kernel on $\vect{z}$ can't see is free. The network will find it, if it helps with the error.
:::

:::{prf:assumption} A batch is enough to see it
:label: kern-train-a2
:enumerator: A2

We measure the link on $B$ looks at a time, and not on all of them.
:::

(kern-train-step-1)=
### Step 1: The loss

$$
\min_{\vect{\theta}} \; \frac{1}{B} \sum_{n \in \text{batch}} \big( f_{\vect{\theta}}(\vect{x}_n) - y_n \big)^2 + \mu \, D(\vect{z}, \vect{s}), \qquad D = \mathrm{HSIC} \text{ or } \mathrm{CKA}
$$ (kern-train-eq-loss)

Both measures are made of sums and products of kernels, so we can differentiate them like any other part of the network. The kernels are RBFs, of length 1 on $\vect{z}$ and 0.5 on the angle. An RBF sees every kind of link, as we said on [page 8.1](#kern-link-step-2).

:::{dropdown} Code: the training, with JAX, optax and kernellib

The looks are those of [page 8.2](#kern-forget-problem): 600 to learn from, and 600 from later days. We have fewer looks here, so we train for 500 steps.

```python
import base64
import json
import re
import urllib.request

import jax
import jax.numpy as jnp
import kernellib as kl
import numpy as np
import optax

HOME = "https://raw.githubusercontent.com/jejjohnson/kernellib/main/docs/kern/"
page = urllib.request.urlopen(HOME + "figures/forget.mjs", timeout=60).read().decode()
looks = json.loads(re.search(r"JSON\.parse\(`(.*?)`\)", page, re.S)[1])["looks"]
numbers = lambda text: np.frombuffer(base64.b64decode(text), "<i2") / 100

heat = np.stack([100 + numbers(v) for v in looks["heat"]], axis=1)  # (1200, 4), K
water, angle = numbers(looks["water"]), numbers(looks["angle"]) / 100
z = (heat - heat[:600].mean(0)) / heat[:600].std(0)
size, turn = np.linalg.eigh(np.cov(z[:600].T))
X = jnp.asarray(z @ (turn / np.sqrt(size + 0.02)), jnp.float32)
mean, spread = water[:600].mean(), water[:600].std()
y = jnp.asarray((water - mean) / spread, jnp.float32)
s = jnp.asarray(angle / angle.std(), jnp.float32)[:, None]

kernel, kernel_s = kl.RBF(lengthscale=1.0), kl.RBF(lengthscale=0.5)
layer = lambda p, x: x @ p[0] + p[1]


def network(p, x):
    middle = layer(p[1], jnp.tanh(layer(p[0], x)))  # the three numbers
    return layer(p[3], jnp.tanh(layer(p[2], middle)))[:, 0], middle


def loss(p, rows, price):
    guess, middle = network(p, X[rows])
    link = kl.cka(kernel, kernel_s, middle, s[rows], estimator="unbiased")
    return ((guess - y[rows]) ** 2).mean() + price * link


@jax.jit
def train(price, steps=500):
    sizes = [(4, 32), (32, 3), (3, 32), (32, 1)]
    keys = jax.random.split(jax.random.key(0), 5)
    p = [
        (jax.random.normal(k, q) / q[0] ** 0.5, jnp.zeros(q[1]))
        for k, q in zip(keys, sizes, strict=False)
    ]
    adam = optax.adam(optax.cosine_decay_schedule(0.01, steps))

    def step(state, key):
        p, memory = state
        rows = jax.random.choice(key, 600, (256,), replace=False)
        change, memory = adam.update(jax.grad(loss)(p, rows, price), memory)
        return (optax.apply_updates(p, change), memory), None

    return jax.lax.scan(step, (p, adam.init(p)), jax.random.split(keys[4], steps))[0][0]


for price in (0.0, 10.0):
    guess, middle = network(train(price), X)
    error = np.asarray(guess[600:]) * spread + mean - water[600:]
    # look for the angle in the three numbers, with a kernel ridge
    Z = (middle - middle[:600].mean(0)) / middle[:600].std(0)
    away = jnp.abs(jnp.asarray(angle, jnp.float32))
    finder = kl.KRR(kernel, regularization=1 / 600)
    finder = finder.fit(Z[:600], away[:600] - away[:600].mean())
    miss = away[600:] - away[:600].mean() - finder.predict(Z[600:])
    found = 1 - (miss**2).mean() / away[600:].var()
    print(f"price {price}: error {error.std():.2f} mm, angle found {found:.2f}")
# price 0.0: error 2.78 mm, angle found 0.65
# price 10.0: error 2.92 mm, angle found 0.10
```
:::

(kern-train-step-2)=
### Step 2: Two losses compete

::::{figure}
:label: fig-kern-train-race

:::{anywidget} figures/train.mjs
:css: figures/start.css

{
  "figure": "race",
  "alt": "The error and CKA over 1,000 steps. Without a penalty CKA stays between 0.05 and 0.1 while the error falls. With a price of 10, CKA is close to zero after a hundred steps, and the error ends nearly as low. With a price of 100 the error falls much more slowly"
}
:::

One training. The curves are means over 20 steps.
::::

Without a penalty, the link stays: CKA is 0.07 at the start and 0.08 at the end. (For channel 3 alone it was 0.18, on [page 8.1](#kern-link-step-3).) With a price of 10, it is gone after a hundred steps, and the error comes down nearly as fast. With a price of 100, the network first cares only about the link. Its error after a hundred steps is more than twice as large, and it never catches up fully.

The network doesn't lose much here because there are many ways to read water vapour from four channels, and it finds one that doesn't show the angle.

(kern-train-step-3)=
### Step 3: HSIC or CKA?

CKA is HSIC divided by its largest possible value. So the two want the same, but as penalties they behave differently:

- **HSIC depends on the size of $\vect{z}$, if its kernel is a product.** Divide $\vect{z}$ by ten, and HSIC falls by a hundred. The network can do this for free, since the next layer can multiply by ten again. Nothing is hidden, but the penalty is gone. The network does make use of it: with a price of 10, the three numbers are only a third as large as without a penalty.
- **CKA with a product doesn't change with the size.** With an RBF of fixed length, both change with it, but CKA less.
- **The price of CKA is easier to choose.** It lies between 0 and 1, like the error of standardised data. For HSIC, the right price depends on the kernels: here it is about ten times as large.

::::{figure}
:label: fig-kern-train-cost

:::{anywidget} figures/train.mjs
:css: figures/start.css

{
  "figure": "cost",
  "alt": "Error of the water vapour against the share of the angle that kernel ridge finds, for three penalties and three prices each. Without a penalty 69 percent of the angle is found at 2.71 mm. CKA with a price of 10 is at 5 percent and 2.78 mm. The product kernel stays at 16 to 32 percent"
}
:::

Each point is a penalty with its price, the mean of five trainings. Bottom left is best.
::::

(kern-train-step-4)=
### Step 4: Batches and their bias

In each step we see only $B$ looks. How good is CKA on so few? We test it with *shuffled* pairs, where the right answer is zero.

::::{figure}
:label: fig-kern-train-bias

:::{anywidget} figures/train.mjs
:css: figures/start.css

{
  "figure": "bias",
  "alt": "Mean CKA of shuffled pairs against the size of the batch. The plain estimate is 0.41 with 8 looks, 0.13 with 32 and 0.02 with 256. The unbiased one is close to zero for all sizes"
}
:::

The mean over 400 batches, for the three numbers of the network without a penalty.
::::

**The plain CKA of a small batch is much too large.** With 8 looks, shuffled pairs give 0.41. The real pairs have a link of 0.08, and give 0.47. The reason is the diagonal of the tables: each look is exactly like itself, in $\vect{z}$ and in $s$, and in a small batch these pairs are a large part of all pairs.

The remedy is to leave out the diagonal and correct the sums [@song2012unbiased]. In kernellib this is `estimator="unbiased"`. HSIC is then right on average for each size of the batch, and CKA nearly so.

Does it matter for the training? A little, on average. With 32 looks and a price of 10, 9 % of the angle is left with the plain CKA, and 1 % with the unbiased one. The error is 2.91 mm for both. With only 8 looks, the penalty and the error are both so noisy that the error is 3.45 mm, whichever estimate we take. **So take the unbiased one, and batches of 100 looks or more.**

(kern-train-checks)=
## Does it work?

| Later days, mean of five trainings | Error | Angle, line | Angle, kernel ridge |
|:--|--:|--:|--:|
| No penalty | 2.71 mm | 59 % | 69 % |
| HSIC with a product, price 10 | 2.75 mm | 0 % | 32 % |
| HSIC with an RBF, price 100 | 2.78 mm | 0 % | 8 % |
| **CKA with an RBF, price 10** | **2.78 mm** | **0 %** | **5 %** |
| CKA with an RBF, price 100 | 3.07 mm | 0 % | 2 % |

As on [page 8.3](#kern-steer-checks), "angle" is the distance from the middle of the track, and we choose the settings of the kernel ridge on two passes that it has not seen.

- **HSIC or CKA, it hardly matters**: with five trainings, we can't tell 8 % from 5 %.
- **With an RBF in the penalty, a kernel ridge hardly finds the angle any more.** For kernel PCA with the same four channels, it was 63 %.
- **The product again leaves something**: a line finds nothing, a kernel ridge 32 %. This is [A1](#kern-train-a1).
- **The price is small**, from 2.71 to 2.78 mm. It is small, but it is there: the error grows in each of the five trainings.

Is the water vapour now free of the stripes of [page 8.2](#kern-forget)? Not quite: they go from 0.96 to 0.80 mm. But zero isn't the goal here. In our six test passes, the true water vapour is by chance about 2 mm higher at the left edge of the track and 2 mm lower at the right one. A prediction with the same mean at every angle would miss this, and would have stripes of 1.1 mm.

(kern-train-cost)=
## What it costs

| For each step | Work | Memory |
|:--|:--|:--|
| The network, with $P$ weights | $6 B P$ | $4 P$ bytes |
| The two tables and the penalty, with its derivative | about $50 B^2$ | $16 B^2$ bytes |

**Numbers check.** With $B = 256$ the penalty needs $3 \times 10^6$ operations and 1 MB ✓. This network has only 420 weights ($6 \times 10^5$ operations), so here the penalty is the larger part. With a million weights you would not notice it. It grows with the square of the batch, and not with the data.

All 80 trainings of this page, with their tests, took two and a half minutes.

(kern-train-breaks)=
## When it breaks

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#kern-train-a1), the kernel sees it | a product kernel, or a bad length | CKA is zero, and another method finds the variable | an RBF; test with a method that you didn't train against |
| [A2](#kern-train-a2), a batch is enough | small batches | a "link" that doesn't go away | the unbiased estimate, larger batches |
| … | the target goes together with $s$ | the error jumps | as in [the trap](#kern-forget-trap) of page 8.2 |

(kern-train-which)=
## Which one to take

The whole chapter in one table:

| You want | Take | Page |
|:--|:--|:--|
| to know if two variables are linked | HSIC and a permutation test | [8.1](#kern-link) |
| a regression whose *mean* doesn't depend on $s$ | one more term in the solve | [8.2](#kern-forget) |
| a short description that hides or seeks something | steered kernel PCA, if you have many inputs | [8.3](#kern-steer) |
| a network whose inside hardly knows $s$, or any other model that you train | CKA or HSIC in the training | this page |
| the best prediction, and you may use $s$ | $s$ as an input | [8.2](#kern-forget-checks) |

**Next.** HSIC compares pairs of numbers from the same look. In [chapter 9](#kern-ch9) we compare two whole sets of samples that have no pairs: do they come from the same distribution?

(kern-train-reference)=
## Words and symbols

New here is:

:::{glossary}
Unbiased estimate
: A number from a few samples that is right on average. The plain HSIC of a small batch isn't: it is too large.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape |
|:--|:--|:--|
| $\vect{x}_n$, $y_n$, $s_n$ | channels, water vapour and angle of a look | $\mathbb{R}^4$, scalars |
| $\vect{z}_n$ | the three numbers in the middle of the network | $\mathbb{R}^3$ |
| $f_{\vect{\theta}}$, $\vect{\theta}$ | the network and its weights | $\mathbb{R}^{420}$ |
| $B$ | looks in a batch | scalar |
| $\mu$ | the price of the link | scalar |
| $D$ | HSIC or CKA | scalar |
:::

The numbers, the checks and the drawing code are in GeoBench, in [`reports/kern-edge-of-track/`](https://github.com/jejjohnson/geobench/tree/main/reports/kern-edge-of-track).
