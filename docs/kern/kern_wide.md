---
title: "9.4 · Is a network already a kernel?"
subtitle: "Kernel tutorials · learn the kernel"
short_title: "9.4 Is a network a kernel?"
description: "We train plain networks with 16 to 4,096 units to find the depth of a reef from the colours of a satellite image. No kernel is in sight. But the wider the network, the closer it comes to a kernel ridge with a fixed kernel, the tangent kernel: from 0.34 m away to 0.10 m. We write down this kernel, watch it move during the training (97 % with 16 units, 1 % with 4,096), and see what it is good for."
label: "kern-wide"
date: "2026-12-28"
keywords: ["kernel", "neural tangent kernel", "NTK", "arc-cosine kernel", "random features", "neural network", "infinite width", "gradient descent", "water depth", "Sentinel-2", "Florida Keys", "kernellib"]
abbreviations:
  RBF: Radial basis function, the bell-shaped kernel
  NTK: Neural tangent kernel
  ReLU: "The function max(0, x)"
---

+++ {"part": "abstract"}

On the [last page](#kern-reef), a network stood in front of a kernel. Now we take the kernel away and train a plain network with one hidden layer. Nobody chose a kernel, but there is one inside. If the network is wide, its training is a kernel method with a kernel that we can write in one line. We compute this kernel for the reef off Key Largo, and check how wide a network must be before it behaves like it. We also see the other side: a narrow network changes its own kernel while it learns. This is what we mean by *learning features*.

+++

(kern-wide-problem)=
## The problem

A kernel method and a neural network look like two different worlds. One solves a linear system, and we choose the kernel. The other goes downhill step by step, and we choose layers. Yet for very wide networks, people proved that the two are the same [@jacot2018]. **Which kernel is it? And is our network wide enough for this to matter?**

### Running example: The reef again

We use the Sentinel-2 image and the soundings off Key Largo from the [last page](#kern-reef-problem). The inputs are the logarithms of the four colours, and a constant 1. We learn from 300 soundings, and test in squares of 2.5 km that were hidden as a whole. We repeat everything for five draws.

| Quantity | Symbol | Value |
|:--|:--|--:|
| Soundings that we learn from | $N$ | 300 |
| Inputs, with the constant | $D$ | 5 |
| Units in the hidden layer | $M$ | 16 to 4,096 |
| Weights | $\vect{\theta}$ | 96 to 24,576 |

::::{figure}
:label: fig-kern-wide-curve

:::{anywidget} figures/wide.mjs
:css: figures/start.css

{
  "figure": "curve",
  "alt": "Depth along a line from dark to bright colours. The curve of the trained network with 16 units and the curve of the tangent kernel have the same shape but differ by half a metre. With 4,096 units they lie nearly on top of each other"
}
:::

A walk through the soundings, from dark to bright water. Move the slider: the network comes to the dashed line of the kernel.
::::

(kern-wide-idea)=
## The idea

**ELI5: a big choir.** You conduct a small choir of 16 people and want another sound. Each singer has to change a lot, and after the rehearsal they are different singers. With a choir of 4,000 people it is enough if each one changes by a hair. After the rehearsal, everyone still sings nearly as before, but the sound of the whole choir is new.

If each unit hardly changes, we can treat the network as a straight line in its weights. A model that is linear in its weights, with fixed features, is a kernel method. The features are the slopes: how much does the output change if I turn this weight?

:::{prf:algorithm} Find the kernel inside a network
**Input:** a network with its starting weights.

1. For each input, compute the gradient of the output with respect to all weights.
2. The kernel of two inputs is the inner product of their two gradients.
3. Train the network and compute the kernel again.

**Output:** if the kernel has not moved, the network was a kernel method. If it has, the network has learned features.
:::

(kern-wide-model)=
## What we assume

:::{prf:assumption} A wide network
:label: kern-wide-a1
:enumerator: A1

The hidden layer has many more units than we have samples.
:::

:::{prf:assumption} A random start of the right size
:label: kern-wide-a2
:enumerator: A2

All weights start as standard normal numbers, and the output is divided by $\sqrt{M}$.
:::

:::{prf:assumption} Small steps downhill
:label: kern-wide-a3
:enumerator: A3

We use plain gradient descent on the squared error, with a small step and all samples in every step.
:::

(kern-wide-step-1)=
### Step 1: Train only the last layer

$$
f(\vect{x}) = \frac{1}{\sqrt{M}} \sum_{m=1}^{M} a_m \, \max(0, \vect{w}_m^\top \vect{x})
$$ (kern-wide-eq-network)

Leave the $\vect{w}_m$ at their random start and train only the $a_m$. Then $\max(0, \vect{w}_m^\top \vect{x})$ are fixed random features, and this is ridge regression on [features](#kern-basis). With more and more units, the inner product of the features goes to a formula:

$$
k_{\text{arc}}(\vect{x}, \vect{x}') = \frac{\lVert \vect{x} \rVert \lVert \vect{x}' \rVert}{2 \pi} \big( \sin \varphi + (\pi - \varphi) \cos \varphi \big)
$$ (kern-wide-eq-arc)

Here $\varphi$ is the angle between the two inputs. This is the arc-cosine kernel [@cho2009]. It has no length. Two inputs are alike if they point in the same direction.

(kern-wide-step-2)=
### Step 2: Train both layers

Now the $\vect{w}_m$ learn, too, and each one gives more features. The slope of $f$ with respect to $\vect{w}_m$ is $a_m \vect{x}$ where the unit is on, and zero where it is off. Two inputs at the angle $\varphi$ switch on the same unit with the probability $(\pi - \varphi) / 2\pi$. So we only have to add one term:

$$
k_{\text{NTK}}(\vect{x}, \vect{x}') = k_{\text{arc}}(\vect{x}, \vect{x}') + \vect{x}^\top \vect{x}' \, \frac{\pi - \varphi}{2 \pi}
$$ (kern-wide-eq-ntk)

This is the neural tangent kernel, NTK.

::::{figure}
:label: fig-kern-wide-angle

:::{anywidget} figures/wide.mjs
:css: figures/start.css

{
  "figure": "angle",
  "alt": "Two kernels against the angle between the inputs, from random units. With 16 units the lines are rough and far from the dashed limits. With 4,096 units they lie on them"
}
:::

The kernels for two inputs of length 1. The more units, the closer the random sums come to the formulas.
::::

(kern-wide-step-3)=
### Step 3: The training is a kernel ridge that stops early

If the kernel stays fixed, gradient descent on the network does the same as gradient descent on kernel regression. After $T$ steps of size $\eta$, a direction of the data with the eigenvalue $\lambda$ is learned to the share

$$
1 - (1 - \eta \lambda)^T
$$ (kern-wide-eq-share)

Large eigenvalues are learned in a few steps, and small ones nearly never. A kernel ridge does something similar, with the share $\lambda / (\lambda + \sigma^2)$. So stopping early works like a ridge, $\sigma^2 \approx 1 / (\eta T)$. This is why a network with 24,576 weights and 300 samples does not go wild.

:::{dropdown} Code: the kernel before and after the training, with `FeatureKernel`

`FeatureKernel` makes a kernel from any list of features. Here the features are the gradient. To keep it short, we take 5,000 steps and one draw.

```python
import base64
import json
import re
import urllib.request

import jax
import jax.numpy as jnp
import kernellib as kl
import numpy as np

HOME = "https://raw.githubusercontent.com/jejjohnson/kernellib/main/docs/kern/"
page = urllib.request.urlopen(HOME + "figures/wide.mjs", timeout=60).read().decode()
data = json.loads(re.search(r"JSON\.parse\(`(.*?)`\)", page, re.S)[1])
numbers = lambda text, unit: np.frombuffer(base64.b64decode(text), "<i2") / unit
logs, new = (numbers(d["logs"], 1000).reshape(-1, 4) for d in (data, data["new"]))
depth, truth = np.array(data["depth"]), numbers(data["new"]["depth"], 1000)  # m

# the logarithms of the colours, and a constant 1 as the fifth input
inputs = lambda v: jnp.asarray(
    np.c_[(v - logs.mean(0)) / logs.std(0), np.ones(len(v))], jnp.float32
)
X, Xnew = inputs(logs), inputs(new)  # (300, 5) and (1000, 5)
y = jnp.asarray((depth - depth.mean()) / depth.std(), jnp.float32)
metres = lambda v: float(jnp.sqrt((v**2).mean()) * depth.std())
right = jnp.asarray((truth - depth.mean()) / depth.std())


def tangent_kernel(A, B):
    """Infinitely many units, both layers learn."""
    sizes = jnp.linalg.norm(A, axis=1)[:, None] * jnp.linalg.norm(B, axis=1)
    cosine = jnp.clip(A @ B.T / sizes, -1, 1)
    angle = jnp.arccos(cosine)
    last = sizes * (jnp.sin(angle) + (jnp.pi - angle) * cosine)
    return (last + A @ B.T * (jnp.pi - angle)) / (2 * jnp.pi)


def network(weights, x):
    W, a = weights
    return a @ jax.nn.relu(W @ x) / jnp.sqrt(len(a))


def start(units):
    one, two = jax.random.split(jax.random.key(0))
    W = jax.random.normal(one, (units // 2, 5))
    a = jax.random.normal(two, (units // 2,))
    return jnp.concatenate([W, W]), jnp.concatenate([a, -a])  # zero at the start


# the same descent, on the kernel and on two networks
K = tangent_kernel(X, X)
values, vectors = jnp.linalg.eigh(K)
size, steps = 0.5 / values[-1], 5000


@jax.jit
def train(weights):
    loss = lambda w: ((jax.vmap(lambda x: network(w, x))(X) - y) ** 2).sum() / 2
    move = lambda w, _: (
        jax.tree.map(lambda v, g: v - size * g, w, jax.grad(loss)(w)),
        None,
    )
    return jax.lax.scan(move, weights, length=steps)[0]


done = (1 - (1 - size * jnp.maximum(values, 1e-6)) ** steps) / jnp.maximum(values, 1e-6)
limit = tangent_kernel(Xnew, X) @ (vectors @ (done * (vectors.T @ y)))
print(f"kernel: error {metres(limit - right):.2f} m")

for units in (16, 1024):
    before = start(units)
    after = train(before)
    guess = jax.vmap(lambda x, w=after: network(w, x))(Xnew)
    # the gradient with respect to all weights is the list of features
    grams = [
        kl.FeatureKernel(
            lambda x, w=w: jax.flatten_util.ravel_pytree(jax.grad(network)(w, x))[0]
        )(X, X)
        for w in (before, after)
    ]
    far = lambda A, B: float(jnp.linalg.norm(A - B) / jnp.linalg.norm(B))
    print(
        f"{units} units: error {metres(guess - right):.2f} m, "
        f"from the kernel {metres(guess - limit):.2f} m; "
        f"start against limit {far(grams[0], K):.2f}, moved {far(grams[1], grams[0]):.2f}"
    )
# kernel: error 0.69 m
# 16 units: error 0.94 m, from the kernel 0.44 m; start against limit 0.86, moved 0.34
# 1024 units: error 0.68 m, from the kernel 0.10 m; start against limit 0.05, moved 0.02
```
:::

(kern-wide-checks)=
## Does it work?

| Means of five draws | 16 units | 64 | 256 | 1,024 | 4,096 |
|:--|--:|--:|--:|--:|--:|
| Network against kernel, in the hidden squares | 0.34 m | 0.34 m | 0.19 m | 0.17 m | 0.10 m |
| Kernel at the start against the formula | 61 % | 30 % | 15 % | 12 % | 5 % |
| How far the kernel moves in the training | 97 % | 39 % | 12 % | 3.3 % | 1.0 % |

::::{figure}
:label: fig-kern-wide-shrink

:::{anywidget} figures/wide.mjs
:css: figures/start.css

{
  "figure": "shrink",
  "alt": "Three quantities against the number of units on logarithmic axes. All of them fall. The movement of the kernel falls fastest, from about 1 to 0.01"
}
:::

Points are single draws, lines are their means.
::::

- **The network does come to the kernel**, but slowly. With four times as many units, the start comes twice as close to the formula, like every mean of random numbers ($1 / \sqrt{M}$).
- **The kernel stops moving faster than that.** With four times as many units, it moves only a third as much. People call this *lazy training* [@chizat2019].
- **With 16 units there is no fixed kernel.** It changes by as much as its own size.

And which one is *better*?

| Error in the hidden squares, means of five draws | |
|:--|--:|
| Trained networks, 16 to 4,096 units | 0.85 to 0.90 m |
| Tangent kernel, trained as long | 0.94 m |
| Tangent kernel, with a tuned ridge | 0.92 m |
| Arc-cosine kernel, with a tuned ridge | 0.89 m |
| RBF with four learned lengths, from the [last page](#kern-reef-checks) | **0.77 m** |

::::{figure}
:label: fig-kern-wide-widths

:::{anywidget} figures/wide.mjs
:css: figures/start.css

{
  "figure": "widths",
  "alt": "Error in the hidden squares against the number of units. The trained network stays between 0.85 and 0.90 metres. A ridge with the kernel of the start is worse at 16 units, at 1.12 metres, and equal for more"
}
:::

The draws differ a lot from each other: the third one is hard for every method.
::::

- **The width hardly matters here.** 16 units are as good as 4,096, or as infinitely many.
- **Narrow networks learn features, and it shows.** We take the kernel of a network with 16 units and use it in a kernel ridge. With the kernel of the start, the error is 1.12 m. With the kernel after the training, it is 0.91 m, and better in all five draws. With 64 units or more, there is no such gain.
- **None of them beats the RBF with learned lengths.** It can stretch the colours, and the tangent kernel can't.

(kern-wide-cost)=
## What it costs

| Way | Work | Memory |
|:--|:--|:--|
| Train a network, $T$ steps | about $6 T N M D$ | $4 N M$ bytes |
| The tangent kernel, for any width and any $T$ | $9 N^3$ for the eigenvalues | $8 N^2$ bytes |

**Numbers check.** $T = 20{,}000$, $N = 300$, $M = 4{,}096$ and $D = 5$: $6 \times 20{,}000 \times 300 \times 4096 \times 5 = 7.4 \times 10^{11}$ operations. We measured about two minutes on one core, so 6 billion operations a second ✓. The kernel gives the infinitely wide network in 0.3 seconds. With 100,000 samples it is the other way round, since $N^3$ grows fastest.

All fits of this page took three minutes on four cores (13 minutes on one).

(kern-wide-breaks)=
## When it breaks

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#kern-wide-a1), a wide network | few units | the kernel moves in the training | that can be good: the network learns features |
| [A2](#kern-wide-a2), the size of the start | another scaling, like $1/M$ | the kernel moves at any width | the tangent kernel does not describe this network |
| [A3](#kern-wide-a3), small steps | large steps, or Adam | another end point | small steps, if you want to compare |
| … | deep networks with many samples | the network wins | [page 9.3](#kern-reef), or the network itself |

(kern-wide-which)=
## Which one to take

| You want | Take |
|:--|:--|
| a good answer from a few hundred samples | an RBF with learned lengths, on [page 9.1](#kern-lengths) |
| to know what a wide network would say | the tangent kernel, in one solve |
| to see if your network learns features | its kernel before and after the training |
| to learn from very many samples | a network |

**Next.** This was the last page on learning a kernel. [Part III](#kern-part-3) uses kernels for something else: to compare whole data sets.

(kern-wide-reference)=
## Words and symbols

New here are:

:::{glossary}
Arc-cosine kernel
: The kernel of a wide layer of random ReLU units. It depends on the angle between two inputs.

Tangent kernel
: The inner product of the gradients of a network's output with respect to all its weights. Also called NTK.

Lazy training
: A training in which the weights hardly move, so that the tangent kernel stays the same.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape |
|:--|:--|:--|
| $\vect{x}$ | the logarithms of the four colours, and a 1 | $\mathbb{R}^5$ |
| $\vect{w}_m$, $a_m$ | the weights of unit $m$ | $\mathbb{R}^5$, scalar |
| $M$, $N$, $D$ | units, samples, inputs | scalars |
| $\varphi$ | the angle between two inputs | scalar |
| $\eta$, $T$ | size and number of the steps | scalars |
| $\lambda$ | an eigenvalue of the kernel matrix | scalar |
:::

The numbers, the checks and the drawing code are in GeoBench, in [`reports/kern-reef-depth/`](https://github.com/jejjohnson/geobench/tree/main/reports/kern-reef-depth). Each unit starts twice, with opposite signs in the last layer, so that the network is exactly zero before the training. The theory for deeper networks is in @lee2019.
