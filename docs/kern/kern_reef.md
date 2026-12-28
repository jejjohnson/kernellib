---
title: "9.3 · Don't know the inputs? Learn them"
subtitle: "Kernel tutorials · learn the kernel"
short_title: "9.3 Learn the inputs"
description: "How deep is the water over a coral reef? A satellite sees four colours, and we have a few hundred soundings. We put a small network in front of an RBF kernel, and the network learns what the kernel should see. Trained on hidden squares of the map, it has an error of 0.89 m with 300 soundings, against 0.93 for four learned lengths. One line of physics, a logarithm, brings more: 0.80. Trained on the soundings that it already knows, the network folds the data and gets worse."
label: "kern-reef"
date: "2026-12-28"
keywords: ["kernel", "deep kernel learning", "neural network", "learned features", "overfitting", "cross-validation", "water depth", "bathymetry", "Sentinel-2", "coral reef", "Florida Keys", "kernellib"]
abbreviations:
  RBF: Radial basis function, the bell-shaped kernel
  Adam: A method that goes downhill in small steps, with a step size for each number
---

+++ {"part": "abstract"}

On [page 9.1](#kern-lengths) we learned how long a kernel is, and on [page 9.2](#kern-tides) how fast it swings. Both times, the kernel looked at inputs that we gave it. Now a small neural network sits between the inputs and the kernel, and decides what the kernel sees. We use it to find the depth of the water over a coral reef from the colours of a satellite image. The network has 1,282 numbers and we have 300 soundings, so it can fool us easily. We see how to train it without this, how much it gains here (little), and what gains more: a bit of physics.

+++

(kern-reef-problem)=
## The problem

An RBF compares two inputs by their distance. This is only useful if *near* means *similar*. For the colours of the sea, it does not have to be so. Bright sand under 8 m of water and dark grass under 3 m can send up nearly the same light. We would like other coordinates, in which places with the same depth lie together. On [page 2.3](#kern-input) we wrote such a map of the inputs by hand. **What if we don't know the right one?**

### Running example: The reef off Key Largo

Sentinel-2 took a clear image of the Florida Keys on 26 January 2020. In shallow water, some of the sunlight reaches the bottom and comes back up. Water swallows red light first, then green, then blue. So the colours carry the depth. NOAA surveyed the true depth, mostly with a laser from an aircraft, and we use it as our soundings.

We cut the map into squares of 2.5 km. A third of them is hidden and only used for the test, so that hardly any test cell has a neighbour that we learned from.

| Quantity | Symbol | Value |
|:--|:--|--:|
| Soundings that we learn from | $N$ | 100, 300 or 1,000 |
| Colours of a cell: violet, blue, green, red | $\vect{x}$ | 4 numbers |
| Spread of the depth | | 3.1 m |
| Numbers that the kernel sees | $\vect{z}$ | 2 |
| Weights of the network | $\vect{\theta}$ | 1,282 |

::::{figure}
:label: fig-kern-reef-water

:::{anywidget} figures/reef.mjs
:css: figures/start.css

{
  "figure": "water",
  "alt": "Map of the water depth off Key Largo, next to the satellite image. The channel behind the reef is 5 to 8 metres deep, the reef is a band of about 3 to 5 metres, and behind it the bottom drops below 14 metres. The maps from the colours show the same shapes"
}
:::

The surveyed depth, and three maps that we make from the colours and 300 soundings.
::::

(kern-reef-idea)=
## The idea

**ELI5: sort the photos before you compare them.** Somebody gives you holiday photos and asks: which were taken at the same beach? If you compare them pixel by pixel, you fail, because the light is different in each. A helper who first writes down two notes for each photo, like *how much sand* and *how big the waves are*, makes the job easy. But the helper must learn which notes are useful. If you only praise them for photos that they already know, they write down *photo 17*, *photo 18*. That is perfect for these photos and useless for the next one.

The helper is the network, and the comparing is the kernel.

:::{prf:algorithm} Learn the inputs of a kernel
**Input:** samples with their targets, a small network, and an RBF of length 1.

1. Send every input through the network. The kernel compares the outputs.
2. In each step, pick half of the squares at random, and solve the kernel ridge on them.
3. Predict the other half. Follow the gradient of this error for all weights and the ridge.
4. After the last step, solve once with all samples.

**Output:** a map of the inputs, and a kernel ridge on top of it.
:::

(kern-reef-model)=
## What we assume

:::{prf:assumption} The answer is in the inputs
:label: kern-reef-a1
:enumerator: A1

Cells with the same colours have about the same depth. A network can bend and drop inputs, but it can't add what they don't hold.
:::

:::{prf:assumption} New places look like the known ones
:label: kern-reef-a2
:enumerator: A2

The colours of the new cells come from the same water, the same sky and the same sensor.
:::

:::{prf:assumption} Enough samples to hide some
:label: kern-reef-a3
:enumerator: A3

Each half of the squares holds all kinds of bottoms and depths.
:::

(kern-reef-step-1)=
### Step 1: A network in front of the kernel

$$
k_{\vect{\theta}}(\vect{x}, \vect{x}') = \exp\!\big( {-\tfrac{1}{2}} \lVert \vect{z} - \vect{z}' \rVert^2 \big), \qquad \vect{z} = \vect{g}(\vect{x}; \vect{\theta})
$$ (kern-reef-eq-kernel)

Here $\vect{g}$ is the network. This is called deep kernel learning [@wilson2016]. The kernel stays valid for any network, since we only change its inputs, as on [page 2.3](#kern-input). The RBF needs no length of its own: if the network doubles its outputs, this is the same as half the length.

The four learned lengths of [page 9.1](#kern-lengths) are the smallest network of this kind. They stretch each colour and mix nothing. So they are our rival: four numbers against 1,282.

(kern-reef-step-2)=
### Step 2: Hide squares, or the network cheats

The network has four times as many weights as we have soundings. If the training looks at the error of the same soundings that the kernel ridge has learned from, there is an easy way out: push all points far away from each other. Then each one only sees itself, and its error is nearly zero.

::::{figure}
:label: fig-kern-reef-seen

:::{anywidget} figures/reef.mjs
:css: figures/start.css

{
  "figure": "seen",
  "alt": "Errors against the steps of training. With hidden squares, the error in the test squares falls to 0.74 metres. Without them, the error at the soundings falls to 0.30 metres, and the error in the test squares rises again from 0.87 to 0.93 metres"
}
:::

The same network, the same start and the same 300 soundings. Only the question in the training is different.
::::

This is what happens on the right. The error at the soundings goes down to 0.30 m, and the error elsewhere goes *up* after step 100. We can also see the pushing: a small step in the colours becomes 7.8 times as long after the network, against 2.0 times when we hide squares (300 soundings, middle of ten draws). People have found the same for deep kernels with a likelihood in place of our error [@ober2021].

So we use the held-out error of [page 9.1](#kern-lengths-step-1) again, with whole squares. In each step we draw new halves. This keeps the network from getting used to one of them.

(kern-reef-step-3)=
### Step 3: Look at what the kernel sees

::::{figure}
:label: fig-kern-reef-sees

:::{anywidget} figures/reef.mjs
:css: figures/start.css

{
  "figure": "sees",
  "alt": "Left: green against blue reflectance of 300 cells, coloured by depth, with shallow and deep cells close together near dark colours. Right: the two outputs of the network. Deep cells, middle depths and shallow cells lie in different places, several lengths of the kernel apart"
}
:::

Each point is a sounding. Move the slider to follow the training.
::::

On the left, all dark cells lie in one corner, with shallow grass right next to deep water. On the right, after the training, the deepest cells and the shallowest ones are several lengths apart. The kernel ridge can now give them different depths, and can still average over many neighbours.

:::{dropdown} Code: a network in `Warped`, trained through `KRR`

`Warped` takes any function of one input, and JAX sends the gradient through the solve.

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
page = urllib.request.urlopen(HOME + "figures/reef.mjs", timeout=60).read().decode()
data = json.loads(re.search(r"JSON\.parse\(`(.*?)`\)", page, re.S)[1])
numbers = lambda text, unit: np.frombuffer(base64.b64decode(text), "<i2") / unit
light, new = (numbers(d["light"], 1e4).reshape(-1, 4) for d in (data, data["new"]))
depth, truth = (numbers(d["depth"], 1000) for d in (data, data["new"]))  # m
square = jnp.asarray(data["square"])  # which square each sounding lies in

scaled = lambda v: jnp.asarray((v - light.mean(0)) / light.std(0), jnp.float32)
X, Xnew = scaled(light), scaled(new)  # (300, 4) and (1000, 4)
y = jnp.asarray((depth - depth.mean()) / depth.std(), jnp.float32)


def network(layers, x):
    *inner, (W, b) = layers
    for V, c in inner:
        x = jnp.tanh(V @ x + c)
    return W @ x + b


def predict(dials, learn, ask):
    kernel = kl.Warped(kl.RBF(), lambda x: network(dials["layers"], x))
    ridge = 1e-3 + jnp.exp(dials["ridge"])
    model = kl.KRR(kernel, regularization=ridge / len(learn))
    return model.fit(X[learn], y[learn]).predict(ask)


def error(dials, key):
    # half of the squares learn, the other half judges, a new half in each step
    order = jnp.argsort(jax.random.uniform(key, (200,))[square])
    learn, ask = order[:150], order[150:]
    # the square at the cut has soundings on both sides: it learns, but doesn't judge
    counts = square[ask] != square[learn[-1]]
    errors = predict(dials, learn, X[ask]) - y[ask]
    return (counts * errors**2).sum() / counts.sum()


adam = optax.adam(optax.cosine_decay_schedule(3e-3, 1000))


@jax.jit
def step(dials, memory, key):
    move, memory = adam.update(jax.grad(error)(dials, key), memory)
    return optax.apply_updates(dials, move), memory


keys = jax.random.split(jax.random.key(0), 1003)
sizes = [(32, 4), (32, 32), (2, 32)]
layers = [
    (jax.random.normal(k, s) / s[1] ** 0.5, jnp.zeros(s[0]))
    for k, s in zip(keys, sizes, strict=False)
]
dials = {"layers": layers, "ridge": jnp.log(0.1)}
memory = adam.init(dials)
for i in range(1001):
    if i in (0, 100, 1000):
        guess = predict(dials, jnp.arange(300), Xnew) * depth.std() + depth.mean()
        miss = float(jnp.sqrt(((guess - truth) ** 2).mean()))
        print(f"{i} steps: error in the hidden squares {miss:.2f} m")
    dials, memory = step(dials, memory, keys[3 + i % 1000])
# 0 steps: error in the hidden squares 2.93 m
# 100 steps: error in the hidden squares 1.00 m
# 1000 steps: error in the hidden squares 0.92 m
# (four learned lengths have 1.02 m in these 1,000 cells)
```
:::

(kern-reef-checks)=
## Does it work?

| Means of ten draws | 100 soundings | 300 | 1,000 |
|:--|--:|--:|--:|
| The mean depth | 3.18 m | 3.15 m | 3.17 m |
| Straight line on the logarithms | 1.76 m | 1.65 m | 1.50 m |
| Colours, four learned lengths | 1.28 m | 0.93 m | 0.75 m |
| **Colours, a network** | 1.19 m | 0.89 m | 0.73 m |
| … trained without hidden squares | 1.49 m | 1.05 m | 0.71 m |
| **Logarithms, four learned lengths** | **0.85 m** | 0.80 m | 0.62 m |
| Logarithms, a network | 0.92 m | **0.76 m** | **0.61 m** |

::::{figure}
:label: fig-kern-reef-samples

:::{anywidget} figures/reef.mjs
:css: figures/start.css

{
  "figure": "samples",
  "alt": "Error against the number of soundings for ten draws. The network on the colours lies just below the four lengths. The logarithms with four lengths lie clearly below both"
}
:::

Thin lines are single draws. They differ more from each other than the methods do.
::::

- **The network gains little.** It is 3 to 7 % better than four lengths, and wins in 6, 8 and 6 of ten draws. Another random start of the same network moves the error as much: six starts on one draw gave 0.74 to 0.90 m.
- **A logarithm gains more.** Light fades in water by the same *factor* with every metre, so its logarithm falls in a straight line. People have used this for a long time [@stumpf2003]. With 100 soundings, this one line is worth more than four times as much as the network.
- **On top of the logarithm**, the network no longer wins clearly: worse with 100 soundings, a bit better with 300 and 1,000.
- **With 1,000 soundings, cheating stops mattering.** Without hidden squares the network is as good as with them. Probably there is no room left to push so many points apart in two dimensions.

So the network found by itself a part of what we could have told it. This is the use of it: for inputs where nobody has such a line of physics.

(kern-reef-cost)=
## What it costs

| Step | Work | Memory |
|:--|:--|:--|
| One step of the training, with $B$ samples on each side | about $3 B^3$ for the solve and its gradient | $8 \times 3 B^2$ bytes |
| $T$ steps | $3 T B^3$ | |
| The last solve, with all samples | $N^3 / 3$ | $8 N^2$ bytes |

**Numbers check.** $B = 250$ and $T = 1{,}000$: $3 \times 1000 \times 250^3 = 4.7 \times 10^{10}$ operations. We measured 5 seconds on one core, so 9 billion operations a second ✓. The network itself costs less than a tenth of this.

All fits of this page, 155 trainings, took three minutes on four cores (ten minutes on one).

(kern-reef-breaks)=
## When it breaks

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#kern-reef-a1), the answer is in the inputs | dark grass looks like deep water | errors in patches, whatever the network | more inputs, like the colours of the neighbours |
| [A2](#kern-reef-a2), the same conditions | another day, with other water and another sun | see below | soundings from that day |
| [A3](#kern-reef-a3), enough samples | 100 soundings or fewer | a large spread between draws | the logarithms, and four lengths |
| … | a training without hidden samples | a tiny error at the soundings, a large one elsewhere | hide whole squares |

**Another day breaks everything here.** We took the kernels learned on 26 January 2020 with 300 soundings, and gave them the colours of the same places on three other clear days. The network has errors of 4.6, 2.5 and 1.6 m in place of 0.9. The four lengths on logarithms have 4.3, 2.6 and 1.7 m. The first of these is worse than the mean depth. Learning the inputs does not help, because the training never saw that the light can change.

(kern-reef-which)=
## Which one to take

| You have | Take |
|:--|:--|
| a formula for how the input should enter | the formula, as on [page 2.3](#kern-input), and learned lengths |
| few inputs, few samples | learned lengths, on [page 9.1](#kern-lengths) |
| many inputs of the same kind (pixels, channels), 1,000 samples or more | a network in front, trained on held-out groups |
| very many samples | a plain network, or a network with a kernel on its last layer |

**Next.** Here a network feeds a kernel. On the [next page](#kern-wide) we ask if a network without any kernel is already one.

(kern-reef-reference)=
## Words and symbols

New here is:

:::{glossary}
Deep kernel
: A kernel on the outputs of a neural network. The network and the kernel learn together.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape |
|:--|:--|:--|
| $\vect{x}$ | the colours of a cell | $\mathbb{R}^4$ |
| $\vect{g}$, $\vect{\theta}$ | the network and its weights | $\mathbb{R}^4 \to \mathbb{R}^2$, and 1,282 numbers |
| $\vect{z}$ | the outputs of the network, which the kernel sees | $\mathbb{R}^2$ |
| $N$, $B$, $T$ | soundings, samples on each side of a step, and steps | scalars |
:::

The numbers, the checks and the drawing code are in GeoBench, in [`reports/kern-reef-depth/`](https://github.com/jejjohnson/geobench/tree/main/reports/kern-reef-depth). The image is a public Copernicus Sentinel-2 scene, and the depths are from NOAA's Continuously Updated Digital Elevation Model.
