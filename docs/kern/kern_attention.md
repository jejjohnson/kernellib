---
title: "5.5 · Kernel smoothing → attention"
subtitle: "Kernel tutorials · predict"
short_title: "5.5 Attention"
description: "Attention is a kernel smoother that learns what near means. We start from an average of the neighbours, turn it into an attention head, and train it on maps of the sea level in the Pacific. The head learns by itself that waves move to the west, and with which speed."
label: "kern-attention"
date: "2026-12-27"
keywords: ["kernel", "attention", "softmax", "query", "key", "value", "kernel smoothing", "Rossby waves", "sea level", "altimetry", "Performer", "low rank", "kernellib"]
abbreviations:
  RBF: Radial basis function, the bell-shaped kernel
---

+++ {"part": "abstract"}

On the last page, a place listened to its neighbours, and we said who the neighbours are. In a neural network, the attention does the same, but it learns whom to listen to. In this tutorial we go from one to the other in three small steps, and nothing is lost on the way: the softmax is the sum of an RBF smoother, and the queries and keys are its places, moved by two matrices. Then we train one attention head on weekly maps of the sea level between Hawaii and Mexico. It should say how the map looks eight weeks later. A smoother has an error of 7.3 cm, the head 6.3 cm. It has learned to look to the east, because waves in the ocean move to the west, and its speed for each latitude is close to the one in the textbook. We also see what doesn't help here: a second head, a low rank and random features. To listen to a few cells only is enough.

+++

(kern-attention-problem)=
## The problem

A {term}`kernel smoothing` average works if the near ones know the answer. But what if they don't? In a sentence, the word "it" needs a word from ten words before. In the ocean, a hill of water that is here next month is somewhere else today. **How can a smoother find out by itself who is worth listening to?**

### Running example: Slow waves in the Pacific

The sea is not flat. There are hills and valleys of some 10 cm, a few hundred kilometers wide, and satellites with altimeters measure them. In most of the ocean they move to the west, a few kilometers a day. The large ones are Rossby waves, and the smaller ones are eddies [@chelton1996]. It is the pattern that moves, not the water.

We take one map a week, from 2018 to 2024, between Hawaii and Mexico. From the map of today we want to guess the map **eight weeks later**. This is just a test to see what a method can learn. A real forecast would use more than one map.

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Region: 180° W to 125° W, 8° N to 36° N | — | — | — |
| Cells of half a degree | $N$ | 6,324 | — |
| Pairs of maps, 2018 to 2022, to learn from | $T$ | 253 | — |
| Pairs of maps, 2023 and 2024, for the test | — | 96 | — |
| How much the level varies, the error if we always say the mean | — | 8.0 | cm |
| Error if we say that nothing changes | — | 8.8 | cm |

The level is counted from the mean of its map, and from the mean of the place in the first five years.

::::{figure}
:label: fig-kern-attention-drift

:::{anywidget} figures/attention.mjs
:css: figures/start.css

{
  "figure": "drift",
  "alt": "A map of the sea level with blue valleys and orange hills. Two circles: the dashed one is 3 degrees to the east of the full one and lies in a deep valley. Eight weeks later the valley is in the full circle"
}
:::

Move the slider, and follow the blue valley in the dashed circle. After eight weeks it is in the full circle. We have picked a clear case here. Click to try other places.
::::

"Nothing changes" is worse than the mean. After eight weeks, the hills are not where they were. So the neighbours of a place are the wrong ones to ask.

::::{figure}
:label: fig-kern-attention-streaks

:::{anywidget} figures/attention.mjs
:css: figures/start.css

{
  "figure": "streaks",
  "alt": "Longitude from left to right, time from below to above. Blue and orange stripes run from the lower right to the upper left. A dashed line with the learned speed is parallel to them"
}
:::

The same data at one latitude, with the time from below to above. Each stripe is a hill or a valley that moves to the west. In the south they are fast, in the north slow.
::::

:::{dropdown} Code: three latitudes

The figures of this page carry three latitudes for two years with them. This is enough for a small version of the experiment.

```python
import base64
import json
import re
import urllib.request

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

HOME = "https://raw.githubusercontent.com/jejjohnson/kernellib/main/docs/kern/"
page = (
    urllib.request.urlopen(HOME + "figures/attention.mjs", timeout=60).read().decode()
)
strips = json.loads(re.search(r"JSON\.parse\(`(.*?)`\)", page, re.S)[1])["strips"]
level = [np.frombuffer(base64.b64decode(v), np.int8) for v in strips.values()]
level = np.stack(level).reshape(3, 104, 111) / 4  # 13, 22, 31 °N; weeks; longitudes. cm
level = np.where(level == -32, 0, level)  # one cell is land
east = jnp.arange(111) / 2  # degrees from 180° W
learn, test = level[:, :52], level[:, 52:]
```
:::

(kern-attention-idea)=
## The idea

**ELI5: whom do you ask?** You want to know how the weather will be tomorrow. A smoother asks the people in your street. But they only know the weather of now, and it is the same as yours. It is better to call somebody in the direction where the wind comes from. After some phone calls you know whom to call. In the tropics it is a person in the east, and in Europe a person in the west.

Attention does this with three roles:

- the **query** is what a place asks: "I am at 20° N, who knows about my future?"
- the **key** is what each place says about itself: "I am at 151° W, 20° N."
- the **value** is what it tells you, if you listen: "I am at −29 cm."

If query and key fit together, the value counts a lot.

:::{prf:algorithm} One attention head, learned from pairs
**Input:** what we know of each place $\vect{z}_i$, values $\vect{y}$ now and $\vect{b}$ later, for many times.

1. Queries $\vect{q}_i = \mat{W}_q^\top \vect{z}_i$ and keys $\vect{k}_n = \mat{W}_k^\top \vect{x}_n$.
2. Scores $s_{in} = \vect{q}_i^\top \vect{k}_n - \tfrac12 \lVert \vect{k}_n \rVert^2$.
3. Shares $p_{in} = \exp(s_{in}) / \sum_m \exp(s_{im})$. This is the softmax.
4. The guess: $f_i = a \sum_n p_{in} \, y_n$.
5. Change $\mat{W}_q$, $\mat{W}_k$ and $a$ a little, so that $f_i$ comes closer to $b_i$. Repeat.

**Output:** the two matrices and $a$. They work for each new map.
:::

(kern-attention-model)=
## What we assume

:::{prf:assumption} The guess is an average of what is there
:label: kern-attention-a1
:enumerator: A1

All shares are positive and add up to one. So a head can move a value, and with $a$ make it weaker, but it can't take a difference.
:::

:::{aside}
**A1 breaks** if the answer is a slope or a difference. Then one needs several heads with weights of both signs, or layers after the head.
:::

:::{prf:assumption} The same rule holds at all times
:label: kern-attention-a2
:enumerator: A2

The head learns once whom to ask. Here the scores depend only on the places, so it is the same in summer and in winter.
:::

:::{aside}
**A2 breaks** if the direction depends on what is happening. Then the state must be a part of the query. See [step 2](#kern-attention-step-2).
:::

:::{prf:assumption} There are many examples
:label: kern-attention-a3
:enumerator: A3

A smoother has one setting. A head has two matrices, and they need data. Here each pair of maps gives thousands of examples.
:::

:::{aside}
**A3 breaks** with little data. For the 600 buoys of the [last page](#kern-smooth), we would stay with a smoother or a solve.
:::

(kern-attention-step-1)=
### Step 1: The softmax was there all the time

We begin with the average of the last page. The RBF, with places divided by the width, is $k = \exp(-\tfrac12 \lVert \vect{q} - \vect{k}_n \rVert^2)$. Multiply the square out:

$$
\begin{aligned}
p_n &= \frac{\exp(-\tfrac12 \lVert \vect{q} - \vect{k}_n \rVert^2)}{\sum_m \exp(-\tfrac12 \lVert \vect{q} - \vect{k}_m \rVert^2)} \\
&= \frac{\exp(\vect{q}^\top \vect{k}_n - \tfrac12 \lVert \vect{k}_n \rVert^2)}{\sum_m \exp(\vect{q}^\top \vect{k}_m - \tfrac12 \lVert \vect{k}_m \rVert^2)}
\end{aligned}
$$ (kern-attention-eq-softmax)

The part $-\tfrac12 \lVert \vect{q} \rVert^2$ is the same above and below, so it cancels. What is left is a softmax of dot products. The attention in a transformer [@vaswani2017] is this formula without $\tfrac12 \lVert \vect{k}_n \rVert^2$. If all keys have the same length, then this part cancels too, and the two are the same. If not, a long key is heard more often. **So an attention head is a kernel smoother, and the RBF is its kernel** [@tsai2019].

(In a transformer, the dot product is also divided by $\sqrt{D_q}$, with $D_q$ the length of the query. This is one common width for all heads, so that the shares are not too sharp at the start.)

(kern-attention-step-2)=
### Step 2: Let the places move

In the smoother, query and key are the same thing: the place, divided by the width. The only new idea of attention is that they may be different:

$$
\vect{q}_i = \mat{W}_q^\top \vect{z}_i, \qquad \vect{k}_n = \mat{W}_k^\top \vect{x}_n
$$ (kern-attention-eq-qk)

Here $\vect{x}_n$ is the place, east and north. The query can know a bit more. We give it $\vect{z}_i$ with eleven numbers: a one, the place, and eight broad bumps over the latitude. The one is important. It lets the query say "me, plus five degrees to the east". And with the bumps, the five degrees can be another number at each latitude.

At the start, both matrices only divide by a width of one degree. **So before the training, our head is a plain smoother.** Then we make the error on the maps of 2018 to 2022 smaller, step by step, with the gradient. The head has 27 numbers: 22 in $\mat{W}_q$, 4 in $\mat{W}_k$, and $a$.

In a language model, $\vect{z}_i$ and $\vect{x}_n$ are made from the words, and not only from their places. Then the shares change with each sentence. We could do the same and put the sea level into the query. We didn't, because then one can't draw what the head has learned as one map.

:::{dropdown} Code: a small attention head

Three latitudes, and for each one its own shift, width and $a$. We learn from 2023 and test with 2024.

```python
def attention(head, seen, row):
    wide, shift = head["wide"][row], head["shift"][row]
    q = (east + shift) / wide
    k = east / wide
    score = q[:, None] * k - 0.5 * k**2
    return head["a"][row] * seen @ jax.nn.softmax(score, axis=1).T


def loss(head, maps):
    off = [attention(head, maps[r, :-8], r) - maps[r, 8:] for r in range(3)]
    return jnp.mean(jnp.stack(off) ** 2)


head = dict(wide=jnp.full(3, 3.0), shift=jnp.zeros(3), a=jnp.ones(3))  # a smoother
step = jax.jit(jax.value_and_grad(loss))
mean = square = jax.tree.map(jnp.zeros_like, head)
for _ in range(400):  # Adam
    _, g = step(head, learn)
    mean = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, mean, g)
    square = jax.tree.map(lambda s, g: 0.99 * s + 0.01 * g**2, square, g)
    head = jax.tree.map(
        lambda p, m, s: p - 0.03 * m / (jnp.sqrt(s) + 1e-8), head, mean, square
    )

print(np.round(head["shift"], 1))  # [4.9 2.9 1.5] degrees to the east
print(float(loss(head, test)) ** 0.5)  # 6.38
still = dict(wide=jnp.full(3, 3.0), shift=jnp.zeros(3), a=jnp.full(3, 0.85))
print(float(loss(still, test)) ** 0.5)  # 7.02, a smoother
print(np.sqrt(np.mean(test[:, 8:] ** 2)))  # 8.72, always the mean
```
:::

(kern-attention-step-3)=
### Step 3: What has it learned?

::::{figure}
:label: fig-kern-attention-listen

:::{anywidget} figures/attention.mjs
:css: figures/start.css

{
  "figure": "listen",
  "alt": "An empty map with one circle, and a small purple spot about 3 degrees to the east of it"
}
:::

How much the place in the circle listens to each cell. Click to ask another place, and compare the south with the north.
::::

The head looks to the east. At 20° N it asks a spot that is about 3° away, and it only listens to a few cells there. Nobody has told it about waves. It has only seen that a guess from there is better.

The shift is a distance, and it is made in eight weeks. So we can write it as a speed, and compare it with two others. The first one we measure: for each latitude, we take the shift for which today's map and the later map correlate best. The second one is from the theory of long Rossby waves, $c = \beta c_1^2 / f^2$. Here $f$ is the Coriolis parameter, $\beta$ is how fast it changes to the north, and $c_1$ is the speed of internal waves. We set it to 2.7 m/s, a typical value for this region.

::::{figure}
:label: fig-kern-attention-speeds

:::{anywidget} figures/attention.mjs
:css: figures/start.css

{
  "figure": "speeds",
  "alt": "Speed against latitude. The learned speed falls from 15 cm/s in the south to 2 cm/s in the north. The dots of the best correlation and the theory are close to it, except south of 9.5 degrees, where both are higher"
}
:::

The speed that the head has learned. Point at a latitude to read the numbers.
::::

Between 12° and 36° N, the head is within about 20 % of the theory. At 22° N the head says 5.9 cm/s, the correlation 5.3 and the theory 5.1. We can't expect more, because in the real ocean $c_1$ is not the same everywhere. South of 9.5° N, the head is slower than the other two. We don't know why. One reason could be that the bumps of our query can't bend quickly at the edge of the map.

But don't read too much into such a picture. The head has learned what makes the error small, and not what a wave is. That we find the physics in it is because we gave the query only the place, and because the waves are the main thing here that moves.

(kern-attention-step-4)=
### Step 4: Is it better?

| Method | Numbers that it learns | Error in 2023 and 2024, cm |
|:--|--:|--:|
| Nothing changes | 0 | 8.80 |
| Always the mean | 0 | 8.03 |
| Nothing changes, but weaker | 1 | 7.43 |
| Kernel smoother | 2 | 7.26 |
| Attention, the shift is a straight line over the latitude | 11 | 6.33 |
| **Attention** | 27 | **6.29** |
| Attention with two heads | 54 | 6.29 |
| Linear regression, one for each latitude | 11,571 | 6.34 |

The smoother has the width that is best in the first five years, 3°. The best width for the test years would be 1.5°, with 7.15 cm. So no width comes near the head. **The smoother asks the wrong people, and it doesn't matter how many of them.**

The last row is the strong rival. For each latitude it learns 203 free weights for the map around a place, from 2° west to 12° east. It could learn every shift, and also differences. It isn't better than the head, but it needs 400 times more numbers. Its weights can't know that all places do nearly the same.

::::{figure}
:label: fig-kern-attention-bands

:::{anywidget} figures/attention.mjs
:css: figures/start.css

{
  "figure": "bands",
  "alt": "Error in four bands of latitude. In each band the attention and the regression are the same, and about 1 cm better than the smoother"
}
:::

The error in four bands of latitude.
::::

An error of 6.3 cm is still a lot, when the level varies by 8.0 cm. The factor $a$ is 0.72: the head makes each value weaker, because in eight weeks a part of each hill is gone, and a part is new. One map doesn't say how.

(kern-attention-step-5)=
### Step 5: Several heads

A transformer has many heads, and adds up what they say. For a kernel person, this is a sum of smoothers. The heads can have several widths, or look in several directions.

We tried two heads, one that starts with a width of 1° and one with 2°. The error is the same as with one. (We stop all training after 100 steps. More steps change the error in the third digit.) The second head gets a small weight of 0.08. This isn't a surprise: at one latitude, all waves here have about the same speed, so one direction is enough. **More heads help if there is more than one question to ask.**

(kern-attention-step-6)=
### Step 6: The kernel need not be valid

A {term}`valid kernel` is symmetric. Ours is not. The place at 14.1° N, 139.9° W listens to the cell 5.5° to the east and 0.5° to the south of it with a share of 9 %. In the other direction the share is zero, to 45 digits.

For kernel ridge and for the Gaussian process this would be the end. They need a symmetric matrix, and one without negative eigenvalues. An average only needs positive shares, so it doesn't care. And here we want it like this, because a pattern that moves to the west has a direction.

The price is the same as on the [last page](#kern-smooth). There is no solve, so there is no error bar, and a group of cells that all say the same is counted many times.

(kern-attention-step-7)=
### Step 7: Make it cheaper

With $N$ places there are $N^2$ shares. This is the reason why long texts are expensive for a language model, and there are many ways to save. With what we know from the kernels, we can sort them into three groups:

- **Keep only a few shares** in each row, for example in a window. This is the nearest neighbours again.
- **Low rank.** Write the matrix of shares as a thin matrix times a wide one, for example with the {term}`Nyström method`. The Nyströmformer does this [@xiong2021].
- **Random features.** Write the kernel as a dot product of random waves or random exponentials, as on [page 4.2](#kern-routes). The Performer does this [@choromanski2021].

We try all three on our head. For the few shares we keep the largest ones of each row. For the low rank we take the best matrix that exists. So for both, a real method is a bit worse. For the random features we take the {term}`random Fourier features`, and not the ones of the Performer.

::::{figure}
:label: fig-kern-attention-cheap

:::{anywidget} figures/attention.mjs
:css: figures/start.css

{
  "figure": "cheap",
  "alt": "Error against the numbers kept for each place. The largest shares are as good as all cells from 10 on. The low rank needs 1,000. The random features are useless below 3,000"
}
:::

The error of the cheaper versions, against how many numbers they keep for each place.
::::

With only 10 cells for each place, the error is the same to 0.02 cm. With a rank of 10, the error is 7.94 cm, nearly as bad as always saying the mean. The low rank needs 1,000 numbers for each place until it is as good. The random features need more than 10,000.

The reason is on [page 3.2](#kern-rank). A narrow kernel has a high rank, because places far from each other have nothing in common. Our head listens to a spot of about 0.8° by 0.5°, and the map has room for many hundred of these. **If the attention is sharp, keep the neighbours. If it is broad, use a low rank.** The random features have a second problem. The sum below the fraction is made of random numbers too, and if it comes near zero, the guess explodes. We didn't let it fall below half of its median, and without this trick even 10,000 features are useless. This is why the Performer uses exponentials, which are always positive.

(kern-attention-test)=
## Does it work?

| Question | Answer |
|:--|:--|
| Is attention something else than a kernel smoother? | No. It is the same formula, with places that are learned |
| Does learning help? | Yes, 6.29 against 7.26 cm, because the near places are the wrong ones |
| Has it learned the right thing? | Yes, within about 20 % of the theory between 12° and 36° N |
| Do more heads help? | Not here |
| Is it better than linear regression? | It is as good, with 27 numbers instead of 11,571 |

(kern-attention-cost)=
## What it costs

| Step | Work |
|:--|:--|
| All shares for one map | $N^2 D_q$ |
| One head, all guesses | $N^2$, and $8 N^2$ bytes if we keep the matrix |
| A window of $m$ cells | $N m$ |
| Training | the same again, for each step |

**Numbers check.** With $N = 6{,}324$, there are $4 \times 10^7$ shares, or 320 MB ✓. Here they are the same for all maps, so we compute them once. If the values were a part of the query, we would need them again for each of the 253 maps, 80 GB. With the full resolution of the product, 0.25°, $N$ is four times larger and the matrix 16 times. With 30 cells for each place instead, the small map needs 1.5 MB. But then we must know before where these cells are. A window around the place itself would be wrong here, it must move with the shift.

For the training we don't need the future of all places. We took 400 of them, and all 6,324 as keys. All fits for this page took three minutes. The numbers for 0.25° are computed from the formulas, not run.

(kern-attention-breaks)=
## When it breaks

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#kern-attention-a1), an average | the answer is a difference or a slope | the guess is too flat | several heads with signs, a layer behind, or a [local line](#kern-smooth) |
| [A2](#kern-attention-a2), one rule for all times | the direction depends on the state | good on average, bad in some seasons | put the state into the query |
| [A3](#kern-attention-a3), many examples | little data | a much smaller error on the data that it has seen | fewer numbers, for example only a shift and a width |
| The start sees the answer | the width at the start is much smaller than the shift | the training stops, and the head looks at a wrong place | start with a wide head |

The last row happened to us, in a test with made-up waves. A head can only find a place if it already listens to it a little. With a narrow start, the gradient of the right place is zero. The head then took another wave that looked similar.

(kern-attention-which)=
## Which one to take

| You have | Take |
|:--|:--|
| places where near means alike | a [kernel smoother or a solve](#kern-smooth) |
| many examples, and you don't know who is important | attention |
| a known direction or speed | a smoother with moved places, and fit the shift only |
| few examples, and a need for error bars | a [Gaussian process](#kern-bars), with a [learned input](#kern-input) |
| shares that are sharp, and many places | attention with a window, around the place where the head looks |
| shares that are broad, and many places | attention with a low rank |

The guide [Kernels to attention](../guide/kernels_to_attention.md) goes on from here, with tiles and with heads for several lengths, on a cloudy satellite image.

(kern-attention-chapter)=
## The rest of the chapter

Up to now, each method had one output. The last page of this chapter, 5.6, asks when it helps to guess [several outputs together](#kern-ch5).

(kern-attention-reference)=
## Words and symbols

{term}`kernel smoothing` is explained on [page 5.4](#kern-smooth), and {term}`valid kernel` on [page 3.1](#kern-valid). New here are:

:::{glossary}
Attention
: An average of values, where a softmax of the scores between a query and all keys says how much each value counts.

Query, key and value
: What a place asks for, what each place offers, and what it says if one listens to it. In a kernel smoother, query and key are both the place.

Softmax
: The exponential of each score, divided by the sum of all exponentials. The results are positive and add up to one.

Head
: One attention average with its own matrices. Several heads are added up with weights.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$, $T$ | cells of the map, pairs of maps | — | — |
| $\vect{x}_n$ | the place of a cell, east and north | $\mathbb{R}^{2}$ | degrees |
| $\vect{z}_i$ | what the query knows: a one, the place, eight bumps | $\mathbb{R}^{11}$ | — |
| $y_n$, $b_i$ | the level now, and eight weeks later | — | cm |
| $\mat{W}_q$, $\mat{W}_k$ | the learned matrices | $\mathbb{R}^{11 \times 2}$, $\mathbb{R}^{2 \times 2}$ | — |
| $\vect{q}_i$, $\vect{k}_n$, $D_q$ | query, key, and their length (here 2) | $\mathbb{R}^{D_q}$ | — |
| $s_{in}$, $p_{in}$ | score, and share, of cell $n$ for place $i$ | — | — |
| $a$ | the factor of the head | — | — |
| $f_i$ | the guess | — | cm |
| $c$, $c_1$ | speed of the long waves, and of internal waves | — | m/s |
| $f$, $\beta$ | the Coriolis parameter, and its change to the north (only in step 3) | — | 1/s, 1/(m s) |
| $m$ | cells in a window | — | — |
:::

The numbers, the checks and the drawing code are in GeoBench, in [`reports/kern-slow-waves/`](https://github.com/jejjohnson/geobench/tree/main/reports/kern-slow-waves). The maps are NOAA's daily sea level anomaly from all altimeters (`nesdisSSH1day` on CoastWatch).
