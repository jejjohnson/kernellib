---
title: "5.3 · Linear classifier → kernel classifier"
subtitle: "Kernel tutorials · predict"
short_title: "5.3 Kernel classifier"
description: "Does a pixel show the sea, a low cloud or a high cloud? We answer with the regression that we already have: give each class a score of plus or minus one, and take the largest. With straight lines the class in the middle gets lost, with a kernel it comes back. Then we change the loss, and most pixels that are clearly right drop out of the answer."
label: "kern-sky"
date: "2026-12-27"
keywords: ["kernel", "classification", "least squares classifier", "support vector machine", "squared hinge", "one against the rest", "cloud mask", "GOES-16", "drifting buoys", "kernellib"]
abbreviations:
  GOES: Geostationary Operational Environmental Satellite, the weather satellites of the United States
  RBF: Radial basis function, the bell-shaped kernel
  UTC: Coordinated Universal Time
---

+++ {"part": "abstract"}

A classifier says "sea" or "cloud", and not a number. In this tutorial we build one from kernel ridge regression, without anything new: each class gets a target of plus or minus one, and the class with the best score wins. We use it on infrared pixels of a weather satellite, with drifting buoys that know the truth. A straight line finds only 48 % of the low clouds, partly because they are between the sea and the high clouds. With a kernel it is 68 %, and all together 18 % of the pixels are wrong instead of 22 %. Then we change the loss to one that doesn't care about pixels that are clearly right. This helps the straight line, but with the kernel it makes no difference.

+++

(kern-sky-problem)=
## The problem

On the last pages we guessed a number, the [temperature of the sea](#kern-dials), and we threw away all pixels with a cloud. But somebody must first find the clouds. **Can we make a classifier out of a regression?**

### Running example: What does this pixel show?

GOES-16 takes a picture of the Atlantic in the infrared. High clouds are easy to see, because they are very cold. But a low cloud is nearly as warm as the sea below it, and a thin one lets the sea shine through.

The drifting buoys tell us the truth. We correct the satellite for the damp air, with a straight line as on [page 4.2](#kern-routes), and compare it with the buoy in the same pixel. If the satellite is still more than 2 °C too cold, there must be a cloud in the way. If it is more than 12 °C too cold, the cloud is high. These two limits are our choice, not a law of nature.

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Pixels with a buoy, on 12 days of 2021 | — | 20,883 | — |
| Sea, low or thin cloud, high cloud | — | 7,901, 5,629, 7,353 | — |
| Pixels that we learn from | $N$ | 1,000 | — |
| Classes | $C$ | 3 | — |
| Columns: the temperature at 11.2 µm, how much it differs from the ones at 12.3, 8.4 and 3.9 µm, how much it varies in 3 × 3 pixels, and the slant of the view | $D$ | 6 | — |

::::{figure}
:label: fig-kern-sky-scene

:::{anywidget} figures/sky.mjs
:css: figures/start.css

{
  "figure": "scene",
  "alt": "A picture of the tropical Atlantic in the infrared: dark warm sea in the upper left, gray low clouds in the middle and white high clouds at the right and the lower left. The straight line calls most of the gray part sea, the RBF calls it low cloud"
}
:::

The tropical Atlantic between Brazil and Africa. The buttons show what the classifiers of this page say. They learned from the other eleven days, so they have never seen this one.
::::

:::{dropdown} Code: the table

The figures of this page carry 4,000 of the pixels with them. We learn from the first 1,000 and test on the others.

```python
import base64
import json
import re
import urllib.request

import gaussx_linalg
import jax
import jax.numpy as jnp
import kernellib as kl
import lineax as lx
import numpy as np

jax.config.update("jax_enable_x64", True)

HOME = "https://raw.githubusercontent.com/jejjohnson/kernellib/main/docs/kern/"
page = urllib.request.urlopen(HOME + "figures/sky.mjs", timeout=60).read().decode()
data = json.loads(re.search(r"JSON\.parse\(`(.*?)`\)", page, re.S)[1])


def numbers(packed, by=1, kind=np.int8):
    return np.frombuffer(base64.b64decode(packed), kind) / by


X = np.stack([numbers(c, 100, np.int16) for c in data["x"]], 1)  # six columns
y, day = numbers(data["y"]).astype(int), numbers(data["day"])  # 0 sea, 1 low, 2 high
known = np.arange(len(y)) < 1000  # we learn from these, and test on the others
print(X.shape, np.bincount(y[known]))
```
:::

(kern-sky-idea)=
## The idea

**ELI5: three judges at a dog show.** One judge only knows poodles, one only terriers, and one only beagles. Each looks at your dog and gives points: +1 for "this is mine", −1 for "this is not mine", or something in between. The judge with the most points decides. Nobody has to compare all breeds at once.

Each judge is a regression, the same one as on the last pages.

:::{prf:algorithm} Kernel classifier, one against the rest
**Input:** rows $\mat{X}$ with classes $1, \ldots, C$, a kernel $k$, a ridge $c$, a loss.

1. For each class, make a column of targets: $+1$ for its rows, $-1$ for all others.
2. Fit each column. With least squares, this is one solve with $C$ right sides: $(\mat{K} + c \, \mat{I}) \, \mat{A} = \mat{Y}$.
3. With the squared hinge: solve, drop the rows that are right by more than one, and solve again, until the same rows stay.
4. For a new row, compute the $C$ scores $\vect{k}_*^\top \mat{A}$.

**Output:** the class with the largest score.
:::

(kern-sky-model)=
## What we assume

:::{prf:assumption} The labels are right
:label: kern-sky-a1
:enumerator: A1

The buoy and the pixel see the same water at the same time, and our two limits separate sea, low and high clouds.
:::

:::{aside}
**A1 breaks** near the limits. A pixel that is 1.9 °C too cold is "sea", and one with 2.1 °C is "cloud". No classifier can be right about both.
:::

:::{prf:assumption} The scores can be compared
:label: kern-sky-a2
:enumerator: A2

Each class has its own regression, and we act as if a score of 0.3 means the same in all of them.
:::

:::{aside}
**A2 breaks** when one class is between two others and the scores are straight lines. See [step 2](#kern-sky-step-2).
:::

:::{prf:assumption} New days have the same mix of clouds
:label: kern-sky-a3
:enumerator: A3

We learn with 36 % sea, 27 % low clouds and 37 % high clouds, and all mistakes count the same.
:::

:::{aside}
**A3 breaks** if you use the classifier in a desert, or if a missed cloud is worse for you than a lost pixel.
:::

(kern-sky-step-1)=
### Step 1: A regression on plus and minus one

Take the class "sea". Give all pixels that show the sea the target $+1$, and all others $-1$. Then do a kernel ridge regression, as if these were temperatures. For a new pixel, a score near $+1$ says sea, and a score near $-1$ says not sea. Do the same for the two other classes:

$$
(\mat{K} + c \, \mat{I}) \, \mat{A} = \mat{Y}, \qquad Y_{nj} = \begin{cases} +1 & \text{if row } n \text{ is of class } j \\ -1 & \text{otherwise} \end{cases}
$$ (kern-sky-eq-squares)

We need only one matrix for all classes, and only the right side has three columns. So three classes cost nearly the same as one. This is called one against the rest.

It looks too simple, but there is a reason why it works. Regression looks for the mean of the target. The mean of a target that is $+1$ or $-1$ is $2p - 1$, where $p$ is the probability of the class. **So the score is a guess of the probability,** only on another scale, and the largest score belongs to the most likely class. The catch is that the kernel must be able to follow the probability.

(kern-sky-step-2)=
### Step 2: The class in the middle

A straight line can't. Let's look at one column only, the temperature at 11.2 µm. High clouds are cold, the sea is warm, and low clouds are in between.

::::{figure}
:label: fig-kern-sky-steps

:::{anywidget} figures/sky.mjs
:css: figures/start.css

{
  "figure": "steps",
  "alt": "Three straight lines against the temperature. The line for high clouds goes down, the one for sea goes up, and the one for low clouds is nearly flat and never the highest. With the RBF, the score for low clouds has a bump near 8 °C and wins between 2 and 13 °C"
}
:::

The three scores of 150 pixels. The small marks at the bottom are the pixels, and the bar at the top shows which class wins. Switch to the RBF.
::::

The line for high clouds goes down and the line for the sea goes up. The low clouds are in the middle, so their score should be high in the middle and low on both sides. But a line can't do this. It stays nearly flat, and it never wins. **All 42 low clouds are called something else.** With the RBF the score gets a bump, and 29 of the 42 are found.

This is a mistake that you can't see in the regression itself. Each line is the best line. With all six columns it is less extreme, because the other columns help. But the straight line still finds only 48 % of the low clouds, and calls 33 % of them sea. In the picture above, this is the gray region in the middle.

If the classes have an order, there is a cheap repair. Give the classes the numbers 0, 1 and 2, fit *one* line, and cut it in two places. Now the class in the middle can't get lost. This finds 54 % of the low clouds. So the lost class is only a part of the problem. The larger part is that the border between sea and cloud is bent, and for this we need the kernel.

:::{dropdown} Code: least squares, with a line and with a kernel

```python
def classify(fit):
    """Each day from the known pixels of the other days: the class with the best score."""
    guess = np.empty(len(y), int)
    for t in range(12):
        old, new = known & (day != t), day == t
        m, s = X[old].mean(0), X[old].std(0)
        A, B = jnp.asarray((X[old] - m) / s), jnp.asarray((X[new] - m) / s)
        # +1 for the pixels of the class, -1 for all others, one column for each class
        Y = jnp.asarray(np.where(y[old][:, None] == np.arange(3), 1.0, -1.0))
        guess[new] = np.asarray(fit(A, Y, B)).argmax(1)
    return guess


def squares(kernel, c):
    # three regressions with one matrix
    return lambda A, Y, B: (
        kl.KRR(kernel=kernel, regularization=c / len(A)).fit(A, Y).predict(B)
    )


test = ~known
for name, kernel, c in (
    ("line", kl.Linear(variance=100.0, bias=100.0), 1.0),
    ("RBF", kl.RBF(lengthscale=2.0), 0.1),
):
    g = classify(squares(kernel, c))
    low = test & (y == 1)
    print(name, np.mean(g[test] != y[test]), np.mean(g[low] == 1))
```

It prints 21.7 % wrong for the line and 17.5 % for the RBF. It finds 50 % and 70 % of the low clouds. The numbers in the text are from all 20,883 pixels.
:::

(kern-sky-step-3)=
### Step 3: Too right

There is something odd about least squares with labels. If the score of a sea pixel is $+3$, the pixel is on the right side, and far away from the border. We should be happy. But the squared error says that $+3$ is wrong by two, and it pulls the line back.

So we take another loss, the {term}`squared hinge`. It is zero as soon as the score is right by more than one. With the target $t_n = \pm 1$ and the score $f_n$:

$$
\begin{aligned}
\text{least squares:} \quad & \sum_n (1 - t_n f_n)^2 \\
\text{squared hinge:} \quad & \sum_n \max(0, \, 1 - t_n f_n)^2
\end{aligned}
$$ (kern-sky-eq-loss)

The first one is the usual $(t_n - f_n)^2$, because $t_n^2 = 1$.

::::{figure}
:label: fig-kern-sky-pull

:::{anywidget} figures/sky.mjs
:css: figures/start.css

{
  "figure": "pull",
  "alt": "Seventy pixels of sea at plus one and low clouds at minus one, with two lines. Both cross zero near 12 °C. With sixty very cold clouds added, the line of least squares crosses at 7.3 °C, and the one of the squared hinge stays at 12.3 °C"
}
:::

Seventy real pixels, sea and low clouds. Now add some clouds between −65 and −25 °C, which we made up. Everybody can see that they are clouds, so they should change nothing.
::::

With 60 very cold clouds, least squares moves its border from 11.8 to 7.3 °C, and more low clouds become "sea". The squared hinge doesn't move at all. For the real table, this helps the straight line: from 22 % wrong to 20 %.

(kern-sky-step-4)=
### Step 4: Solve, drop, solve again

How do we find the weights for the squared hinge? There is no closed formula, but nearly. If we knew which pixels are right by more than one, we could throw them away, and the rest would be least squares. So we guess: at first all pixels are in. We solve, look who is right by more than one, drop them, and solve again. A dropped pixel may come back later. When the same pixels stay, we are done. This is Newton's method, and here it takes about eight solves for each class. With a small ridge the pixels can go round in a circle and never settle. Then one goes only half of the way, or less, so that the loss always falls. The figure below does this.

The pixels that stay have a weight $\alpha_n$, and all others have a weight of exactly zero. They are called {term}`support vectors`.

::::{figure}
:label: fig-kern-sky-plane

:::{anywidget} figures/sky.mjs
:css: figures/start.css

{
  "figure": "plane",
  "alt": "150 pixels in two columns, temperature and spread. Colored regions show the winner: high cloud on the left, low cloud in the middle and up right, sea in the lower right corner. Pixels with a ring have a weight"
}
:::

Two of the six columns, and 150 pixels. The colors in the back show who wins, computed in your browser. Pixels with a ring have a weight in at least one score. Make the ridge small to see more of them lose it.
::::

On the real table with 1,000 pixels, the score for sea keeps 420 of them, the one for low clouds 643, and the one for high clouds 358. Low clouds need the most, because they have a border on two sides. If we throw away all others and fit again, we get the same scores, to twelve digits. So a new guess only costs the support vectors. But with three classes, 670 pixels are needed by at least one of them. **Don't expect a short list when the classes overlap,** because each pixel on the wrong side has a weight.

If you take the hinge without the square, $\max(0, 1 - t_n f_n)$, you get the classic support vector machine. It often keeps fewer pixels, but it needs a special solver. With the square, each step is the solve that we know.

:::{dropdown} Code: the squared hinge

kernellib has no classifier yet, it is [planned](https://github.com/jejjohnson/kernellib/issues/275). But the loop is short:

```python
def hinge(kernel, c):
    """Solve, drop the pixels that are right by more than one, and repeat."""

    def fit(A, Y, B):
        K, Y = kernel(A, A), jnp.asarray(Y)
        a = np.zeros(Y.shape)
        for j, t in enumerate(Y.T):
            use = jnp.ones(len(t))
            for _ in range(50):
                # a dropped pixel gets zeros in its row and column, so its weight is 0
                M = K * use[:, None] * use + c * jnp.eye(len(t))
                M = lx.MatrixLinearOperator(M, lx.positive_semidefinite_tag)
                a[:, j] = gaussx_linalg.solve(M, use * t)
                after = 1.0 * (t * (K @ a[:, j]) < 1)
                if (after == use).all():
                    break
                use = after
            else:
                raise RuntimeError("the pixels keep changing, take a larger ridge")
        shares.append((a != 0).mean(0))
        return kernel(B, A) @ a

    return fit


shares = []
g = classify(hinge(kl.RBF(lengthscale=2.0), 0.1))
print(np.mean(g[test] != y[test]), np.mean(shares, 0))
```

17.2 % of the test pixels are wrong. The three classes keep 42, 64 and 36 % of the pixels.
:::

(kern-sky-test)=
## Does it work?

Each day is guessed from the known pixels of the other eleven days. They also choose the length and the ridge, in three groups that guess each other. As a simple rival, we cut the temperature at 11.2 µm in two places, and choose the cuts with the fewest mistakes.

| Classifier | Wrong | Low clouds found |
|:--|--:|--:|
| Always "sea" | 62.2 % | 0 % |
| Two cuts in the temperature | 25.0 % | 52 % |
| One straight line for 0, 1, 2, with two cuts | 21.9 % | 54 % |
| Straight line, least squares | 22.3 % | 48 % |
| Straight line, squared hinge | 20.0 % | 53 % |
| RBF, least squares | 17.9 % | 68 % |
| RBF, squared hinge | 18.2 % | 68 % |
| RBF that guesses the °C, cut at 2 and 12 | 19.7 % | 77 % |

::::{figure}
:label: fig-kern-sky-mixup

:::{anywidget} figures/sky.mjs
:css: figures/start.css

{
  "figure": "mixup",
  "alt": "A table of three by three. For the RBF with the squared hinge, 86 percent of the sea, 68 percent of the low clouds and 87 percent of the high clouds are right. Sea and high cloud are nearly never mixed up"
}
:::

What each class is taken for. With the RBF, nearly all mistakes are between neighbours: sea and low, or low and high.
::::

**The kernel helps, and the loss doesn't matter once we have the kernel.** The RBF with least squares is better than each straight line on all twelve days. Between the two losses, the difference is 0.3 %, and this is nothing. With a kernel the score can go flat at $+1$, so there are no pixels that are far too right.

The last row takes another way. Our label is made from a number, how many °C the satellite is too cold. So we can guess this number with the RBF, and then use our two limits. This finds the most low clouds, 77 %, but it takes more of the sea for a cloud, and in total it is a bit worse. A single very cold cloud can be wrong by 20 °C, and least squares cares a lot about it, although any answer above 12 °C is right.

Is 18 % a lot? A part of it is A1, because our limits cut through the middle of the thin clouds. For 17 % of the pixels, the satellite is within 1 °C of one of the limits, and there 40 % are wrong. For all others it is 14 %. So the limits explain about a third of the mistakes, and not all of them.

In practice we don't know how close a pixel is to a limit. But we can ask: how far is the winner ahead of the second one?

::::{figure}
:label: fig-kern-sky-sure

:::{anywidget} figures/sky.mjs
:css: figures/start.css

{
  "figure": "sure",
  "alt": "The share of wrong pixels against the share that we keep. For the RBF it goes from 18 percent with all pixels to about 4 percent with the clearest half"
}
:::

Keep only the pixels with a clear winner.
::::

With the clearest half of the pixels, only 4 % are wrong. So the lead of the winner is a useful sign, although it is not a probability. If you need one, you have to [calibrate it](https://scikit-learn.org/stable/modules/calibration.html), or take a [Gaussian process with classes](https://jejjohnson.github.io/pyrox/gp-vi/).

And the agency? Its cloud mask only knows clear and cloudy. If we ask our classifier the same question, it is wrong for 9.5 % of the pixels, and the mask for 10.6 %. This is not a fair fight. Ours has learned from our own limits, and the mask was made for another definition of a cloud. On the other hand, the mask chose the clear pixels for our correction of the damp air. But it is good to see that both agree. On the picture at the top, the RBF and the mask agree on 90 % of the pixels, and the straight line and the mask on 74 %.

(kern-sky-cost)=
## What it costs

| Step | Least squares | Squared hinge |
|:--|:--|:--|
| Fill the matrix | $N^2 D$ | the same |
| Solve | $\tfrac13 N^3$, once for all classes | $\tfrac13 S^3$ for each class and each step, with $S \le N$ pixels still in |
| One new pixel | $N D$ and $N C$ | the same, with the support vectors only |
| Memory | $8 N^2$ bytes | the same |

**Numbers check.** With $N = 1{,}000$, one solve needs $3.3 \times 10^8$ operations ✓. The squared hinge took 24 solves for the three classes, the first of each with all pixels and the others with about half of them. This is $3 \times 3.3 \times 10^8 + 21 \times \tfrac13 \times 500^3 = 1.9 \times 10^9$, so about six times more.

All fits for this page took 70 seconds, most of it to choose the length and the ridge for each day.

(kern-sky-breaks)=
## When it breaks

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#kern-sky-a1), right labels | the limits are arbitrary, or people disagree | mistakes near the border that no method removes | move the limits and look what changes |
| [A2](#kern-sky-a2), comparable scores | straight lines, and a class between two others | one class that is nearly never chosen | a kernel, more columns, or one score with cuts if the classes have an order |
| [A3](#kern-sky-a3), the same mix | rare classes, or expensive mistakes | a good total, and a rare class that is never found | look at the table and not at the total, and give rare rows more weight |
| The rows are independent | neighbours in one picture | a very good test on the same picture | leave out whole days or pictures |

(kern-sky-which)=
## Which one to take

| You have | Take |
|:--|:--|
| a kernel, and a solver for kernel ridge | least squares on ±1, and look if it is good enough |
| a straight line, and rows that are far too right | the squared hinge |
| a classifier that must be fast for new rows | the squared hinge, or the hinge, and keep the support vectors |
| a need for probabilities | a Gaussian process with classes, or calibrate the scores |
| classes with an order, and only a straight line | one line for 0, 1, 2, …, and cut it |
| a label that is a number with a limit | try both, the label and the number. They make different mistakes |
| hundreds of classes | least squares, because all classes share one solve |

(kern-sky-chapter)=
## The rest of the chapter

Up to here, each guess needed a solve with all rows. The next page, 5.4, asks what happens if we [skip the solve](#kern-ch5) and only take an average of the neighbours.

(kern-sky-reference)=
## Words and symbols

{term}`Kernel ridge regression` is explained on [page 1.1](#kern-readings), and {term}`split window` on [page 4.2](#kern-routes). New here are:

:::{glossary}
One against the rest
: One score for each class, learned with +1 for its rows and −1 for all others. The largest score wins.

Squared hinge
: A loss that is zero for rows that are right by more than one, and grows with the square for all others.

Support vectors
: The rows with a weight that is not zero. All others could be thrown away, and the classifier would be the same.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$, $D$, $C$ | pixels, columns, classes | — | — |
| $\mat{X}$ | the scaled table | $\mathbb{R}^{N \times D}$ | — |
| $\mat{Y}$ | the targets, +1 or −1 | $\mathbb{R}^{N \times C}$ | — |
| $\mat{K}$, $\vect{k}_*$ | the kernel between the old rows, and between a new row and the old ones | $\mathbb{R}^{N \times N}$, $\mathbb{R}^{N}$ | — |
| $\mat{A}$ | one weight for each row and class | $\mathbb{R}^{N \times C}$ | — |
| $c$ | the ridge | — | — |
| $t_n$, $f_n$ | target and score of a row, for one class | — | — |
| $p$ | probability of a class | — | — |
| $S$ | number of pixels that are still in | — | — |
:::

The numbers, the checks and the drawing code are in GeoBench, in [`reports/kern-cloud-or-sea/`](https://github.com/jejjohnson/geobench/tree/main/reports/kern-cloud-or-sea).
