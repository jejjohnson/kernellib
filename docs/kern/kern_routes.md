---
title: "4.2 · Two ways to kernelise anything"
subtitle: "Kernel tutorials · the recipe"
short_title: "4.2 Two ways to kernelise"
description: "A satellite sees the sea about 6 °C too cold, because the air is in the way. A straight line repairs most of this, but not at the edge of the view. We bend the line in two ways, with new columns or with another dot product, and both give the same answer. Then we look at a method that can't be bent like this."
label: "kern-routes"
date: "2026-12-27"
keywords: ["kernel", "kernel trick", "polynomial kernel", "feature map", "representer theorem", "random Fourier features", "split window", "sea surface temperature", "GOES-16", "drifting buoys", "kernellib"]
abbreviations:
  GOES: Geostationary Operational Environmental Satellite, the weather satellites of the United States
  UTC: Coordinated Universal Time
---

+++ {"part": "abstract"}

In this tutorial we take a linear method and bend it. A weather satellite measures the temperature of the sea in the infrared, but it sees it about 6 °C too cold, because the damp air is in the way. A linear regression on four numbers brings the error down to 0.76 °C, but at the edge of the view it is still too cold. We repair it in two ways. The first way makes new columns, and leaves the method alone. The second way changes the dot product, and never makes a column. With the same products inside, both give the same answer to nine digits. The second way also works with an endless list of columns, and we end with 0.67 °C. At the end we look at a method that can't be bent in the second way: the decision tree.

+++

(kern-routes-problem)=
## The problem

On the [last page](#kern-spaces) we wrote a ridge regression in such a way that it only looks at dot products. It was still a straight line. **How do we bend it, and what other methods can we bend in the same way?** There are only two places where we can do something: the inputs, or the dot product.

### Running example: The temperature of the sea, from 36,000 km away

The satellite GOES-16 stands above the equator and looks at the Americas and the Atlantic. In the infrared, it measures how warm the surface is. But there is damp air between the sea and the satellite. The air is colder than the sea, it swallows a part of the light and sends out its own. So the satellite sees the sea too cold, and how much depends on the damp in the air, which we don't know.

There is an old trick for this. The damp air disturbs a channel at 12.3 µm more than one at 11.2 µm. So the difference between the two channels tells us how damp the air is [@mcmillin1975]. And the more slanted the satellite looks, the longer is the way through the air.

For the truth we take drifting buoys, which measure the temperature of the water every hour [@elipot2016]. We look for the pixel of each buoy in the same hour, on the 15th of each month of 2021, four times a day. We keep the pixel if the sky is clear.

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Clear pixels with a buoy (595 buoys, 12 days) | $N$ | 3,568 | — |
| Columns: the temperature at 11.2 µm, how much warmer it is than at 12.3 and at 8.4 µm, and the slant of the view in degrees | $D$ | 4 | — |
| How much too cold the satellite is, mean | — | 5.9 | °C |

::::{figure}
:label: fig-kern-routes-disk

:::{anywidget} figures/routes.mjs
:css: figures/start.css

{
  "figure": "disk",
  "alt": "The disk of the Earth in the infrared, seen from GOES-16, with cold clouds in blue. 87 buoys are dots in the Atlantic and the Pacific, darker where the satellite is more degrees too cold"
}
:::

The Earth at 11.2 µm. Blue is cold, and very blue are the tops of the clouds. Each dot is a buoy under a clear sky. Point at one to compare the buoy with the satellite.
::::

::::{figure}
:label: fig-kern-routes-cold

:::{anywidget} figures/routes.mjs
:css: figures/start.css

{
  "figure": "cold",
  "alt": "How much too cold the satellite is, against the difference between two channels. The points go up nearly in a line, from 3 to 10 °C"
}
:::

How much too cold the satellite is, against each of the four columns. The difference to 12.3 µm says the most. Now look at the slant: the curve goes up faster and faster to the edge.
::::

:::{dropdown} Code: the table

The pictures of the satellite are 10 GB, so we don't download them here. The figures of this page carry the table with them, and we take it from there. How we made it is in [`fetch_data.py`](https://github.com/jejjohnson/geobench/blob/main/reports/kern-split-window/fetch_data.py).

```python
import base64
import json
import re
import urllib.request

import numpy as np

# the figures of this page carry the table with them
HOME = "https://raw.githubusercontent.com/jejjohnson/kernellib/main/docs/kern/"
page = urllib.request.urlopen(HOME + "figures/routes.mjs", timeout=60).read().decode()
data = json.loads(re.search(r"JSON\.parse\(`(.*?)`\)", page, re.S)[1])


def numbers(packed, by=1000, kind=np.int16):
    return np.frombuffer(base64.b64decode(packed), kind) / by


warm, to12, to8 = (numbers(v) for v in data["x"][:3])
slant = numbers(data["x"][3], 100)
X = np.c_[warm, to12, to8, slant]
y = warm + numbers(data["cold"])  # what the buoys measured
day = numbers(data["day"], 1, np.int8)
print(X.shape, y.mean() - warm.mean(), len(set(day)))  # (3568, 4) 5.94 12
```
:::

(kern-routes-idea)=
## The idea

**ELI5: a straight ruler and a bent road.** You have a ruler and want to measure a bent road on a map. You can draw a new map, stretched in such a way that the road becomes straight, and use your old ruler. Or you keep the map and take a ruler that knows how to bend. If the stretching and the bending are the same, you get the same length. New maps are easy to understand, but some roads need a map with a million sides. The bent ruler doesn't care.

The columns are the map, and the dot product is the ruler.

:::{prf:algorithm} Two routes to bend a linear method
**Input:** a linear method, and data $\mat{X}$ with $N$ rows and $D$ columns.

*Route 1, swap the inputs:*
1. Choose a function $\gvect{\phi}(\vect{x})$ that turns a row of $D$ numbers into a row of $R$ numbers, and make a table $\gmat{\Phi}$ with $N$ rows and $R$ columns.
2. Run the method on $\gmat{\Phi}$, without any change.

*Route 2, swap the dot product:*
1. Write the method with the weights of the rows, so that the data are only in dot products $\vect{x}^\top \vect{x}'$.
2. Put a kernel $k(\vect{x}, \vect{x}')$ in the place of each dot product.

**Output:** a bent method. If $k(\vect{x}, \vect{x}') = \gvect{\phi}(\vect{x})^\top \gvect{\phi}(\vect{x}')$, both routes give the same answer.
:::

(kern-routes-model)=
## What we assume

:::{prf:assumption} The method only needs dot products
:label: kern-routes-a1
:enumerator: A1

We can write the whole method, the fit and the guess, with dot products between rows. Distances and angles are fine too, because they are made of dot products.
:::

:::{aside}
**A1 breaks** for methods that look at one column at a time, like a tree. See [step 6](#kern-routes-step-6).
:::

:::{prf:assumption} The kernel is a dot product
:label: kern-routes-a2
:enumerator: A2

There is a list of columns behind the kernel, even if we never write it down. This is the same as a [valid kernel](#kern-valid).
:::

:::{aside}
**A2 breaks** for a similarity that somebody made up. Then a solve can fail, and there is no route 1.
:::

:::{prf:assumption} The columns are on one scale
:label: kern-routes-a3
:enumerator: A3

We take out the mean of each column and divide by its standard deviation. A product of two columns, or a distance, mixes them, so they must be comparable.
:::

:::{aside}
**A3 breaks** if you forget it: the slant goes from 13 to 67, and the difference of two channels from 1 to 5. The slant would decide everything.
:::

(kern-routes-step-1)=
### Step 1: Where the straight line fails

First the plain method, a ridge regression on the four columns. We always guess one day from the other eleven, because pixels of the same day are neighbours and share their weather. The error is 0.76 °C. This is much better than 6 °C, but look at what is left over.

::::{figure}
:label: fig-kern-routes-bend

:::{anywidget} figures/routes.mjs
:css: figures/start.css

{
  "figure": "bend",
  "alt": "What is left over, against the slant of the view. The mean of the straight line is a bow: it goes down at the edge, to about 1 °C too cold. With squares and products it stays near zero"
}
:::

The guess minus the buoy, for all 3,568 pixels. The black line should be flat. Choose another method to bend it back.
::::

At the edge of the disk, where the satellite looks at the sea with more than 60°, the straight line is 0.5 °C too cold on average. We can understand this. From straight above to 30°, the way through the air gets 15 % longer. From 30° to 60°, it gets 73 % longer. It grows like $1 / \cos$ of the slant, and a straight line in degrees can't follow. And the damp and the way don't add up, **they multiply:** a long way through dry air does little harm. A sum of columns can't say this either.

(kern-routes-step-2)=
### Step 2: Route 1, swap the inputs

So we give the method what it needs. We make new columns from the old ones: all squares, and all products of two. From four columns we get 15, with the column of ones. The method doesn't change at all, it is the same ridge regression as before. It doesn't know that the columns are related.

$$
\gvect{\phi}(\vect{x}) = [\,1, \; x_1, \ldots, x_4, \; x_1^2, \; x_1 x_2, \ldots, x_4^2\,], \qquad (\gmat{\Phi}^\top \gmat{\Phi} + c \mat{I}_R) \, \vect{w} = \gmat{\Phi}^\top \vect{y}
$$ (kern-routes-eq-inputs)

The error goes down to 0.68 °C, and at the edge of the disk the guess is only 0.1 °C too cold. With the products of three we have 35 columns and 0.67 °C.

This is not a new idea. The formulas that weather agencies use for this job have $1 / \cos$ of the slant in them, and products of it with the difference of the channels [@walton1998; @petrenko2014]. Somebody who knew the physics chose them by hand. We tried the smallest step in this direction: throw away the degrees, and take $1 / \cos$ of the slant as the fourth column. The straight line on these four columns has an error of 0.68 °C, the same as all 15 products of the old ones. **If you know which column you need, take it.** Then you hardly need a kernel.

:::{dropdown} Code: new columns, the same method

```python
from itertools import combinations
from itertools import combinations_with_replacement as pick


def products(Z, degree):
    """1, the columns, and all their products of up to `degree` factors."""
    lists = [c for p in range(degree + 1) for c in pick(range(Z.shape[1]), p)]
    return np.stack([Z[:, list(c)].prod(1) for c in lists], 1)


def ridge(F, z, c):
    return np.linalg.solve(F.T @ F + c * np.eye(F.shape[1]), F.T @ z)


def left_days(fit):
    """Guess each day from the other days, and give back the error."""
    guess = np.empty(len(y))
    for t in range(12):
        old, new = day != t, day == t
        m, s, mean = X[old].mean(0), X[old].std(0), y[old].mean()
        guess[new] = mean + fit((X[old] - m) / s, y[old] - mean, (X[new] - m) / s)
    return np.sqrt(np.mean((guess - y) ** 2))


for p in 1, 2, 3:
    rows = lambda A, z, B: products(B, p) @ ridge(products(A, p), z, 1.0)
    print(p, products(X[:1], p).shape[1], round(left_days(rows), 2))
# 1 5 0.76, 2 15 0.68, 3 35 0.67
```

We use the same ridge for all three here. The numbers in the text choose it for each day from the other days, and they are the same to 0.01 °C.
:::

But what if you don't know them? Then you take all of them, and here is the problem. There are $R = \binom{D + p}{p}$ products of up to $p$ columns.

::::{figure}
:label: fig-kern-routes-many

:::{anywidget} figures/routes.mjs
:css: figures/start.css

{
  "figure": "many",
  "alt": "The number of columns against the highest power, on a scale of powers of ten. With 4 columns it stays below the number of pixels up to a power of 8"
}
:::

Move the slider to the right. A satellite with 100 channels has 176,851 columns with products of three, and their matrix would need 250 GB. The dual always has the same size.
::::

(kern-routes-step-3)=
### Step 3: Route 2, swap the dot product

Now the other way. On the [last page](#kern-spaces-step-6) we saw that the dual only needs the dot products between the rows. With the new columns, we would need the dot products $\gvect{\phi}(\vect{x})^\top \gvect{\phi}(\vect{x}')$. Let's compute one for two columns and products of two, and multiply out a square:

$$
(1 + \vect{x}^\top \vect{x}')^2 = 1 + 2 x_1 x_1' + 2 x_2 x_2' + x_1^2 x_1'^2 + x_2^2 x_2'^2 + 2 \, x_1 x_2 \, x_1' x_2'
$$ (kern-routes-eq-square)

Read the right side as a dot product: it is $\gvect{\phi}(\vect{x})^\top \gvect{\phi}(\vect{x}')$ with the columns $[1, \sqrt2 x_1, \sqrt2 x_2, x_1^2, x_2^2, \sqrt2 x_1 x_2]$. These are our products, each times a number. **So we don't have to make the columns. We take the old dot product, add one, and square it.** For products of three we take the third power. This is the {term}`polynomial kernel`:

$$
k(\vect{x}, \vect{x}') = (1 + \vect{x}^\top \vect{x}')^p
$$ (kern-routes-eq-polynomial)

::::{figure}
:label: fig-kern-routes-product

:::{anywidget} figures/routes.mjs
:css: figures/start.css

{
  "figure": "product",
  "alt": "35 bars, one for each column of two pixels, the first times the second. Their sum is 0.578, and the third power of one plus the dot product is also 0.578"
}
:::

The dot product of two pixels in the long table, one bar for each column. The sum of all bars is always the same as the power. Try other pixels, and other powers.
::::

Then we solve the dual with this kernel. On our table, the two routes differ by less than 0.00000001 °C, and this is only rounding.

| Products of up to | Columns | Route 1, seconds | Route 2, seconds | Largest difference |
|:--|--:|--:|--:|--:|
| 1 | 5 | 0.001 | 0.6 | 10⁻¹¹ °C |
| 2 | 15 | 0.002 | 0.6 | 10⁻¹⁰ °C |
| 3 | 35 | 0.004 | 1.9 | 10⁻⁹ °C |

For our table route 1 is much faster, because we have 3,568 rows and only 35 columns. It is the same rule as on the last page: take the space with fewer unknowns. With 100 channels route 1 would not fit in the computer, and route 2 would take the same two seconds.

One thing is a bit different. The numbers in front of the columns, like $\sqrt2$, are not free any more. The ridge punishes large weights, and a column with a larger number needs a smaller weight. So the kernel also decides which products are cheap. If you use the bare products, like in the code of step 2, you get a slightly different answer.

:::{dropdown} Code: both routes with kernellib

`Polynomial` is the power, and `FeatureKernel` makes a kernel from any list of columns.

```python
import jax
import jax.numpy as jnp
import kernellib as kl

jax.config.update("jax_enable_x64", True)

Z, z = jnp.asarray((X - X.mean(0)) / X.std(0)), jnp.asarray(y - y.mean())
N = len(z)

# the power of a dot product
k = kl.Polynomial(bias=1.0, degree=3)
one = kl.KRR(kernel=k, regularization=1.0 / N).fit(Z, z).predict(Z)

# the 35 products, each times the root of its number in the power
root3, root6 = jnp.sqrt(3.0), jnp.sqrt(6.0)


def phi(x):
    pairs, threes = jnp.triu_indices(4, 1), jnp.array(list(combinations(range(4), 3)))
    mixed = [x[i] ** 2 * x[j] for i in range(4) for j in range(4) if i != j]
    return jnp.concatenate(
        [
            jnp.ones(1),
            root3 * x,
            root3 * x**2,
            root6 * x[pairs[0]] * x[pairs[1]],
            x**3,
            root3 * jnp.array(mixed),
            root6 * x[threes].prod(1),
        ]
    )


F = jax.vmap(phi)(Z)
two = F @ jnp.linalg.solve(F.T @ F + jnp.eye(35), F.T @ z)
print(F.shape, float(abs(one - two).max()))  # (3568, 35) 2e-10

# and the products as a kernel of their own
same = kl.FeatureKernel(phi)(Z[:5], Z[:5]) - k(Z[:5], Z[:5])
print(float(abs(same).max()))  # 5e-15
```
:::

(kern-routes-step-4)=
### Step 4: Why the weights of the rows are enough

We changed the dot product in the dual, and trusted that the dual is still the right thing to solve. Why? This is the {term}`representer theorem` [@kimeldorf1971]. Suppose that we look for weights $\vect{w}$ that make this small:

$$
\text{loss}\big(\vect{w}^\top \gvect{\phi}(\vect{x}_1), \ldots, \vect{w}^\top \gvect{\phi}(\vect{x}_N)\big) + c \, {\Vert \vect{w} \Vert}^2
$$ (kern-routes-eq-loss)

Split $\vect{w}$ into two parts: a mix of the rows $\gvect{\phi}(\vect{x}_n)$, and a rest that is at a right angle to all of them. The rest changes no guess on the data, so the loss doesn't see it. But it makes $\vect{w}$ longer, and this costs. So the best rest is zero, and $\vect{w} = \sum_n \alpha_n \gvect{\phi}(\vect{x}_n)$.

Look at what we did *not* use: the loss can be anything. It can be a squared error, or the loss of a classifier. **As long as the penalty is the length of the weights, the answer is a mix of the rows.** This is why the recipe works for so many methods.

(kern-routes-step-5)=
### Step 5: An endless list, and the way back

Why should we stop at products of three? With route 1 we have to stop somewhere. With route 2 we don't. We can take all products of any number of columns, and make the long ones smaller and smaller:

$$
\mathrm{e}^{\vect{x}^\top \vect{x}' / \ell^2} = 1 + \frac{\vect{x}^\top \vect{x}'}{\ell^2} + \frac{1}{2!} \left( \frac{\vect{x}^\top \vect{x}'}{\ell^2} \right)^2 + \frac{1}{3!} \left( \frac{\vect{x}^\top \vect{x}'}{\ell^2} \right)^3 + \cdots
$$ (kern-routes-eq-endless)

This is a dot product with an endless number of columns, and we compute it with one exponential. Divide each row by its own size, $\mathrm{e}^{\Vert \vect{x} \Vert^2 / 2 \ell^2}$, and it becomes our old friend, the RBF $\mathrm{e}^{-\Vert \vect{x} - \vect{x}' \Vert^2 / 2 \ell^2}$. With it the error is 0.67 °C.

The powers alone also have a weak side. With products of four the error goes up again, to 0.71 °C, and above 60° to 0.90 °C. A power grows without end when we come to the edge of the data. The RBF doesn't.

But the RBF needs one weight for each pixel, and with a million pixels this is too much. **Then we go back to route 1.** We can't write an endless list, but we can draw a few columns from it. For the RBF these are waves with random directions and lengths [@rahimi2007rff]:

$$
\gvect{\phi}(\vect{x}) = \frac{1}{\sqrt{M}} [\,\cos(\vect{\omega}_1^\top \vect{x}), \; \sin(\vect{\omega}_1^\top \vect{x}), \ldots, \sin(\vect{\omega}_M^\top \vect{x})\,], \qquad \vect{\omega}_m \sim \mathcal{N}(\vect{0}, \mat{I} / \ell^2)
$$ (kern-routes-eq-waves)

::::{figure}
:label: fig-kern-routes-waves

:::{anywidget} figures/routes.mjs
:css: figures/start.css

{
  "figure": "waves",
  "alt": "The error with random waves goes down from about 0.73 °C with 10 columns to 0.67 °C with 100 columns, the same as with the RBF"
}
:::

Each dot is another random draw. With 100 columns, the waves are as good as the RBF. The two guesses are still not the same: they are 0.06 °C apart.
::::

So we need 100 columns, and not 3,568. [Page 2.5](#kern-spectrum) shows where the waves come from, and [chapter 17](#kern-ch17) how to choose better ones.

:::{dropdown} Code: the RBF, and a few of its columns

The RBF takes about half a minute, the waves less than a second.

```python
c, key = 1e-3, jax.random.key(0)


def exact(A, a, B):
    model = kl.KRR(kernel=kl.RBF(lengthscale=8.0), regularization=c / len(a))
    return np.asarray(model.fit(jnp.asarray(A), jnp.asarray(a)).predict(jnp.asarray(B)))


def drawn(A, a, B, many=50):
    waves = kl.RandomFourierFeatures(many, key).fit(
        kl.RBF(lengthscale=8.0), jnp.asarray(A)
    )
    return np.asarray(waves(jnp.asarray(B))) @ ridge(
        np.asarray(waves(jnp.asarray(A))), a, c
    )


print(left_days(exact), left_days(drawn))  # 0.67 0.67
```
:::

(kern-routes-step-6)=
### Step 6: What resists

To see if a method can take route 2, ask one question: **what does it do with the data?**

| The method uses | Example | Written with a kernel |
|:--|:--|:--|
| a weighted sum of columns | regression, classifier | $\sum_n \alpha_n k(\vect{x}_n, \vect{x})$ |
| a distance | nearest neighbour, k-means | $\Vert \gvect{\phi}(\vect{x}) - \gvect{\phi}(\vect{x}') \Vert^2 = k(\vect{x}, \vect{x}) - 2 k(\vect{x}, \vect{x}') + k(\vect{x}', \vect{x}')$ |
| a mean | distance to the mean of a group | averages of $k$ over the group |
| the covariance of the columns | principal components | the kernel matrix with its mean taken out |
| one column at a time | tree, lasso | not possible |

The last row is the one that resists. A tree asks questions like "is column 2 larger than 3?". A dot product mixes all columns, so nobody can find column 2 in it. Here is a test that shows it. We turn the first two columns into each other, like a map that you turn on the table. A dot product doesn't change when we turn both rows, so a method on route 2 can't notice. But a tree cuts along the axes, and now the axes are other ones.

::::{figure}
:label: fig-kern-routes-turn

:::{anywidget} figures/routes.mjs
:css: figures/start.css

{
  "figure": "turn",
  "alt": "On the left the first two columns as points with two turning axes. On the right the errors against the angle: the tree goes from 0.87 to 1.13 °C, the line and the cubes stay flat at 0.76 and 0.67 °C"
}
:::

Turn the axes. The tree gets better at 20° and worse at 60°. The line and the cubes stay the same to the last digit.
::::

This also tells you when to like a tree. If your columns mean something and you want an answer like "above 3 °C", a tree gives you one, and a kernel doesn't. A tree or a lasso can still take route 1. But then the answer is about the new columns, "the damp times the slant is larger than 100", and not about the old ones.

(kern-routes-test)=
## Does it work?

Each day is guessed from the other eleven days. The ridge and the length are chosen from the other days too: in three groups, they guess each other, and the best setting wins. The day itself has no say.

| Method | Error, °C | Error above 60°, °C |
|:--|--:|--:|
| The satellite, not corrected | 6.23 | 7.05 |
| A tree | 1.00 | 1.27 |
| Straight line | 0.76 | 0.99 |
| Straight line on 1/cos of the slant | 0.68 | 0.80 |
| Squares and products of two | 0.68 | 0.76 |
| Products of three | 0.67 | 0.74 |
| Products of four | 0.71 | 0.90 |
| RBF | 0.67 | 0.76 |
| The agency's own temperature | 0.58 | 0.67 |

::::{figure}
:label: fig-kern-routes-days

:::{anywidget} figures/routes.mjs
:css: figures/start.css

{
  "figure": "days",
  "alt": "The errors of each method on twelve days as dots. The RBF is a bit left of the straight line on most days, and the agency is far left of both"
}
:::

Each dot is one day. Point at one to compare the methods on this day.
::::

**The bend helps, by about 0.1 °C,** and most at the edge of the view. It doesn't matter much which bend we take. The RBF found by itself what we know from the physics, but not more: a straight line on the right column is less than 0.02 °C behind.

The rest is probably not a bend. Thin clouds can hide in a pixel, and four numbers can't say in which layer the damp is. No kernel can find what is not in the columns. The agency is clearly better, with 0.58 °C. Its formula is of the kind that also uses a first guess of the temperature [@walton1998; @petrenko2014], so it knows something that we don't. And it had a say in which pixels we call clear, because we only kept the ones that it calls good. **A better column beats a better kernel.**

(kern-routes-cost)=
## What it costs

| | Route 1, $R$ columns | Route 2, any kernel |
|:--|:--|:--|
| Unknowns | $R = \binom{D+p}{p}$ for all products | $N$ |
| Make the matrix | $N R^2$ | $N^2 D$ |
| Solve | $\tfrac13 R^3$ | $\tfrac13 N^3$ |
| Memory | $8 (N R + R^2)$ bytes | $8 N^2$ bytes |
| One new guess | $R$ | $N D$ |

**Numbers check.** Columns: $\binom{4+3}{3} = 35$ ✓. Route 1: $3{,}568 \times 35^2 = 4 \times 10^6$ operations. Route 2: $\tfrac13 \times 3{,}568^3 = 1.5 \times 10^{10}$, and $8 \times 3{,}568^2$ = 102 MB ✓. This is 3,000 times more work. We measured 400 times, because small matrices don't use the computer well.

All fits for this page took four minutes, most of it for choosing the length and the ridge of the RBF. The numbers for 100 channels are computed from the formulas, not run.

(kern-routes-breaks)=
## When it breaks

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#kern-routes-a1), only dot products | the method looks at single columns | the result changes when you turn the columns | stay on route 1 |
| [A2](#kern-routes-a2), a real dot product | a similarity that you made up | a negative eigenvalue, a solve that fails | [make it valid](#kern-valid) |
| [A3](#kern-routes-a3), one scale | columns with different units | one column decides everything | scale the columns, or [one length each](#kern-input) |
| The power is small | $p \ge 4$ | the error goes up again, first at the edge of the data | a smaller power, or the RBF |
| New data are like the old ones | new regions, new seasons | a good error on the same day, and a bad one on new days | leave out whole days |

(kern-routes-which)=
## Which one to take

| You have | Take |
|:--|:--|
| physics that tells you which columns matter | these columns, on route 1 |
| few columns, many rows | all products of two or three, on route 1 |
| many columns, few rows | the polynomial kernel or the RBF, on route 2 |
| no idea about the bend, and up to some 10,000 rows | the RBF, on route 2 |
| no idea about the bend, and a million rows | random waves or [another short list](#kern-ch17), on route 1 |
| no columns at all, only similarities | route 2, there is no other way |
| the wish to say which column matters | a tree or a lasso on the columns that you understand |

(kern-routes-chapter)=
## The rest of the part

This is the whole recipe: write a method with dot products, and put a kernel in. From here on, each page takes one linear method and does it. We start with prediction, where [the first page](#kern-dials) looks at the two dials that we only turned quietly here, the length and the ridge.

(kern-routes-reference)=
## Words and symbols

{term}`Kernel trick` and {term}`representer theorem` are explained on [page 1.1](#kern-readings), {term}`polynomial kernel` on [page 2.1](#kern-base), {term}`primal` and {term}`dual` on [page 4.1](#kern-spaces). New here are:

:::{glossary}
Feature map
: The function $\gvect{\phi}$ that turns a row into a longer row, for example with all its products.

Random Fourier features
: A short list of waves with random directions, whose dot product is close to a kernel like the RBF.

Split window
: The trick to find the damp of the air from two infrared channels that it disturbs differently.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$, $D$ | pixels, columns | — | — |
| $\mat{X}$, $\vect{x}_n$ | the scaled table, and one row of it | $\mathbb{R}^{N \times D}$, $\mathbb{R}^{D}$ | — |
| $\vect{y}$ | temperature of the buoys without its mean | $\mathbb{R}^{N}$ | °C |
| $\gvect{\phi}(\vect{x})$, $\gmat{\Phi}$ | the new columns of one row, and of all rows | $\mathbb{R}^{R}$, $\mathbb{R}^{N \times R}$ | — |
| $\vect{w}$ | one weight for each new column | $\mathbb{R}^{R}$ | °C |
| $\gvect{\alpha}$ | one weight for each row | $\mathbb{R}^{N}$ | °C |
| $k(\vect{x}, \vect{x}')$ | the kernel | — | — |
| $p$ | the largest number of factors in a product | — | — |
| $c = \lambda N$ | the ridge | — | — |
| $\ell$ | the length of the RBF, in standard deviations | — | — |
| $\vect{\omega}_m$, $M$ | a random wave, and how many there are | $\mathbb{R}^{D}$, — | — |
:::

The numbers, the checks and the drawing code are in GeoBench, in [`reports/kern-split-window/`](https://github.com/jejjohnson/geobench/tree/main/reports/kern-split-window).
