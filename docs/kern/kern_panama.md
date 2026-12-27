---
title: "3b.2 · Which distance?"
subtitle: "Kernel tutorials · distances"
short_title: "3b.2 Which distance?"
description: "Two places on both sides of Panama are close for a bird and very far for a ship. A kernel believes the distance that you give it. We compare degrees, a flat map, the way along the surface, the way through the Earth, and the way by sea, first on the globe and then on ten maps of the sea around Panama."
label: "kern-panama"
date: "2026-12-27"
keywords: ["kernel", "distance", "great circle", "chord", "shortest path", "Dijkstra", "Panama", "upwelling", "sea surface temperature", "OISST", "kernellib"]
abbreviations:
  OISST: Optimum Interpolation Sea Surface Temperature, a daily world map made by NOAA from satellites, ships and buoys
---

+++ {"part": "abstract"}

In this tutorial we ask how far apart two places are, and we get five different answers. We see how wrong degrees are when we go north, when a flat map is good enough, and what to do if there is land in between. Our example is the sea around Panama. On the first of March the Pacific side is much colder than the Caribbean side, and they are only 124 km apart. If the kernel may only go by sea, the error close to the land bridge falls by 11 to 18 %. For the rest of the map nothing changes.

+++

(kern-panama-problem)=
## The problem

On the [last page](#kern-difference) we made a distance from a difference, and we were free to scale and tilt it. For places on the Earth there is one more question, and it comes first. **How far is it from here to there?** It depends on who travels.

### Running example: Two seas, and a bit of land

Between December and April strong winds blow from the Caribbean over the low parts of Central America. On the other side they push the warm surface water away, and cold water comes up. So in the Pacific there are cold spots in front of the gaps in the mountains, and in the Caribbean there are none. We take the map of the first of March from 2011 to 2020 [@huang2021oisst], and read the temperature at 50 places.

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Cells of the map with sea |  | 2,266 | — |
| Readings | $N$ | 50 or 100 | — |
| Maps, 2011 to 2020 |  | 10 | — |
| Spread of the temperature |  | 1.58 | °C |

::::{figure}
:label: fig-kern-panama-map

:::{anywidget} figures/panama.mjs
:css: figures/start.css

{
  "figure": "map",
  "alt": "A map of Central America. The Caribbean has everywhere about 27 degrees. The Pacific is warm with two cold spots, one in front of Nicaragua and one in the Gulf of Panama. Fifty dots are the readings"
}
:::

The first of March 2018. Grey is land.
::::

We look at two cells: one in front of Colón, in the Caribbean, and one in front of Panama City, in the Pacific. They are 124 km apart. In the ten years the first one had 27.5 °C on average, and the second one 24.3. If a reading of one is used to guess the other, we are wrong by about 3 °C.

:::{dropdown} Code: download the ten maps

It reads less than 5 MB and needs no login. The server is sometimes busy; then try again.

```python
import io
import urllib.request

import numpy as np

SITE = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/ncdcOisst21Agg_LonPM180.csvp"
WHAT = "?sst%5B({}-03-01)%5D%5B(0.0)%5D%5B(3.125):(14.875)%5D%5B(-89.875):(-74.125)%5D"
tables = []
for year in range(2011, 2021):
    text = urllib.request.urlopen(SITE + WHAT.format(year), timeout=300).read()
    tables.append(
        np.genfromtxt(
            io.StringIO(text.decode()), delimiter=",", skip_header=1, usecols=(2, 3, 4)
        )
    )
lat, lon = np.unique(tables[0][:, 0]), np.unique(tables[0][:, 1])
sea = np.stack([t[:, 2].reshape(len(lat), len(lon)) for t in tables])
wet = np.isfinite(sea).all(0)
row, col = np.nonzero(wet)
places, warm = np.c_[lon[col], lat[row]], sea[:, wet]  # longitude first
print(places.shape, warm.shape)
```
:::

(kern-panama-idea)=
## The idea

**ELI5: how far is your neighbour?** Your neighbour lives on the other side of a high wall. You can hear the radio through the wall, so for a sound the neighbour is 5 metres away. But if you want to bring a cake, you have to go around the whole block. Both answers are right. One is for sounds, and the other one is for cakes.

So ask what carries your quantity from one place to the other. Air goes over a small piece of land. Water doesn't.

:::{prf:algorithm} Choose a distance
**Input:** what you measure, and where.

1. Never use plain degrees, except close to the equator ([Step 1](#kern-panama-step-1)).
2. If your region is small, take a flat map in kilometres. If it is large, take the globe ([Step 2](#kern-panama-step-2)).
3. If something is in the way, like land, a mountain or a front, go around it, or cut the connection ([Step 3](#kern-panama-step-3)).
4. Check with hidden readings if it helps ([Is it good?](#kern-panama-test)), and check if the kernel is still valid.

**Output:** a table of distances for the kernel.
:::

(kern-panama-model)=
## What we assume

:::{prf:assumption} Only the distance counts
:label: kern-panama-a1
:enumerator: A1

Two pairs of places with the same distance are equally alike. No direction is special.
:::

:::{aside}
**A1 breaks** where wind and currents have a direction. The [last page](#kern-difference) has shown what to do then.
:::

:::{prf:assumption} The Earth is a ball
:label: kern-panama-a2
:enumerator: A2

It has a radius of $R$ = 6,371 km everywhere.
:::

:::{aside}
**A2 breaks** a little: the real Earth is flatter at the poles. The distances are wrong by up to 0.5 %. For a kernel this doesn't matter.
:::

(kern-panama-step-1)=
### Step 1: Degrees are not kilometres

One degree of latitude is 111 km, everywhere. One degree of longitude is 111 km at the equator, 56 km in Oslo at 60° N, and zero at the pole. So this distance is wrong:

$$
d_{\text{degrees}} = \sqrt{(\Delta \lambda)^2 + (\Delta \varphi)^2}
$$ (kern-panama-eq-degrees)

Here $\lambda$ is the longitude and $\varphi$ the latitude. The first repair is a flat map, where we make the degrees of longitude shorter, with the latitude $\varphi_0$ in the middle of our region and all angles in radians:

$$
d_{\text{flat}} = R \, \sqrt{(\cos \varphi_0 \, \Delta \lambda)^2 + (\Delta \varphi)^2}
$$ (kern-panama-eq-flat)

This is only a length for each column, so ARD from [page 2.3](#kern-input) with a number that we know. For Panama, at 9° N, $\cos \varphi_0$ = 0.99, and degrees are fine. For Norway they are wrong by a factor of two.

(kern-panama-step-2)=
### Step 2: Flat, along the surface, or through the Earth

A flat map gets worse when the region gets larger. Then there are two honest distances, and you know them from [page 3.1](#kern-valid). The {term}`great-circle distance` goes along the surface, like an aeroplane. The {term}`chord distance` goes straight through the Earth, like a tunnel. With the angle $\theta$ between two places, seen from the middle of the Earth:

$$
d_{\text{surface}} = R \, \theta, \qquad d_{\text{chord}} = 2 R \sin(\theta / 2)
$$ (kern-panama-eq-globe)

::::{figure}
:label: fig-kern-panama-globe

:::{anywidget} figures/panama.mjs
:css: figures/start.css

{
  "figure": "globe",
  "alt": "The distance between two places on the same latitude, against the latitude. In degrees it is always the same. The other three fall to zero at the pole. With 60 degrees between the places, the flat map is a bit too long, and the way through the Earth is the shortest"
}
:::

Two places at the same latitude. For 1° or 10° three lines lie on top of each other. Try 60° and 180°.
::::

| Two places at 60° N | 10° apart | 60° apart | 180° apart |
|:--|--:|--:|--:|
| Degrees, 111 km for each | 1,112 km | 6,672 km | 20,015 km |
| Flat map | 556 km | 3,336 km | 10,008 km |
| Along the surface | 555 km | 3,220 km | 6,672 km |
| Through the Earth | 555 km | 3,186 km | 6,371 km |

**Numbers check.** At 60° N and on opposite sides of the Earth, the shortest way goes over the pole: 2 × 30° × 111.2 km = 6,672 km ✓. And the tunnel makes a triangle with three equal sides: 6,371 km ✓.

For a region of some hundred km the choice between the last three doesn't matter. Near the equator the region can be larger. Far in the north it can't: on a flat map made for 60° N, two places at 55.5° N that are 1,005 km apart seem to be only 890 km apart. For the whole globe take the chord, because every kernel stays valid with it. And both of them know that 179° E and 179° W are neighbours.

:::{dropdown} Code: the distances in kernellib

```python
import jax
import jax.numpy as jnp
from kernellib.functional import chordal_distance, great_circle_distance

jax.config.update("jax_enable_x64", True)
R = 6371.0

west, east = jnp.array([[0.0, 60.0]]), jnp.array([[180.0, 60.0]])
print(great_circle_distance(west, east, radius=R))  # 6672
print(chordal_distance(west, east, radius=R))  # 6371

colon, panama_city = jnp.array([[-79.875, 9.625]]), jnp.array([[-79.375, 8.625]])
print(great_circle_distance(colon, panama_city, radius=R))  # 124
```
:::

(kern-panama-step-3)=
### Step 3: Go by sea

All distances until now go over land as if it were not there. From Colón to Panama City they say 124 km. Without the canal, a ship has to go around South America. On a coarse world map we find 19,000 km for this.

To compute it we need a network. Every cell of the map with sea is a point. We connect it with the cells around it, up to three cells away, if the straight line stays on the sea. Each connection gets its length in km. Then we look for the {term}`shortest path`:

$$
d_{\text{sea}}(\vect{x}, \vect{x}') = \min_{\text{paths}} \sum_{\text{steps}} d_{\text{surface}}(\text{step})
$$ (kern-panama-eq-sea)

Dijkstra's algorithm finds it [@dijkstra1959]. It starts at one place, and always goes on from the nearest place that is not finished yet. After one run we know the distance from this place to *all* others.

::::{figure}
:label: fig-kern-panama-reach

:::{anywidget} figures/panama.mjs
:css: figures/start.css

{
  "figure": "reach",
  "alt": "Two maps with a black dot in the Gulf of Panama. On the left the likeness is a round spot that also covers the Caribbean side. On the right it goes around the peninsula and doesn't enter the Caribbean"
}
:::

Dark blue: the kernel says that this place is like the black dot. Move the pointer to move the orange dot, and click to move the black one. Cross to the Caribbean.
::::

The two dots at the start lie on both sides of the Azuero peninsula: 123 km over land, and 322 km by sea. If you go to the Caribbean, there is no way at all. Our map ends at 3° N, so the ship can't go around. We take the distance as infinite, and then the kernel is zero. With 19,000 km it would be zero, too.

**A cheaper way.** Often we don't need the path. It is enough to say that two readings in different oceans have nothing to do with each other. We keep the great-circle distance inside each ocean, and set the kernel to zero between them. The kernel matrix then has one block for each ocean and zeros between them. It is valid if the kernel is valid in each ocean, for example with the chord. On our small map the chord and the great circle are the same within 0.2 km for places up to 500 km apart.

**Is the way by sea valid?** Nobody promises this. With the RBF or the Matérn we need a straight-line distance, and a path around a corner is not straight. In our test the kernel matrix had a smallest eigenvalue of −0.02 for some of the lengths that we tried. It must not be negative. With the lengths that we use in the end (150 to 370 km) the matrix of the *readings* was always positive, so we can compute the map. But this is luck. If we take all 2,266 cells and 190 km, the smallest eigenvalue is −0.08. So this is not a valid kernel, and you can't draw random maps from it or trust its error bars. The [next page](#kern-hidden) explains how to see it from the distances. And [chapter 14](#kern-ch14) has kernels that know the coast and are always valid.

(kern-panama-solved)=
### Running example: The first of March

We take a Matérn 3/2 for all three distances, and change nothing but the table of distances. In kernellib each of these kernels has a `shape`, which takes the squared distance divided by $\ell^2$. So we can give it any distance. The length and the noise come from {term}`leave-one-out`, once for all ten years.

:::{dropdown} Code: the way by sea, and three maps

The network here has connections to the 16 closest cells and a simple check for land. The report uses 32 and a stricter one, so the last digits can differ.

```python
import kernellib as kl
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

number = np.full(wet.shape, -1)
number[wet] = np.arange(len(places))
start, end = [], []
steps = [(0, 1), (1, 0), (1, 1), (1, -1), (1, 2), (2, 1), (1, -2), (2, -1)]
for r, c in zip(row, col, strict=True):
    for up, right in steps:
        path = [(r + t * up, c + t * right) for t in np.linspace(0, 1, 9)]
        cells = [(int(np.rint(a)), int(np.rint(b))) for a, b in path]
        inside = all(0 <= b < len(lon) and a < len(lat) for a, b in cells)
        if inside and all(wet[cell] for cell in cells):
            start.append(number[r, c])
            end.append(number[cells[-1]])

straight = np.asarray(great_circle_distance(places, places, radius=R))
km = straight[start, end]
network = coo_matrix((km, (start, end)), shape=straight.shape).tocsr()
_, ocean = connected_components(network, directed=False)

seen = np.random.default_rng(0).choice(len(places), 50, replace=False)
by_sea = dijkstra(network, directed=False, indices=seen).T
same = ocean[:, None] == ocean[seen]
tables = {
    "straight": straight[:, seen],
    "no land crossing": np.where(same, straight[:, seen], np.inf),
    "by sea": by_sea,
}


def matern(d, length):
    d = np.minimum(d, 1e5)  # so far that the kernel is zero
    return np.asarray(kl.Matern(nu=1.5).shape((d / length) ** 2))


y = warm[:, seen]
mean, size = y.mean(1, keepdims=True), y.std(1, keepdims=True)
unread = ~np.isin(np.arange(len(places)), seen)
crossing = unread & (np.where(same, np.inf, straight[:, seen]).min(1) < 250)
for name, d in tables.items():
    best = (np.inf,)
    for length in np.geomspace(100, 4000, 18):
        for noise in (0.03, 0.1, 0.3):
            K = matern(d[seen], length) + noise**2 * np.eye(len(seen))
            inverse = np.linalg.inv(K)
            alpha = (y - mean) / size @ inverse
            left_out = np.mean((size * alpha / np.diag(inverse)) ** 2)
            if left_out < best[0]:
                best = left_out, length, alpha
    _, length, alpha = best
    wrong = mean + size * (alpha @ matern(d, length).T) - warm
    print(
        name,
        round(length),
        np.sqrt(np.mean(wrong[:, unread] ** 2)).round(2),
        np.sqrt(np.mean(wrong[:, crossing] ** 2)).round(2),
    )
```
:::

::::{figure}
:label: fig-kern-panama-guess

:::{anywidget} figures/panama.mjs
:css: figures/start.css

{
  "figure": "guess",
  "alt": "The guess for the first of March 2018 from fifty readings. It has the two cold spots in the Pacific. The three distances give almost the same map, and differ near the land bridge"
}
:::

The first of March 2018 with 50 readings. Go to "Guess minus truth", change the distance, and look at both sides of Panama.
::::

(kern-panama-test)=
### Is it good?

One map with one set of places says little: with the set in the code above, cutting the connection wins. So we take 20 random sets of places, and all ten years. We look at all cells that we didn't read, and at those of them that have a reading from the *other* ocean within 250 km. This is where the land matters.

| Error in °C | 50 readings: everywhere | 50 readings: close to the other ocean | 100 readings: everywhere | 100 readings: close to the other ocean |
|:--|--:|--:|--:|--:|
| Straight, over land | 0.70 | 1.20 | 0.46 | 0.67 |
| Straight, but no land crossing | 0.69 | 1.13 | 0.44 | 0.55 |
| By sea | **0.68** | **1.06** | 0.45 | 0.55 |

**Close to the land bridge it helps.** The way by sea is better there in 19 of the 20 sets with 50 readings, and in all 20 with 100. The error falls by 11 % and 18 %.

**For the whole map you hardly see it.** Only 5 to 9 % of the cells are close to the other ocean. If you only look at one number for the whole map, you will say that the distance is not worth the work. Look where it matters.

**And with 100 readings you don't need the path.** Cutting the connection is as good, it is much simpler, and it keeps a valid kernel valid. The path earns its place when readings are rare and there are peninsulas.

(kern-panama-cost)=
## What it costs

| What | Operations | Here, $N$ = 50 |
|:--|:--|--:|
| Any straight distance to $M$ cells | $N M$ | 113,300 |
| Links of the network | $16 M$ at most, once | 32,054 |
| Way by sea to $M$ cells | $N$ runs of Dijkstra, each about $E \log M$ | $1.8 \times 10^7$ |

**Numbers check.** 50 × 2,266 = 113,300 ✓. And 50 × 32,054 × $\log_2$(2,266) = 1.8 × 10⁷ ✓. This takes well under a second. For all pairs of a map with a million cells it is far too much. Then only compute the way from the readings, and only up to a few lengths, because further away the kernel is zero anyway.

(kern-panama-breaks)=
## When it breaks

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#kern-panama-a1), only the distance counts | a current flows along the coast | errors that all lean in one direction | a [tilt or a stretch](#kern-difference) |
| [A2](#kern-panama-a2), a round Earth | you measure plate motion, not temperature | errors of 0.5 % | an ellipsoid, from a geodesy library |
| The map sees the land | a land bridge thinner than a cell | water leaks through. On our 2° world map we had to close Panama by hand | a finer map, or close it by hand |
| Nothing goes over land | wind and rain, which do | the cut makes the guess worse | keep the straight distance |
| The kernel stays valid | long lengths with a path distance | negative eigenvalues, or a solve that fails | cut the connection only, more noise, or a [kernel on a mesh](#kern-ch14) |

(kern-panama-which)=
## Which one to take

| You have | Take |
|:--|:--|
| a region of some hundred km, nothing in the way | a flat map in km |
| an ocean basin or the globe | the chord, with `Chordal` |
| two seas and a wall between them | the chord or the flat map, and zero across the wall |
| a coast with bays, islands and few readings | the way by sea, and check the eigenvalues |
| a river, roads, a network of pipes | the way along the network ([chapter 14](#kern-ch14)) |
| something in the air | the straight distance, and perhaps the height as one more column |

(kern-panama-chapter)=
## The chapter

| Page | Question |
|:--|:--|
| [3b.1](#kern-difference) | What is the difference, and what does the distance forget? |
| 3b.2, this page | Which distance is the right one? |
| [3b.3](#kern-hidden) | Which distances give a kernel, and which distance is hidden in a kernel? |
| [3b.4](#kern-crowd) | How do we compute them for 100,000 points, and correctly? |

(kern-panama-reference)=
## Words and symbols

{term}`Great-circle distance` and {term}`chord distance` are explained on [page 3.1](#kern-valid), and {term}`leave-one-out` on [page 2.1](#kern-base). New here is:

:::{glossary}
Shortest path
: The way through a network with the smallest sum of lengths. By sea, it is what a ship would do.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$, $M$ | readings, cells of the map | — | — |
| $E$ | links of the network | — | — |
| $\vect{x}$ | a place: longitude $\lambda$ and latitude $\varphi$ | $\mathbb{R}^2$ | ° or rad |
| $\varphi_0$ | latitude in the middle of the region | $\mathbb{R}$ | rad |
| $R$ | radius of the Earth | $\mathbb{R}_{> 0}$ | km |
| $\theta$ | angle between two places | $[0, \pi]$ | rad |
| $d$ | distance | $\mathbb{R}_{\ge 0}$ | km |
:::

The numbers, the checks and the drawing code are in GeoBench, in [`reports/kern-two-oceans/`](https://github.com/jejjohnson/geobench/tree/main/reports/kern-two-oceans).
