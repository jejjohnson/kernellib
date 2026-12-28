---
title: Kernel tutorials
subtitle: "The contents: 75 notebooks in six parts"
short_title: Contents
description: "The contents of the kernellib tutorials: 75 notebooks in 23 chapters and six parts, with what each chapter is, its essence, its objectives, its key equations, and what exists today."
---

+++ {"part": "abstract"}

A kernel $k(\vect{x}, \vect{x}')$ says how alike two inputs are, and a kernel method turns those answers into a prediction, a map, a test or a picture.
These tutorials teach kernels in six parts, each answering one question: what a kernel is, how to kernelise a model, what the data say, which kernel fits data on the Earth, what to give up when there is too much data, and how it all works together.
This page says, for each part and each chapter, what it is, its essence and what you can do by the end of it, then gives the key equations and one row per notebook.

+++

## Reading this page

A chapter is one subject and a notebook is one sitting with one idea.
Each chapter opens with an ELI5 (explain it like I'm five): the problem it solves, in everyday words and without symbols.
[Parts I](#kern-part-1) and [II](#kern-part-2) are read in order, and Parts III, IV and V can then be read in any order.
Each step is checked against an exact answer where one exists: a closed form, a dense solve or a reference implementation.

The marks say where a notebook stands:
- **exists**: an executed notebook, a page or a guide in these docs covers it today, at least in part, and its link is in the row; **port**: one exists in a sister library's docs; **new**: it is still to be written;
- **moves here**: it was planned in the [Gaussian-process series](https://jejjohnson.github.io/pyrox/tutorials/) and is taught here instead;
- **⚒** marks a notebook that needs something built in one of the libraries first, often for only part of it; the pieces are listed [at the end](#kern-build-list).

Throughout, $N$ is the number of samples and $D$ the number of input columns, so the data matrix $\mat{X}$ is $N \times D$ with one sample $\vect{x}_n$ per row.
The kernel matrix is $\mat{K}$ with $K_{nm} = k(\vect{x}_n, \vect{x}_m)$, and $\vect{k}_*$ holds $k(\vect{x}_n, \vect{x}_*)$ for a new input $\vect{x}_*$.
The ridge is written $\lambda N$, as in `KRR`, so that $\lambda$ keeps its meaning when the data grow.

(kern-levels-roles)=
## Levels and roles

The whole series is one sentence: **say what "alike" means with a kernel, do one thing to its matrix, and pay for the size of the data only as much as you must.**
Every chapter opens one word of that sentence, and every notebook opens one word of its chapter.
So each entry in the contents carries a level and a role, and a notebook also says what you call in it.

**The level is how deep you have opened the method.**
Level 1 runs all of it on one problem, which is what chapter 1 and the four applications of Part VI do.
Level 2 opens one piece, and level 3 opens one piece of that.

**The role is the job a piece does for the entry above it**, named as a part of speech after GeoStack's [role ladder](https://github.com/jejjohnson/geostack/blob/main/plugins/geostack/skills/role-ladder/SKILL.md).

| Role | It answers | Chapters | Example |
| --- | --- | --- | --- |
| noun | what is it about? | [2](#kern-ch2), [12](#kern-ch12) to [14](#kern-ch14), [17](#kern-ch17) | the kernel, sea level on a globe, a coastline's mesh |
| adjective | what is it like, and what does that allow? | [3](#kern-ch3), [15](#kern-ch15) | valid, far-reaching, divergence-free |
| verb | what is done? | [4](#kern-ch4) to [11](#kern-ch11) | predict, decompose, average, differentiate |
| adverb | how, and what could you swap? | [16](#kern-ch16), [18](#kern-ch18) | by products alone, in many small steps |
| sentence | what does the whole thing do? | [1](#kern-ch1), [19](#kern-ch19) to [22](#kern-ch22) | a global map from satellite soundings |

The roles follow the parts.
Parts II and III are verbs, because there the kernel stays the same and you do something new to its matrix: solve, decompose, average or differentiate.
Part IV goes back to the noun: a map of sea level uses the same solve on a flat box and on a globe, and only the kernel changes.
Part V trades between two roles: [chapter 17](#kern-ch17) changes the noun (a simpler kernel, a different answer), whereas chapters [16](#kern-ch16) and [18](#kern-ch18) change the adverb (the same kernel, a cheaper route).

**What you call is the main object you import, and its rung on the same ladder.**
The two can differ because a role looks up at the chapter above it, whereas a rung stays with the object wherever it is used.
[14.2](#kern-ch14) is a noun (one Laplacian, many kernels), but what you call is `laplacian_eigpairs`, which prepares its eigenvectors once.

| Rung | What it is | Same word as |
| --- | --- | --- |
| structure | what the calls act on, such as a kernel or a set of features | noun |
| primitive | one call on it | verb |
| strategy | settings that say how to compute | adverb |
| model | an object that holds meaning and state | noun phrase |
| algorithm | a method over models, as one function | sentence |
| setup | builds a structure or a model's state once, beside the ladder | none |

A dash means that the row names nothing from kernellib yet, often because the notebook needs new code (⚒).
Where a row names several objects, the column gives the one that carries the notebook's idea.

(kern-contents-tree)=
## The contents

The columns on the left are the level, the status, the role and the rung of what you call: ✓ a notebook covers it today, ◐ part of it exists, ○ it is still to be written.

```text
L1    sentence                Kernels (75)
                              ├── I · What is a kernel? (15)
L1    sentence                │   ├── 1  One kernel, four readings
L2  ✓ noun         structure  │   │   ├── 1.1  One kernel, read four ways: similarity, features, covariance, penalty
L2  ✓ verb         model      │   │   └── 1.2  One matrix, four verbs: average, solve, decompose, differentiate
L2    noun                    │   ├── 2  Build one
L3  ✓ noun         structure  │   │   ├── 2.1  Base kernels: smoothness, length, variance
L3  ✓ verb         structure  │   │   ├── 2.2  Work on the function: add, multiply, scale, mix
L3  ✓ verb         structure  │   │   ├── 2.3  Work on the input: scale, ARD, tilt, coordinates, warp
L3  ✓ verb         structure  │   │   ├── 2.4  Work on the basis: any features, and the full kernel they equal
L3  ✓ verb         structure  │   │   ├── 2.5  Work on the spectrum: pick the frequencies, get the kernel
L3  ✓ verb         structure  │   │   └── 2.6  Work on the output: many outputs, one kernel
L2    adjective               │   ├── 3  Before you use it
L3  ✓ adjective    structure  │   │   ├── 3.1  Is it valid? Rules, traps, and writing your own
L3  ✓ adjective               │   │   ├── 3.2  How much does it hold? Eigenvalues and effective rank
L3  ✓ adjective    primitive  │   │   └── 3.3  How far does it reach? Choosing a lengthscale without a likelihood
L2    noun                    │   └── 3b Distances
L3  ✓ noun         structure  │       ├── 3b.1 Differences and distances: what the direction is worth
L3  ✓ noun         primitive  │       ├── 3b.2 Which distance? Straight, scaled, round the globe, round the coast
L3  ✓ noun         primitive  │       ├── 3b.3 From distance to kernel and back
L3  ✓ adverb       primitive  │       └── 3b.4 Computing them well: rounding, batches, neighbours, slopes
                              ├── II · Kernelise a model (22): what if a straight line isn't enough?
L2    verb                    │   ├── 4  The recipe
L3  ✓ adverb       model      │   │   ├── 4.1  Two spaces, one answer: a weight per feature, or a weight per sample
L3  ✓ adverb       structure  │   │   └── 4.2  Two ways to kernelise anything: swap the inputs, or the dot product
L2    verb                    │   ├── 5  Predict
L3  ✓ noun phrase  model      │   │   ├── 5.1  Linear regression → kernel ridge
L3  ✓ noun phrase  model      │   │   ├── 5.2  Bayesian linear regression → Gaussian process
L3  ✓ noun phrase             │   │   ├── 5.3  Linear classifier → kernel classifier  ⚒
L3  ✓ noun phrase             │   │   ├── 5.4  Local average → kernel smoothing
L3  ✓ noun phrase             │   │   ├── 5.5  Kernel smoothing → attention
L3  ✓ noun         structure  │   │   └── 5.6  One output → many: when does sharing help?
L2    verb                    │   ├── 6  Find the structure
L3  ✓ noun phrase  model      │   │   ├── 6.1  PCA → kernel PCA, and the way back
L3  ✓ noun phrase             │   │   ├── 6.2  CCA → kernel CCA: what do two fields share?  ⚒
L3  ✓ noun phrase  model      │   │   └── 6.3  Manifold learning: kernel PCA with a kernel built from neighbours
L2    verb                    │   ├── 7  Groups and anomalies
L3  ✓ verb                    │   │   ├── 7.1  k-means → kernel k-means and spectral clustering  ⚒
L3  ✓ verb                    │   │   ├── 7.2  A boundary → anomaly detection: what looks unusual?  ⚒
L3  ✓ verb         model      │   │   └── 7.3  A difference → anomalous change detection: which change is unusual?
L2    verb                    │   ├── 8  Dependence: measure it, remove it, seek it
L3  ✓ verb         primitive  │   │   ├── 8.1  Correlation → HSIC: are two variables related?
L3  ◐ verb         model      │   │   ├── 8.2  Remove it from a regression: one more term in the solve
L3  ◐ verb         model      │   │   ├── 8.3  Remove it from a representation, or seek it: steered kernel PCA
L3  ◐ verb         primitive  │   │   └── 8.4  Remove it from any model: the penalty inside a training loop
L2    verb                    │   └── 9  Don't know the kernel? Learn it
L3  ✓ noun         model      │       ├── 9.1  Don't know the lengths? Learn them: gradients through a fit
L3  ✓ noun         structure  │       ├── 9.2  Don't know the frequencies? Learn them: spectral mixtures
L3  ✓ noun         structure  │       ├── 9.3  Don't know the inputs? Learn them: a network inside the kernel
L3  ✓ noun         structure  │       └── 9.4  Is a network already a kernel? Arc-cosine and the NTK  ⚒
                              ├── III · Compare and explain (8): what does the data say?
L2    verb                    │   ├── 10 Average
L3  ○ verb         model      │   │   ├── 10.1 Where is the data? Density and bandwidth
L3  ✓ verb         primitive  │   │   ├── 10.2 Are two samples the same? MMD and energy distance
L3  ○ noun         primitive  │   │   ├── 10.3 When each data point is a whole distribution  ⚒
L3  ○ verb         primitive  │   │   ├── 10.4 Can you trust the p-value? Permutations, power, sample size
L3  ✓ verb         primitive  │   │   └── 10.5 How alike are two models? CKA and Taylor diagrams
L2    verb                    │   └── 11 Differentiate
L3  ✓ noun         structure  │       ├── 11.1 The kernel: learning from values and slopes
L3  ◐ noun         primitive  │       ├── 11.2 The fit: gradients, curvature, which input matters
L3  ◐ noun         primitive  │       └── 11.3 The statistic: which points drive it, and moving them
                              ├── IV · Kernels for the Earth (13): where does your data live?
L2    noun                    │   ├── 12 Space and time
L3  ✓ verb         primitive  │   │   ├── 12.1 Variograms: how fast do neighbours stop agreeing?
L3  ○ adjective    structure  │   │   ├── 12.2 When the scale changes from place to place: ℓ(x)
L3  ◐ adjective    structure  │   │   ├── 12.3 Space and time together: non-separable, moving fields
L3  ○ noun                    │   │   ├── 12.4 Thin plates: kernels that need a trend  ⚒
L3  ○ verb         primitive  │   │   └── 12.5 Too few samples: tapering away agreement by chance
L2    noun                    │   ├── 13 On the sphere
L3  ✓ noun         structure  │   │   ├── 13.1 Distance on a globe, and the trap in it
L3  ◐ noun         structure  │   │   └── 13.2 Kernels by their spectrum: harmonics, heat, Matérn, regions
L2    noun                    │   ├── 14 Networks and surfaces
L3  ✓ noun         setup      │   │   ├── 14.1 Who is my neighbour? Building the graph
L3  ✓ noun         setup      │   │   ├── 14.2 One Laplacian, many kernels: heat, Matérn, random walk
L3  ✓ verb         setup      │   │   ├── 14.3 A few labels, a whole map: spreading labels over a graph
L3  ◐ noun         structure  │   │   ├── 14.4 Coastlines and surfaces: kernels on a mesh
L3  ○ noun         structure  │   │   └── 14.5 Rivers: upstream, downstream
L2    adjective               │   └── 15 Currents and winds
L3  ○ adjective    structure  │       └── 15.1 Curl-free, divergence-free, and splitting a flow in two  ⚒
                              ├── V · Too much data (13): what do you give up when the matrix won't fit?
L2    adverb                  │   ├── 16 Nothing: same kernel, never stored
L3  ✓ adverb       structure  │   │   ├── 16.1 Products in batches, at two precisions
L3  ○ adverb                  │   │   └── 16.2 Far away, in bulk: fast multipole  ⚒
L2    noun                    │   ├── 17 The kernel: a simpler one
L3  ◐ adjective    structure  │   │   ├── 17.1 Put in zeros: tapers and compact support
L3  ○ noun         model      │   │   ├── 17.2 Cut it into patches: split, solve, blend
L3  ◐ noun         structure  │   │   ├── 17.3 Few features: random, orthogonal, fixed
L3  ◐ noun         structure  │   │   ├── 17.4 Features beyond flat space: spheres, graphs, meshes, flows
L3  ✓ noun         setup      │   │   ├── 17.5 Few points: Nyström and choosing landmarks
L3  ○ noun         structure  │   │   └── 17.6 What did it miss? Low rank plus neighbours
L2    adverb                  │   └── 18 The exact solution: one solve, or many steps
L3  ○ adverb       model      │       ├── 18.1 One solve: Cholesky, and every ridge from one decomposition
L3  ✓ adverb       model      │       ├── 18.2 A few clever steps: conjugate gradients, preconditioners, Falkon
L3  ○ adverb                  │       ├── 18.3 Many simple steps: gradient descent, where stopping early is a ridge
L3  ◐ adverb       model      │       ├── 18.4 Small batches: SGD, EigenPro and dual descent  ⚒
L3  ◐ adverb       model      │       └── 18.5 The other verbs at scale: averages and eigenvectors
                              └── VI · Put it to work (4)
L1  ○ sentence     primitive      ├── 19 Climate:    19.1 Which models agree with the record, and did it shift?
L1  ✓ sentence     model          ├── 20 Land:       20.1 A land-cover map from a handful of labels
L1  ◐ sentence     structure      ├── 21 Atmosphere: 21.1 A global map from 100,000 satellite soundings
L1  ◐ sentence     model          └── 22 Society:    22.1 Who gets the loan? A fair model on census data
```

(kern-course)=
## The series

**What it is.**
Kernel methods are usually met one at a time, as a support vector machine, a kriging map, a two-sample test or a Gaussian process, and they look like different subjects.
They share one object.
You choose a function that says how alike two inputs are, fill a matrix with its answers, and then do one of four things with that matrix: average it, solve with it, decompose it or differentiate it.
This series teaches the object first, then the models it unlocks, then the questions it answers without a model, and only then the kernels that data on the Earth need and the ways to keep going when the matrix no longer fits.

**The essence.** A kernel method is one matrix of similarities and one thing done to it.

**Objectives.** By the end of the series you can:
- build a kernel that says what you mean, and check that it is valid;
- take a linear model, find its dot products and kernelise it;
- test whether two samples differ or two variables are related, and say how far to trust the answer;
- choose a kernel for a globe, a network, a coastline or a flow;
- scale a kernel method up and say what was given up.

**Where the Gaussian-process series takes over.**
Everything here is about the kernel and needs no probability model beyond a covariance.
The [Gaussian-process series](https://jejjohnson.github.io/pyrox/tutorials/) puts a Gaussian on top, and priors on what is unknown, so it owns error bars, the evidence, non-Gaussian data and every question of inference.
[5.2](#kern-ch5) is the door between the two.

(kern-part-1)=
## Part I · What is a kernel?

*What are you choosing when you choose one?*

**What it is.**
A kernel is a function of two inputs that returns one number.
That number can be read as a similarity, as a dot product of hidden features, as a covariance, or as the rule that decides which functions count as simple.
The part reads one kernel all four ways, then builds new ones, then checks a kernel before it is trusted with data.
Its last chapter opens the step in front of the kernel: how far apart are two inputs?

**The essence.** A kernel is where you write down what "alike" means, and everything after it follows from that choice.

**Objectives.** By the end of the part you can:
- move between the four readings of a kernel and say which one a method uses;
- build a kernel in five different ways and predict what each does to a fit;
- prove a kernel valid or find a counterexample;
- say how much detail a kernel can hold and how far it reaches;
- choose the distance inside a kernel, and compute it well.

| Reading | The object | The question it answers | Where it leads |
| --- | --- | --- | --- |
| Similarity | $k(\vect{x}, \vect{x}')$ | how alike are these two? | averages, tests, smoothing ([chapter 10](#kern-ch10)) |
| Features | $\gvect{\phi}(\vect{x})^\top \gvect{\phi}(\vect{x}')$ | what does it measure? | kernelised models ([chapter 4](#kern-ch4)) |
| Covariance | $\mathrm{cov}(f(\vect{x}), f(\vect{x}'))$ | what do I expect nearby? | Gaussian processes ([5.2](#kern-ch5)) |
| Penalty | ${\Vert f \Vert}_k^2$ | which functions are simple? | ridge regression ([5.1](#kern-ch5)) |

(kern-ch1)=
### 1 · One kernel, four readings

**Level 1 · sentence.** A few numbers and one kernel matrix, from data to answer.

**ELI5.**
You run a few weather stations and want to know how cold it is in a village between them.
You could say "stations near the village count more", or "every place has a height and a distance to the sea, and I compare those".
You could say "places like these tend to warm up together", or simply "temperature doesn't jump from one street to the next".
These sound like four different ideas.
They turn out to be one idea in four languages, and once you can translate, every method in this series is a variation on it.

**What it is.**
The first notebook takes one kernel on one small data set and computes the same prediction four times: as a solve with similarities, as a linear model on its features, as the mean of a Gaussian process, and as the smoothest function that passes near the data.
The second gives the map of the series.
It builds one kernel matrix and does four things to it, a few lines each: averaging gives a density and a test, solving gives a regression, decomposing gives a nonlinear PCA, and differentiating shows which input matters.

**The essence.** One function of two inputs has four readings, and one matrix has four uses.

**Objectives.** By the end of the chapter you can:
- read any kernel as a similarity, a dot product, a covariance and a penalty;
- check that the four readings give the same fit to rounding error;
- look at a new kernel method and name which of the four verbs it uses.

**Key equations**
- Similarity: $K_{nm} = k(\vect{x}_n, \vect{x}_m)$, one number per pair
- Features: $k(\vect{x}, \vect{x}') = \gvect{\phi}(\vect{x})^\top \gvect{\phi}(\vect{x}')$, possibly with infinitely many features
- Covariance: $\mathrm{cov}(f(\vect{x}), f(\vect{x}')) = k(\vect{x}, \vect{x}')$
- Penalty: for $f(\vect{x}) = \sum_n \alpha_n k(\vect{x}, \vect{x}_n)$, the roughness is ${\Vert f \Vert}_k^2 = \gvect{\alpha}^\top \mat{K} \gvect{\alpha}$
- Average: $\frac{1}{N} \sum_n k(\vect{x}_*, \vect{x}_n)$
- Solve: $(\mat{K} + \lambda N \mat{I}) \gvect{\alpha} = \vect{y}$
- Decompose: $\mat{K} = \mat{U} \gmat{\Lambda} \mat{U}^\top$
- Differentiate: $\nabla f(\vect{x}) = \sum_n \alpha_n \nabla_{\vect{x}} k(\vect{x}, \vect{x}_n)$

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 1.1 | One kernel, read four ways: similarity, features, covariance, penalty | noun | `RBF` (structure) | one prediction computed four ways, agreement to rounding error, what each reading makes obvious | exists, [across the Gulf Stream](#kern-readings) |
| 1.2 | One matrix, four verbs: average, solve, decompose, differentiate | verb | `KRR` (model) | one kernel matrix and four short methods, the map of the series | exists, [water bottles off California](#kern-verbs) |

(kern-ch2)=
### 2 · Build one

**Level 2 · noun.** The kernel, and the ways to build a new one from a few base kernels.

**ELI5.**
You want to guess the temperature in places where nobody measured it.
Near a station you copy the station, but what does "near" mean?
Two valleys far apart may behave alike, while the top and the bottom of one mountain do not.
Yesterday helps a little, and so does the same week last year.
Rain and temperature are related too, so a rain gauge may tell you something about warmth.
A kernel is where you write all of that down, and this chapter is the box of parts you build it from.

**What it is.**
The chapter starts with the base kernels and then gives five ways to make new ones: work on the function, on its input, on a basis, on the spectrum or on the output.
Every recipe is shown with the same four pictures: the kernel as a curve, its matrix, a few functions drawn from it, and one ridge fit to the same small data set.
The last picture shows what the choice does to a prediction, long before any theory of prediction is needed; the fit itself is explained in [5.1](#kern-ch5).

**The essence.** Start from a few base kernels and change the function, the input, the basis, the spectrum or the output; anything built this way is still a valid kernel.

**Objectives.** By the end of the chapter you can:
- read smoothness, length and variance from a kernel and from functions drawn from it;
- express "a trend plus a season that slowly changes" as sums and products of kernels;
- put the right map in front of a kernel: a scale per column, a tilt, longitude and latitude in 3-D, a log axis;
- turn any set of basis functions into a kernel, and find the weights that make a basis reproduce a kernel you chose;
- design a kernel by placing its frequencies;
- write a kernel for several outputs as an ordinary kernel on a longer input.

| Work on the… | You do | Example |
| --- | --- | --- |
| function | add, multiply, scale | a trend plus a season |
| input | map $\vect{x}$ first, then apply $k$ | a length per column, a log axis |
| basis | pick features and weights | polynomials, harmonics, random features |
| spectrum | pick frequencies and weights | a spectral mixture |
| output | treat the output's number as an input | rain and temperature together |

**Key equations**
- Matérn: $k_\nu(r) = \sigma^2 \frac{2^{1-\nu}}{\Gamma(\nu)} (\sqrt{2\nu} r/\ell)^\nu K_\nu(\sqrt{2\nu} r/\ell)$, with the RBF $\sigma^2 \exp(-r^2 / 2\ell^2)$ as $\nu \to \infty$
- Function: $k_1 + k_2$, $k_1 k_2$ and $a(\vect{x}) k(\vect{x}, \vect{x}') a(\vect{x}')$
- Input: $k_w(\vect{x}, \vect{x}') = k(w(\vect{x}), w(\vect{x}'))$ for any map $w$
- A ladder of maps: $\vect{x}/\ell$, then $x_d/\ell_d$ (one length per column, called ARD), then $\mat{L}^\top \vect{x}$ with $r^2 = (\vect{x} - \vect{x}')^\top \mat{L}\mat{L}^\top (\vect{x} - \vect{x}')$
- Basis: $k(\vect{x}, \vect{x}') = \gvect{\phi}(\vect{x})^\top \mat{S} \gvect{\phi}(\vect{x}')$ for any basis and any valid weight covariance $\mat{S}$
- Weights for a kernel you chose: on an orthonormal basis, $S_{ij} = \iint \phi_i(\vect{x}) k(\vect{x}, \vect{x}') \phi_j(\vect{x}') \mathrm{d}\vect{x} \mathrm{d}\vect{x}'$, which is usually dense
- The other way round (Mercer): a continuous kernel on a closed, bounded domain has a basis with independent weights, $k(\vect{x}, \vect{x}') = \sum_j s_j \phi_j(\vect{x}) \phi_j(\vect{x}')$ with $s_j \ge 0$
- Spectrum (Bochner, 1-D): $k(\tau) = \frac{1}{2\pi} \int S(\omega) e^{i\omega\tau} \mathrm{d}\omega$ is a stationary kernel for any $S \ge 0$ with a finite integral
- Spectral mixture, 1-D: $k(\tau) = \sum_q w_q \exp(-\frac{1}{2} v_q \tau^2) \cos(\mu_q \tau)$, a sum of RBF times cosine
- Output: $\mathrm{cov}(f_p(\vect{x}), f_q(\vect{x}')) = k((\vect{x}, p), (\vect{x}', q))$, an ordinary kernel on (place, output)
- Shared patterns: one pattern gives $\mat{B} \otimes \mat{K}$ (ICM) and several give $\sum_r \mat{B}_r \otimes \mat{K}_r$ (LMC)
- A cheap and an expensive version: $f_{\mathrm{fine}}(\vect{x}) = \rho f_{\mathrm{coarse}}(\vect{x}) + \delta(\vect{x})$

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 2.1 | Base kernels: smoothness, length, variance | noun | `Matern` (structure) | RBF, Matérn, rational quadratic, periodic, linear and polynomial, read from their curves, draws and fits | exists, [ten years off Nice](#kern-base) |
| 2.2 | Work on the function: add, multiply, scale, mix | verb | `Sum` (structure) | sums for "and", products for "while", an amplitude $a(\vect{x})$; why the result stays valid | exists, [a season with weather](#kern-combine) |
| 2.3 | Work on the input: scale, ARD, tilt, coordinates, warp | verb | `Warped` (structure) | choosing columns, a Cholesky tilt, cyclic time, longitude and latitude in 3-D, log axes; what each map keeps or breaks | exists, [the warm layer of the sea](#kern-input) |
| 2.4 | Work on the basis: any features, and the full kernel they equal | verb | `FeatureKernel` (structure) | features plus weights, finite rank, cosines that sum to the periodic kernel, sines on a box; projecting a kernel onto any basis, which representations are one-to-one | exists, [two thermometers and three patterns](#kern-basis) |
| 2.5 | Work on the spectrum: pick the frequencies, get the kernel | verb | `RandomFourierFeatures` (structure) | one spike, a few spikes, one bump, bumps anywhere, heavy tails; random draws from a spectrum; weights on pairs of frequencies | exists, [a day and a half without the buoy](#kern-spectrum) |
| 2.6 | Work on the output: many outputs, one kernel | verb | `Product` (structure) | the output's number as an input, shared patterns, coarse and fine versions | exists, [salt from heat in the deep sea](#kern-output) |

**Note on 2.3.** A tilt $\mat{L}$ that is learned describes how the function varies, not how the inputs are spread, so it is not the same as whitening the data.
An invertible linear map keeps a kernel stationary, and a nonlinear warp generally does not.
A map learned by a neural network is on [page 9.3](#kern-reef).

**Note on 2.4.** Any basis works: every family in `functax.basis` gives a valid kernel once its weights have a valid covariance $\mat{S}$.
What changes is which full kernel you get, and what "equal" means.

| Basis | Weights | Full kernel | Equal when |
| --- | --- | --- | --- |
| Polynomials, a few bumps | any $\mat{S}$ | linear, polynomial, or one with no name | always, with limited rank |
| Cosines and sines of one period | Bessel coefficients | periodic | the number of terms grows |
| Sines on a box (Hilbert space) | $S(\sqrt{\lambda_j})$ | Matérn, RBF | the number of terms and the box both grow |
| Cosines at random frequencies | equal | Matérn, RBF | on average, with an error that shrinks with more draws |
| Any other, such as Legendre | the projection $S_{ij}$, usually dense | one you chose, on the basis's domain | the number of terms grows |

The sines are zero on the edge of their box, so more terms alone never recover the kernel near that edge.

The notebook closes by asking which representations are one-to-one.

| Kernel and its… | One-to-one? | What can change |
| --- | --- | --- |
| spectrum | yes, for a continuous stationary kernel (Bochner) | nothing |
| precision on fixed points | yes, if the kernel matrix is invertible | nothing |
| features | no | rotate them: $\mat{Q} \gvect{\phi}$ with $\mat{Q}^\top \mat{Q} = \mat{I}$ gives the same kernel |
| stochastic differential equation | no | change the state's coordinates |

The precision and the differential equation are forms of a Gaussian process, so they belong to chapters 4 and 6 of the [Gaussian-process series](https://jejjohnson.github.io/pyrox/tutorials/).

**Note on 2.5.** Read from top to bottom, the table goes from one frequency to a kernel that need not be stationary.

| Put on the frequencies | You get |
| --- | --- |
| one spike | a cosine |
| a few spikes | a sparse-spectrum kernel |
| one bump at zero | the RBF |
| bumps anywhere | a spectral mixture |
| heavy tails | Matérn |
| weights on pairs of frequencies | a harmonizable kernel, which need not be stationary |

The notebook builds a spectral mixture from parts kernellib already has, in one dimension.
In more dimensions a product of a kernel with `Cosine` is not the same thing, because `Cosine` uses the distance between two inputs and not a direction; a cosine along a direction is two features, $\cos(\gvect{\mu}^\top \vect{x})$ and $\sin(\gvect{\mu}^\top \vect{x})$, in a `FeatureKernel`.
Fitting the frequencies to data is on [page 9.2](#kern-tides).

**Note on 2.6.** This is the layout the flow kernels of [chapter 15](#kern-ch15) already use.
Whether sharing between outputs helps a prediction is a separate question, and [5.6](#kern-ch5) answers it.

(kern-ch3)=
### 3 · Before you use it

**Level 2 · adjective.** Valid, low-rank, far-reaching: what a kernel is like before you use it.

**ELI5.**
You wrote your own rule for how alike two weather stations are, and it looks sensible.
Then the computer tells you a forecast is wrong by less than nothing, or it simply stops.
Some rules contradict themselves: A is like B, B is like C, yet A is nothing like C.
Others are fine but can only tell a few places apart, or call everything within a thousand kilometres "the same".
Three quick checks catch all of this before you spend a day on the results.

**What it is.**
The chapter asks three questions of a kernel before any model uses it.
Is it valid, so that no combination of inputs has a negative variance?
How much does it hold, meaning how many separate patterns its matrix can tell apart on your data?
How far does it reach, and can a good lengthscale be found without fitting a model?
The second answer also predicts what will be cheap later, because a matrix that holds little can be compressed.

**The essence.** Check that a kernel is valid, count what it can hold, and set how far it reaches.

**Objectives.** By the end of the chapter you can:
- prove a kernel valid from the rules that keep one valid, or find inputs that break it;
- write your own kernel, and pick the base class that unlocks the tools you need;
- read a kernel's eigenvalues and compute its effective dimension;
- choose a lengthscale from distances or from the targets, and say when that is not enough.

**Key equations**
- Valid: $\sum_{n,m} c_n c_m k(\vect{x}_n, \vect{x}_m) \ge 0$ for every set of inputs and every $\vect{c}$
- Rules that keep it valid: sums, products, positive scaling, limits, and any map of the inputs
- Effective dimension: $d_{\mathrm{eff}}(\lambda) = \sum_i \frac{\lambda_i}{\lambda_i + \lambda N}$ with $\lambda_i$ the eigenvalues of $\mat{K}$
- Median heuristic: $\ell = \mathrm{median}_{n < m} \Vert \vect{x}_n - \vect{x}_m \Vert$
- Alignment with the targets: $A = \frac{\vect{y}^\top \mat{K} \vect{y}}{{\Vert \mat{K} \Vert}_F {\Vert \vect{y} \Vert}^2}$, after centring both

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 3.1 | Is it valid? Rules, traps, and writing your own | adjective | `AbstractPointwiseKernel` (structure) | a negative eigenvalue as a counterexample; traps: an RBF of great-circle distance, `Tanh`, a cosine of distance in 2-D; the three base classes | exists, [a bell that breaks a world map](#kern-valid) |
| 3.2 | How much does it hold? Eigenvalues and effective rank | adjective | — | smoothness sets how fast eigenvalues fall, more data against more patterns, what can be compressed | exists, [one map from 260 or 909 patterns](#kern-rank) |
| 3.3 | How far does it reach? Choosing a lengthscale without a likelihood | adjective | `estimate_lengthscale` (primitive) | median and other rules of thumb, a length per column, a grid scored by alignment, when the rules fail | exists, [one length for the whole sea](#kern-reach) |

**Where each answer is used.** The traps of 3.1 come back on the globe in [13.1](#kern-ch13) and between distributions in [10.3](#kern-ch10).
The effective dimension of 3.2 sets the number of features and landmarks in [chapter 17](#kern-ch17).
When a rule of thumb is not enough, [12.1](#kern-ch12) reads the length from a variogram and [9.1](#kern-lengths) learns it.

(kern-ch3b)=
### 3b · Distances

**Level 2 · noun.** The distance that goes into the kernel.

**ELI5.**
Before you can say how alike two places are, you say how far apart they are.
That sounds easy, until you ask how far it is from one side of Panama to the other.
For a bird it is 80 km, for a ship without the canal it is a trip around South America, and for a fish it depends on whether it likes the cold.
A kernel believes whatever distance you give it, so it is worth a look before you choose the kernel.

**What it is.**
The chapters before took the distance for granted, and this one opens it.
It starts with the difference, which still knows the direction, and shows what is lost when only its length is kept.
Then it compares distances for the same two places, asks which of them may go into a kernel, and finds the distance that every kernel carries inside.
The last page is about computing: memory, rounding, neighbours, and the slope where two points meet.
It has the number 3b because it was added after the other chapters had their numbers.

**The essence.** The kernel only sees the distance, so choose the distance first.

**Objectives.** By the end of the chapter you can:
- say when a kernel needs the difference and when the distance is enough;
- choose between straight, scaled, great-circle and by-sea distances;
- test whether a distance gives a valid kernel, and read the distance out of a kernel;
- compute distances for many points without running out of memory or digits.

**Key equations**
- Difference and distance: $\gvect{\Delta} = \vect{x} - \vect{x}'$ and $d = \Vert \mat{A} \gvect{\Delta} \Vert$
- The distance inside a kernel: $d_k^2(\vect{x}, \vect{x}') = k(\vect{x}, \vect{x}) + k(\vect{x}', \vect{x}') - 2 k(\vect{x}, \vect{x}')$
- The variogram is half of it: $\gamma = \frac{1}{2} d_k^2$
- Schoenberg: $\exp(-\beta d^2)$ is valid for every $\beta > 0$ when, and only when, $d$ is a straight-line distance between features
- Expanded, for speed: $\Vert \vect{x} - \vect{x}' \Vert^2 = \Vert \vect{x} \Vert^2 + \Vert \vect{x}' \Vert^2 - 2 \vect{x}^\top \vect{x}'$

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 3b.1 | Differences and distances: what the direction is worth | noun | `LinearTransform` (structure) | a table of arrows against a table of numbers, a pattern that moves, a tilt, columns that go round | exists, [cold waves between seven buoys](#kern-difference) |
| 3b.2 | Which distance? Straight, scaled, round the globe, round the coast | noun | `great_circle_distance` (primitive) | the two sides of Panama, degrees against kilometres, the shortest way by sea, which one predicts best | exists, [the sea on both sides of Panama](#kern-panama) |
| 3b.3 | From distance to kernel and back | noun | `empirical_variogram` (primitive) | which distances give a valid kernel, the distance inside a kernel, a map drawn from distances | exists, [the distance hidden in the sea](#kern-hidden) |
| 3b.4 | Computing them well: rounding, batches, neighbours, slopes | adverb | `nearest_neighbors` (primitive) | memory for all pairs, the expanded square and its rounding, batches, a tree, the slope at zero | exists, [six satellites over the Atlantic](#kern-crowd) |

**Where each answer is used.** Moving patterns come back in [12.3](#kern-ch12), distances on the globe in [13.1](#kern-ch13), and the way along a network or a coast in [chapter 14](#kern-ch14).
Distances between whole samples or fields are in [chapter 10](#kern-ch10).

(kern-part-2)=
## Part II · Kernelise a model

*What if a straight line isn't enough?*

**What it is.**
Most of statistics and machine learning starts from linear models: regression, classification, principal components, clustering, correlation.
Many of them touch the data only through dot products between samples.
Replace that dot product with a kernel and the same algorithm becomes nonlinear, without a new algorithm.
The part explains why this works, applies it to one model after another, and ends with what to do when you don't know which kernel to use.

**The essence.** Find the dot products in a linear model, swap them for a kernel, and the straight line becomes a curve.

**Objectives.** By the end of the part you can:
- solve a linear model with one weight per feature or one weight per sample, and say why the answers agree;
- kernelise an algorithm you have not seen kernelised before, or explain why it can't be done exactly;
- choose between kernel ridge, a Gaussian process and a smoother for a prediction;
- measure whether two variables are related, and make a model forget one of them;
- learn a kernel from data, and tell when a neural network is one.

| Linear model | Kernel version | What you do with the matrix |
| --- | --- | --- |
| Linear regression | kernel ridge ([5.1](#kern-ch5)) | solve |
| Bayesian linear regression | Gaussian process ([5.2](#kern-ch5)) | solve, plus a variance |
| Linear classifier | kernel classifier ([5.3](#kern-ch5)) | solve, repeatedly |
| Local average | kernel smoothing ([5.4](#kern-ch5)), and attention ([5.5](#kern-ch5)) | average |
| PCA | kernel PCA ([6.1](#kern-ch6)) | decompose |
| CCA | kernel CCA ([6.2](#kern-ch6)) | decompose a pair |
| k-means | kernel k-means ([7.1](#kern-groups)) | average within groups |
| A boundary around the data | anomaly detection, with a one-class model ([7.2](#kern-salt)) | solve with limits |
| The difference of two images | anomalous change detection ([7.3](#kern-change)) | solve |
| Correlation | HSIC ([8.1](#kern-ch8)) | average the product of two |

**How each notebook in chapters 5 to 7 runs.**
It runs the plain model and watches it fail on data that curve.
It finds the dot products in the equations, swaps in the kernel and runs again.
Then it says what that cost, which is usually the readable coefficients and a matrix that grows with the square of the number of samples.
[Chapter 11](#kern-ch11) helps with the first and [Part V](#kern-part-5) with the second.

(kern-ch4)=
### 4 · The recipe

**Level 2 · verb.** Kernelise a linear model by writing it with similarities alone.

**ELI5.**
From space you see the colour of the sea, and you want to know how much algae is in it.
Simple rules such as "greener means more" work for a while, and then the relation bends.
You could invent extra columns, such as green squared or green times blue, and go on using the simple rule.
Or you could forget the columns and only ask how alike two patches of water are.
The surprise is that both roads lead to the same answer, and the second one works even when the list of extra columns would never end.

**What it is.**
Ridge regression can be solved for one weight per feature, called the primal, or for one weight per sample, called the dual.
The first works in feature space with a $D \times D$ matrix, and the second in sample space with an $N \times N$ one.
They give the same prediction, so the choice is only about cost.
The dual sees the inputs only through dot products, which opens the way to kernels.
The second notebook turns this into a recipe with two routes: replace the inputs by features and stay in the primal, or replace the dot product by a kernel and stay in the dual.

**The essence.** The weights are a mix of the data points, so a linear model can be written with similarities alone.

**Objectives.** By the end of the chapter you can:
- derive the dual of ridge regression and recover the primal weights from it;
- choose the space to solve in from the number of samples and features;
- kernelise an algorithm by either route, and say what each route costs;
- recognise the algorithms that resist.

| | Feature space (primal) | Sample space (dual) |
| --- | --- | --- |
| Unknowns | $\vect{w}$, one per feature | $\gvect{\alpha}$, one per sample |
| Matrix | $\mat{X}^\top \mat{X}$, how features vary together | $\mat{X} \mat{X}^\top$, how alike samples are |
| Solve | $O(N D^2 + D^3)$ | $O(N^2 D + N^3)$ |
| To go nonlinear | swap the inputs, $\vect{x} \to \gvect{\phi}(\vect{x})$ | swap the dot product, $\vect{x}^\top \vect{x}' \to k(\vect{x}, \vect{x}')$ |
| Works for | any algorithm, with a finite list of features | algorithms that use dot products only, with any kernel |

**Key equations**
- Primal: $(\mat{X}^\top \mat{X} + \lambda N \mat{I}_D) \vect{w} = \mat{X}^\top \vect{y}$, predict $\vect{w}^\top \vect{x}_*$
- Dual: $(\mat{X} \mat{X}^\top + \lambda N \mat{I}_N) \gvect{\alpha} = \vect{y}$, predict $\sum_n \alpha_n \vect{x}_n^\top \vect{x}_*$
- The bridge: $\vect{w} = \mat{X}^\top \gvect{\alpha}$, from $(\mat{X}^\top \mat{X} + c \mat{I}_D)^{-1} \mat{X}^\top = \mat{X}^\top (\mat{X} \mat{X}^\top + c \mat{I}_N)^{-1}$
- Reading the dual weights: $\alpha_n = \frac{y_n - f(\vect{x}_n)}{\lambda N}$, so a large one marks a sample the model struggles with
- Shared spectrum: $\mat{X}^\top \mat{X}$ and $\mat{X} \mat{X}^\top$ have the same nonzero eigenvalues
- The representer theorem: if a loss depends on $f$ only through its values at the data, plus an increasing function of ${\Vert f \Vert}_k$, then a minimiser has the form $f = \sum_n \alpha_n k(\cdot, \vect{x}_n)$

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 4.1 | Two spaces, one answer: a weight per feature, or a weight per sample | adverb | `KRR` (model) | primal and dual ridge, the bridge between them, timing both as $N$ and $D$ change, reading $\gvect{\alpha}$ | exists, [rain in Florida, and the sea in November](#kern-spaces) |
| 4.2 | Two ways to kernelise anything: swap the inputs, or the dot product | adverb | `FeatureKernel` (structure) | the kernel trick and its representer theorem, explicit features, one algorithm done both ways, what resists | exists, [the temperature of the sea, seen from space](#kern-routes) |

**What resists.** Methods that care about single columns, such as decision trees and the lasso, do not fit the second route.
They still run on features, but their splits and zeros then refer to the features and not to the original columns.

**The same two spaces elsewhere.** In data assimilation, solving for the model state or solving in observation space is the same identity: $\mat{B}\mat{H}^\top (\mat{H}\mat{B}\mat{H}^\top + \mat{R})^{-1} = (\mat{B}^{-1} + \mat{H}^\top \mat{R}^{-1} \mat{H})^{-1} \mat{H}^\top \mat{R}^{-1}$.
When there are too many samples for the dual, [17.3](#kern-ch17) builds a few features and goes back to the primal.

(kern-ch5)=
### 5 · Predict

**Level 2 · verb.** Predict, as a weighted sum of the training targets.

**ELI5.**
Ships have measured algae in a few hundred places, and the satellite has seen the colour of the water everywhere.
You want a number for every pixel.
A straight line gets the middle right and the extremes wrong, so you let nearby examples, near in colour, decide instead.
Sometimes you want a label and not a number: cloud or clear, algae or mud.
And sometimes you want two things at once, algae and temperature, and wonder whether guessing them together is any better than guessing them apart.

**What it is.**
Four linear predictors become kernel ones, and two notebooks go further, to attention and to several outputs.
Kernel ridge is the plain dual solve.
A Gaussian process has the same mean, and adds a variance and a score for choosing the kernel.
A classifier replaces the squared error by one that only cares which side of the line a point is on.
A smoother skips the solve and averages the targets.
An attention head is the same smoother on learned inputs, so a transformer is closer to kernel methods than it looks.
The last notebook predicts several outputs and asks when that pays.

**The essence.** Every kernel predictor is a weighted sum of the training targets, and the methods differ in how they find the weights.

**Objectives.** By the end of the chapter you can:
- fit kernel ridge regression and read its two dials, the lengthscale and the ridge;
- say what a Gaussian process adds to it, and when you need that;
- turn regression into classification by changing the loss;
- explain an attention head as a kernel smoother, and say what dropping the solve loses;
- predict from the layout of the data whether outputs should be modelled together.

**Key equations**
- Kernel ridge: $f(\vect{x}_*) = \vect{k}_*^\top (\mat{K} + \lambda N \mat{I})^{-1} \vect{y}$
- Gaussian process: the same mean with $\sigma_\varepsilon^2 = \lambda N$, and the variance $k(\vect{x}_*, \vect{x}_*) - \vect{k}_*^\top (\mat{K} + \sigma_\varepsilon^2 \mat{I})^{-1} \vect{k}_*$
- Classifier, with labels $y_n = \pm 1$: $\min_{\gvect{\alpha}} \sum_n \max(0, 1 - y_n f(\vect{x}_n))^2 + \lambda N \gvect{\alpha}^\top \mat{K} \gvect{\alpha}$
- Smoother (Nadaraya–Watson): $f(\vect{x}_*) = \frac{\sum_n k(\vect{x}_*, \vect{x}_n) y_n}{\sum_n k(\vect{x}_*, \vect{x}_n)}$
- Attention: the same average with the kernel $\exp(\vect{q}_*^\top \vect{r}_n / \sqrt{D_q})$, whose normalised weights are a softmax; the query $\vect{q}_*$ and the key $\vect{r}_n$ are learned maps of the inputs, of length $D_q$
- The link to the RBF: $\exp(-\frac{1}{2} {\Vert \vect{q} - \vect{r} \Vert}^2) = \exp(\vect{q}^\top \vect{r}) \exp(-\frac{1}{2} {\Vert \vect{q} \Vert}^2) \exp(-\frac{1}{2} {\Vert \vect{r} \Vert}^2)$, so the two give the same weights when every key has the same length
- Several outputs: $(\mat{B} \otimes \mat{K} + \lambda N \mat{I}) \gvect{\alpha} = \mathrm{vec}(\mat{Y})$, with the columns of $\mat{Y}$ the outputs

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 5.1 | Linear regression → kernel ridge | noun phrase | `KRR` (model) | the dual solve, lengthscale against ridge, leave-one-out error from one solve, extrapolation falling back to the mean | exists, [two dials on a thousand pixels](#kern-dials) |
| 5.2 | Bayesian linear regression → Gaussian process | noun phrase | `KRR` (model) | one mean under two names, error bars, the evidence, where to go next | exists, [error bars for a satellite](#kern-bars) |
| 5.3 ⚒ | Linear classifier → kernel classifier | noun phrase | — | least squares on labels, the squared hinge, support vectors, one class against the rest | exists, [sea, low cloud or high cloud](#kern-sky); the estimator is still to be built ([kernellib#275](https://github.com/jejjohnson/kernellib/issues/275)) |
| 5.4 | Local average → kernel smoothing | noun phrase | — | averaging against solving, edges and clusters, the bandwidth, a local line in place of a local average | exists, [a map from the buoys of one hour](#kern-smooth) |
| 5.5 | Kernel smoothing → attention | noun phrase | — | softmax as a normalised kernel, learned queries and keys, several heads as several lengthscales, why the kernel need not be valid, efficient attention as an approximate kernel | exists, [slow waves in the Pacific](#kern-attention), and a guide, [kernels to attention](../guide/kernels_to_attention.md) |
| 5.6 | One output → many: when does sharing help? | noun | `Product` (structure) | separate against shared fits, the same places against different places, noise that differs between outputs | exists, [expensive nitrate off California](#kern-share) |

**Where 5.2 leads.** The notebook ends with a table that sends each question to a chapter of the [Gaussian-process series](https://jejjohnson.github.io/pyrox/tutorials/).

| If your problem is… | Go to the GP series |
| --- | --- |
| a grid, a time series or a mesh | Part I, the four forms |
| too much data | Part II, chapters 8 to 10 |
| counts, classes or limits | Part II, chapter 11 |
| unknown lengthscales, inputs or noise | Part III |
| several outputs or layers | Part IV |

**Note on 5.5.** Queries and keys come from different maps, so the attention kernel is not symmetric and need not be valid in the sense of [3.1](#kern-ch3).
A smoother doesn't mind, because it never solves with the matrix.
What it loses is what the solve gave: crowded samples are no longer counted as one, and there is no error bar.
The ways to make attention cheaper are the approximations of [chapter 17](#kern-ch17) under other names.

| Simplify the kernel by | The attention version |
| --- | --- |
| random features ([17.3](#kern-ch17)) | [Performer](https://arxiv.org/abs/2009.14794) |
| landmarks ([17.5](#kern-ch17)) | [Nyströmformer](https://arxiv.org/abs/2102.03902) |
| zeros beyond a distance ([17.1](#kern-ch17)) | window attention |

**Note on 5.6.** With no noise and every output seen at the same places, sharing one pattern changes nothing: the joint prediction equals the separate ones.
It helps when one output fills in what the other is missing, because it was measured elsewhere, more often or more precisely.

(kern-ch6)=
### 6 · Find the structure

**Level 2 · verb.** Decompose the matrix, and read the structure off its leading eigenvectors.

**ELI5.**
A satellite records the sea in two hundred colours, and nobody can look at two hundred maps.
Most of them say nearly the same thing, so you look for the few patterns behind them.
If the patterns are straight, an old method finds them.
But as algae grow, the colour moves along a bend, and a straight ruler needs three directions to describe what is really one.
You want a ruler that bends with the data, and a way to turn its reading back into a colour.

**What it is.**
Principal components, canonical correlations and manifold learning are all eigenvalue problems, so kernelising them means decomposing a different matrix.
Kernel PCA decomposes the centred kernel matrix, and a learned pre-image takes a component back to the input space.
Kernel CCA decomposes two kernel matrices together, to find what two data sets share.
Laplacian eigenmaps build the matrix from a graph of neighbours, and turn out to be kernel PCA with a kernel that the data supply.

**The essence.** Decompose a matrix of similarities and its leading eigenvectors are the directions in which the data really vary.

**Objectives.** By the end of the chapter you can:
- run kernel PCA, centre a kernel matrix correctly, and place new samples in the same coordinates;
- return from components to the input space, and use that to remove noise;
- find the shared modes of two fields, and say why that needs a penalty;
- explain an eigenmap as kernel PCA with a kernel made from a graph.

**Key equations**
- Centring: $\tilde{\mat{K}} = \mat{H} \mat{K} \mat{H}$ with $\mat{H} = \mat{I} - \frac{1}{N} \vect{1} \vect{1}^\top$
- Kernel PCA: $\tilde{\mat{K}} \vect{u}_j = \lambda_j \vect{u}_j$, with coordinates $\sqrt{\lambda_j} \vect{u}_j$ for the training samples
- Pre-image: a ridge regression from the components $\mat{Z}$ back to the inputs
- Kernel CCA: $\max_{\gvect{\alpha}, \gvect{\beta}} \gvect{\alpha}^\top \tilde{\mat{K}}_x \tilde{\mat{K}}_y \gvect{\beta}$ subject to $\gvect{\alpha}^\top (\tilde{\mat{K}}_x^2 + \epsilon \tilde{\mat{K}}_x) \gvect{\alpha} = 1$ and the same for $y$
- Laplacian eigenmap: $\mat{L} \vect{v} = \lambda \mat{D} \vect{v}$ with $\mat{L} = \mat{D} - \mat{W}$ the Laplacian of a neighbour graph, smallest nonzero $\lambda$ first
- As kernel PCA: with the constraint $\vect{v}^\top \vect{v} = 1$ in place of $\vect{v}^\top \mat{D} \vect{v} = 1$, the eigenmap uses the eigenvectors of the kernel $\mat{L}^+$, the pseudo-inverse of the Laplacian

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 6.1 | PCA → kernel PCA, and the way back | noun phrase | `KernelPCA` (model) | centring, components, new samples, pre-images and denoising, choosing the number of components | exists, [a warm layer that moves](#kern-bend), [kernel PCA and eigenmaps](graph_embeddings.ipynb), [pre-images](dependence_penalties.ipynb) |
| 6.2 ⚒ | CCA → kernel CCA: what do two fields share? | noun phrase | — | shared modes of two data sets, why perfect correlation is a warning, the penalty, linear CCA as the special case | exists, [the sea and the rain over the Pacific](#kern-pair) |
| 6.3 | Manifold learning: kernel PCA with a kernel built from neighbours | noun phrase | `LaplacianEigenmaps` (model) | a neighbour graph, eigenmaps, locality-preserving projections for new samples, the graph as a kernel | exists, [sea level maps without dates](#kern-order), [kernel PCA and eigenmaps](graph_embeddings.ipynb) |

**Note on 6.1.** Kernel entropy components, which pick directions by how much they say about the density and not by their variance, join as a section once [kernellib#274](https://github.com/jejjohnson/kernellib/issues/274) is done.

**Note on 6.3.** This notebook keeps to one idea.
Isomap, locally linear embedding and diffusion maps live in manipy, and comparing embeddings belongs there.

(kern-ch7)=
### 7 · Groups and anomalies

**Level 2 · verb.** Group samples, and flag the ones that fit no group.

**ELI5.**
Nobody has labelled the satellite picture, and you still want to split the water into a few types.
The usual trick puts a pin in the middle of each group, but some groups are long and curved and have no useful middle.
So you drop the pins and ask each patch of water which group it resembles most.
The same question finds the odd one out: a patch that resembles none of them.
It may be a spill, a ship or a broken sensor, and somebody should look at it.
With two pictures, one from spring and one from autumn, everything has changed, so you look for the patch that changed differently from all the others.

**What it is.**
All three notebooks work without labels.
k-means needs only distances to a group's mean, and those can be written with the kernel matrix alone, even when the mean itself cannot be written down.
Spectral clustering is a relaxed version of the same problem, which links it to the eigenmaps of chapter 6.
Anomaly detection is done with a one-class model, which draws a boundary around the data and so needs only examples of what is normal.
Anomalous change detection takes two images of the same place and looks for pixels whose pair of values is unusual, even when each value alone is ordinary.
The season, the light and the sensor change every pixel, and the method learns that shared change so that it can ignore it.

**The essence.** A group's centre can live in a space you never visit, because the distance to it needs only similarities.

**Objectives.** By the end of the chapter you can:
- cluster curved groups with kernel k-means, and choose the kernel for it;
- explain spectral clustering as its relaxation;
- fit a boundary around normal data and set the share of samples allowed outside;
- compare a boundary with a low density as two definitions of "unusual";
- separate an unusual change from a change that the whole scene went through.

**Key equations**
- Distance to a group's mean: ${\Vert \gvect{\phi}(\vect{x}) - \vect{m}_c \Vert}^2 = k(\vect{x}, \vect{x}) - \frac{2}{N_c} \sum_{n \in c} k(\vect{x}, \vect{x}_n) + \frac{1}{N_c^2} \sum_{n, m \in c} k(\vect{x}_n, \vect{x}_m)$
- Spectral relaxation: $\max_{\mat{Z}} \mathrm{tr}(\mat{Z}^\top \mat{K} \mat{Z})$ subject to $\mat{Z}^\top \mat{Z} = \mat{I}$, solved by the leading eigenvectors
- One-class: $\min_{\gvect{\alpha}} \frac{1}{2} \gvect{\alpha}^\top \mat{K} \gvect{\alpha}$ subject to $0 \le \alpha_n \le \frac{1}{\nu N}$ and $\sum_n \alpha_n = 1$, where $\nu$ bounds the share of samples left outside
- How poorly the data explain a sample: $\xi(\vect{x}) = k(\vect{x}, \vect{x}) - \vect{k}_{\vect{x}}^\top (\mat{K} + \lambda N \mat{I})^{-1} \vect{k}_{\vect{x}}$, with $\vect{k}_{\vect{x}}$ holding $k(\vect{x}_n, \vect{x})$; it is also the variance of a Gaussian process
- Anomalous change, for a pixel with values $\vect{x}$ before and $\vect{y}$ after: $a(\vect{x}, \vect{y}) = \xi(\vect{x}, \vect{y}) - \xi(\vect{x}) - \xi(\vect{y})$, where the pair uses the product kernel $k(\vect{x}, \vect{x}') k(\vect{y}, \vect{y}')$

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 7.1 ⚒ | k-means → kernel k-means and spectral clustering | verb | — | distances to a mean that is never formed, restarts, the relaxation, choosing the number of groups | exists, [water samples from three seas](#kern-groups); the estimators are still to be built ([manipy#45](https://github.com/jejjohnson/manipy/issues/45) for spectral clustering) |
| 7.2 ⚒ | A boundary → anomaly detection: what looks unusual? | verb | — | a one-class boundary from normal samples only, the share allowed outside, boundary against density | exists, [salinities from broken sensors](#kern-salt); the estimator is still to be built |
| 7.3 | A difference → anomalous change detection: which change is unusual? | verb | `KRR` (model) | change everywhere against change in one place, ordinary values in an unusual pair, scoring the pair against predicting one image from the other, planted changes as the truth, real pairs against shuffled ones | exists, [new lava on La Palma](#kern-change) |

**Note on the words.** The three kinds of detection ask different questions.

| | What is unusual | Where it is taught |
| --- | --- | --- |
| Anomaly detection | one sample, against the rest | [7.2](#kern-salt) |
| Anomalous change detection | one pair, before and after, against the other pairs | [7.3](#kern-change) |
| Change detection | a whole sample after, against a whole sample before | [10.2](#kern-ch10), and on a climate record in [19.1](#kern-ch19) |

**Note on 7.3.** There is a simpler route with the tools of [5.1](#kern-ch5): predict the second image from the first with kernel ridge, and mark the pixels where the prediction is far off.
The notebook runs both, because the prediction depends on which image comes first and the score on pairs does not.

**Reading.** 7.3 follows [A family of kernel anomaly change detectors](https://doi.org/10.1109/WHISPERS.2014.8077648) (Longbotham and Camps-Valls, 2014) and [Kernel anomalous change detection for remote sensing imagery](https://doi.org/10.1109/TGRS.2019.2916212) (Padrón-Hidalgo et al., 2019).

(kern-ch8)=
### 8 · Dependence: measure it, remove it, seek it

**Level 2 · verb.** Measure dependence, then remove it or seek it.

**ELI5.**
A satellite measures the colour of the sea, and you turn the colour into a map of algae.
Then you notice that the map is too green when the sun is low, and too green again when the sun is high.
Ask for the correlation with the sun's angle and it says zero, because the link goes down and then up.
So first you need a number that notices any link, and not only a straight one.
Once you have that number you can use it as a dial while you fit.
Turn it one way and the map has to forget the sun; turn it the other way and it has to hold on to the thing you care about.

**What it is.**
Correlation asks whether two variables move together along a line.
Written for many variables at once it needs only two sets of dot products, so it can be kernelised like everything else in this part, and the result is the Hilbert–Schmidt independence criterion (HSIC).
The chapter measures dependence first and then puts the measure into an objective, as a penalty with a dial.
It does so for three kinds of model: a regression, where the answer keeps its closed form; a representation, where changing one sign turns "forget this" into "look for this"; and any model that can be trained, where only gradient descent will do.

**The essence.** Dependence is something you can measure, so it is something you can forbid or ask for.

**Objectives.** By the end of the chapter you can:
- find a relation that correlation misses, and explain HSIC as correlation with the dot products swapped;
- add a dependence penalty to kernel ridge and trace the trade-off between accuracy and dependence;
- hide a nuisance from a representation, or steer the representation towards a target;
- train a network with the same penalty, and say when the closed form is not enough;
- say what a measured dependence of zero does not promise.

**Key equations**
- Correlation's numerator, for many variables: ${\Vert \frac{1}{N} \mat{X}^\top \mat{H} \mat{Y} \Vert}_F^2 = \frac{1}{N^2} \mathrm{tr}(\mat{X} \mat{X}^\top \mat{H} \mat{Y} \mat{Y}^\top \mat{H})$ with $\mat{H} = \mat{I} - \frac{1}{N} \vect{1} \vect{1}^\top$
- Swap both dot products: $\mathrm{HSIC}(x, y) = \frac{1}{N^2} \mathrm{tr}(\mat{K}_x \mat{H} \mat{K}_y \mat{H})$
- Between predictions $\vect{f}$ and a variable $s$ to forget, with a linear kernel on the predictions: $\mathrm{HSIC}(f, s) = \vect{f}^\top \mat{M} \vect{f}$ with $\mat{M} = \frac{1}{N^2} \mat{H} \mat{K}_s \mat{H}$
- Kernel ridge that forgets: $\min_{\gvect{\alpha}} \frac{1}{N} {\Vert \vect{y} - \mat{K} \gvect{\alpha} \Vert}^2 + \lambda \gvect{\alpha}^\top \mat{K} \gvect{\alpha} + \mu \gvect{\alpha}^\top \mat{K} \mat{M} \mat{K} \gvect{\alpha}$
- Its closed form: $(\mat{K} + \lambda N \mat{I} + \mu N \mat{M} \mat{K}) \gvect{\alpha} = \vect{y}$, which is kernel ridge at $\mu = 0$
- Steered kernel PCA, for a second variable $t$: $\max_{\mat{A}} \mathrm{tr}(\mat{A}^\top \tilde{\mat{K}} (\frac{1}{N} \mat{I} + \frac{\gamma}{N^2} \mat{H} \mat{K}_t \mat{H}) \tilde{\mat{K}} \mat{A})$ subject to $\mat{A}^\top \tilde{\mat{K}} \mat{A} = \mat{I}$, which seeks $t$ for $\gamma > 0$ and hides it for $\gamma < 0$
- Any model: $\min_{\gvect{\theta}} \frac{1}{N} \sum_n \ell(f_{\gvect{\theta}}(\vect{x}_n), y_n) + \mu \mathrm{CKA}(f_{\gvect{\theta}}(\mat{X}), \vect{s})$, where CKA is HSIC scaled to lie between 0 and 1

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 8.1 | Correlation → HSIC: are two variables related? | verb | `hsic` (primitive) | dependence without correlation, centring, which kernel sees what, distance correlation as a special case | exists, [the edge of the track](#kern-link), and [similarity measures](similarity_measures.ipynb) |
| 8.2 | Remove it from a regression: one more term in the solve | verb | `KRR` (model) | the curve of accuracy against dependence, choosing $\mu$ on held-out data, averages made equal and spreads left alone | exists, [forget the angle](#kern-forget), and [dependence penalties](dependence_penalties.ipynb) |
| 8.3 | Remove it from a representation, or seek it: steered kernel PCA | verb | `KernelPCA` (model) | one eigenproblem and the sign of one number, supervised maps, what a classifier can still recover | exists, [steer the components](#kern-steer), and [dependence penalties](dependence_penalties.ipynb) |
| 8.4 | Remove it from any model: the penalty inside a training loop | verb | `cka` (primitive) | HSIC against CKA as a penalty, the two losses competing, batches and their bias | exists, [a network that must not know](#kern-train), and [dependence penalties](dependence_penalties.ipynb) |

**Note on 8.1.** Kernel CCA ([6.2](#kern-ch6)) also looks for dependence, and answers a different question.
CCA returns the pair of patterns that two fields share most, and HSIC adds up all that they share into one number.
Whether that number is larger than chance would give is a test, and [10.4](#kern-ch10) says how far to trust it.

**Note on 8.2.** The closed form exists because the kernel on the predictions is linear, and a linear kernel sees only averages.
However large $\mu$ is, the predictions end with the same average at every value of $s$ and can keep different spreads, so the averages are equal and the two are not independent.
Full independence needs a curved kernel on the predictions, which has no closed form; that is why [8.4](#kern-train) trains by gradient descent, the family that [chapter 18](#kern-ch18) explains.

Fairness is this chapter applied to people: the variable to forget is a protected one, such as gender, and [chapter 22](#kern-ch22) works it through on real data.

(kern-ch9)=
### 9 · Don't know the kernel? Learn it

**Level 2 · verb.** Learn the kernel from data, one unknown at a time.

**ELI5.**
So far you chose what "alike" means, and sometimes you don't know.
The algae come and go in cycles, but how many, and how long is each?
Two patches of water may look different and behave the same, and nobody can tell you the rule.
So you hold back some measurements, try many definitions of "alike", and keep the one that guesses the hidden ones best.
With enough freedom you can even let a neural network invent the definition, and with enough freedom it will also fool you.

**What it is.**
The chapter learns a kernel from data, with more freedom each time.
First you know the family and not its lengths, and a gradient through the whole fit finds them.
Then the frequencies are unknown, and a spectral mixture finds them.
Then the inputs are wrong, and a network learns better ones in front of an ordinary kernel.
The last notebook turns the question round: an infinitely wide network is a kernel, but a fixed one, chosen by its architecture and not by the data.
Everything here is learned from held-out error or alignment; learning by the evidence belongs to the [Gaussian-process series](https://jejjohnson.github.io/pyrox/tutorials/), in 5.2 and 12.2.

**The essence.** A kernel can be fitted like any other parameter, and the more of it you fit the more you need held-out data.

**Objectives.** By the end of the chapter you can:
- fit the lengths and the ridge of a kernel by the gradient of a held-out error, and try many starts at once;
- start a spectral mixture from a periodogram and extrapolate with it;
- train a network inside a kernel and see when it overfits;
- compute the tangent kernel of a network, and say what a real network does that it can't.

| | What it is | Does the kernel change during training? |
| --- | --- | --- |
| Learned lengths | one family, with its dials fitted | yes, within the family |
| Spectral mixture | frequencies and weights that you fit | yes |
| Deep kernel | a network feeding an ordinary kernel | yes |
| Arc-cosine | an infinitely wide random network, training the last layer only | no, it is fixed |
| Neural tangent kernel (NTK) | an infinitely wide network, training every layer | no, it stays where it started |

**Key equations**
- Leave-one-out error from one solve: $y_n - f_{-n}(\vect{x}_n) = \frac{\alpha_n}{[\mat{A}^{-1}]_{nn}}$ with $\mat{A} = \mat{K} + \lambda N \mat{I}$ and $\gvect{\alpha} = \mat{A}^{-1} \vect{y}$, for a ridge $\lambda N$ held fixed
- Gradient through a solve: $\partial \gvect{\alpha} = -\mat{A}^{-1} (\partial \mat{K}) \gvect{\alpha}$ for a change in the kernel, so each gradient reuses the factorisation of the fit
- Spectral mixture, 1-D: $k(\tau) = \sum_q w_q \exp(-\frac{1}{2} v_q \tau^2) \cos(\mu_q \tau)$, fitted over $w_q$, $\mu_q$ and $v_q$
- Deep kernel: $k_{\gvect{\theta}}(\vect{x}, \vect{x}') = k(g_{\gvect{\theta}}(\vect{x}), g_{\gvect{\theta}}(\vect{x}'))$ with $g_{\gvect{\theta}}$ a network
- Arc-cosine, for ReLU features: $k_1(\vect{x}, \vect{x}') = \frac{1}{\pi} \Vert \vect{x} \Vert \Vert \vect{x}' \Vert (\sin\theta + (\pi - \theta) \cos\theta)$ with $\theta$ the angle between the inputs
- Tangent kernel of any network: $\Theta(\vect{x}, \vect{x}') = \nabla_{\gvect{\theta}} f(\vect{x})^\top \nabla_{\gvect{\theta}} f(\vect{x}')$, so its features are the network's gradients
- A wide network trained to convergence on squared error: $f(\vect{x}_*) \approx f_0(\vect{x}_*) + \Theta(\vect{x}_*, \mat{X}) \Theta(\mat{X}, \mat{X})^{-1} (\vect{y} - f_0(\mat{X}))$

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 9.1 | Don't know the lengths? Learn them: gradients through a fit | noun | `KRR` (model) | a held-out error as a function of the dials, gradients through the solve, one length per input, many starts at once, rules of thumb as the first guess | exists, [how far the equator reaches](#kern-lengths) |
| 9.2 | Don't know the frequencies? Learn them: spectral mixtures | noun | `Cosine` (structure) | starting values from a periodogram, weights over several kernels as the warm-up, extrapolating a cycle, many local optima | exists, [the tide without the moon](#kern-tides) |
| 9.3 | Don't know the inputs? Learn them: a network inside the kernel | noun | `Warped` (structure) | learned features, held-out error against training error, how far distances get distorted | exists, [the depth of a reef](#kern-reef) |
| 9.4 ⚒ | Is a network already a kernel? Arc-cosine and the NTK | noun | `FeatureKernel` (structure) | random ReLU features and their limit, gradients as features, the kernel's drift during training against width | exists, [the kernel inside a network](#kern-wide); the closed forms are written out on the page and still to be built |

**Note on 9.4.** The tangent kernel follows from [4.1](#kern-ch4): its features are gradients with respect to every weight, and there are far more weights than samples, so the solve happens in sample space.
`FeatureKernel` already builds it for a network of finite width; only the closed forms for infinite width are missing.

(kern-part-3)=
## Part III · Compare and explain

*What does the data say?*

**What it is.**
Not every question is a prediction.
Sometimes you ask whether two records come from the same climate, whether two models see the world alike, or which measurement is responsible for an answer.
These questions use the other two verbs: averaging a kernel compares whole distributions, and differentiating one shows what a result is sensitive to.

**The essence.** Average a kernel to compare, and differentiate it to explain.

**Objectives.** By the end of the part you can:
- estimate a density, and test whether two samples differ without assuming a shape for either;
- report a p-value together with the power of the test behind it;
- treat a whole distribution as one data point;
- say which input, and which sample, a kernel result depends on.

| Question | What you average | Notebook |
| --- | --- | --- |
| Where is the data? | the kernel between a place and every sample | [10.1](#kern-ch10) |
| Are two samples the same? | within each sample, against between them | [10.2](#kern-ch10) |
| Are two variables related? | the product of two centred kernels | [8.1](#kern-ch8) |
| How alike are two models? | the same product, scaled to lie between 0 and 1 | [10.5](#kern-ch10) |

(kern-ch10)=
### 10 · Average

**Level 2 · verb.** Average the kernel, to compare one sample with another.

**ELI5.**
You have daily rainfall from the 1960s and from the last ten years, and someone asks whether the climate has changed.
The averages are almost equal, so you could say no.
But the recent years have more dry days and more downpours, and the average hides both.
So you compare everything with everything: are days from the same period more alike than days from different periods?
If they are, something changed, even if you can't yet name it.
And to be sure it isn't luck, you shuffle the labels many times and check how often chance does as well.

**What it is.**
Averaging a kernel over a sample describes the whole distribution and not only its mean.
Do it at one place and you have a density; compare two samples and you have the maximum mean discrepancy (MMD); do it for pairs of variables and you have HSIC, from [chapter 8](#kern-ch8).
The energy distance, an older statistic, is the MMD with a particular kernel.
The chapter covers each question, then what makes an answer trustworthy, and extends the idea to inputs that are distributions themselves.

**The essence.** Compare two things by asking whether they are more alike within than between.

**Objectives.** By the end of the chapter you can:
- estimate a density and choose its bandwidth;
- run a two-sample test, and say what a rejection means;
- choose the number of permutations and judge the power of a test before trusting a "no";
- build a kernel between distributions and spot one that isn't valid;
- compare models by how they arrange the samples, whatever their units.

**Key equations**
- Density: $\hat{p}(\vect{x}) = \frac{1}{c N} \sum_n k(\vect{x}, \vect{x}_n)$ with $c = \int k(\vect{x}, \vect{0}) \mathrm{d}\vect{x}$
- Two samples: $\mathrm{MMD}^2(P, Q) = \mathbb{E} k(\vect{x}, \vect{x}') - 2 \mathbb{E} k(\vect{x}, \vect{y}) + \mathbb{E} k(\vect{y}, \vect{y}')$ with $\vect{x}, \vect{x}' \sim P$ and $\vect{y}, \vect{y}' \sim Q$
- Energy distance: twice $\mathrm{MMD}^2$ with the distance kernel
- Two models, with HSIC as in [8.1](#kern-ch8): $\mathrm{CKA} = \frac{\mathrm{HSIC}(x, y)}{\sqrt{\mathrm{HSIC}(x, x) \mathrm{HSIC}(y, y)}}$, the squared distance correlation when the kernel is the distance kernel
- Permutation p-value: $p = \frac{1 + \#\{b : T_b \ge T\}}{1 + B}$ for $B$ shuffles
- Between distributions: $K(P, Q) = \mathbb{E} k(\vect{x}, \vect{y})$, and its curved version $\exp(-\mathrm{MMD}^2(P, Q) / 2\tau^2)$

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 10.1 | Where is the data? Density and bandwidth | verb | `KernelDensity` (model) | a bump on every sample, too wide against too narrow, choosing the bandwidth, why high dimensions hurt | new, on `KernelDensity` |
| 10.2 | Are two samples the same? MMD and energy distance | verb | `mmd_squared` (primitive) | within against between, what a kernel can and can't see, the energy distance, before against after as change detection | exists, [similarity measures](similarity_measures.ipynb), [kernel approximations](kernel_approximations.ipynb) |
| 10.3 ⚒ | When each data point is a whole distribution | noun | `mmd_squared` (primitive) | histograms, ensembles and pixels in a footprint as inputs, regression on distributions, a Wasserstein trap | new, on `mmd_squared` |
| 10.4 | Can you trust the p-value? Permutations, power, sample size | verb | `permutation_test` (primitive) | two samples and two variables, false alarms at the right rate, power against sample size and bandwidth, samples that are not independent | new, on `permutation_test` ([kernellib#86](https://github.com/jejjohnson/kernellib/issues/86)) |
| 10.5 | How alike are two models? CKA and Taylor diagrams | verb | `cka` (primitive) | comparing layers of a network, invariances, bias in small samples, a score added up over batches, a Taylor diagram with kernels | exists, [representation similarity](representation_similarity.ipynb), [similarity measures](similarity_measures.ipynb) |

**Note on 10.3.** There are several ways to compare two distributions $P$ and $Q$, and not all of them give a kernel.

| Compare by | Kernel |
| --- | --- |
| averaging $k(\vect{x}, \vect{y})$ over all pairs | the mean-embedding kernel |
| putting the MMD inside an RBF | a curved version of the same |
| the overlap of the two densities | probability product, Bhattacharyya |
| how each would change a fitted model | the Fisher kernel |
| the cost of moving one onto the other | Wasserstein, in one dimension or sliced |

An RBF of the Wasserstein distance is valid in one dimension and not in general, so in more dimensions it is applied to many one-dimensional projections.
When every input is a Gaussian this meets GPs at uncertain inputs, which are 14.1 of the [Gaussian-process series](https://jejjohnson.github.io/pyrox/tutorials/).

**Note on 10.4.** Days that follow one another are alike, so shuffling them one by one makes a test far too confident.
The notebook shuffles blocks of days and shows the difference.

(kern-ch11)=
### 11 · Differentiate

**Level 2 · verb.** Differentiate a kernel result, to explain it.

**ELI5.**
Your model says it will be a bad year for wheat, and the farmer asks why.
"The computer says so" is not an answer.
So you nudge the rain a little and see whether the prediction moves, then the temperature, then the date of sowing.
What moves the answer is what matters.
You can nudge the data too: take one year out of place and see whether your whole conclusion rested on it.

**What it is.**
A kernel is a smooth formula, so everything built from it can be differentiated exactly.
The chapter does this at three levels.
Differentiating the kernel gives the covariance between values and slopes, so a model can learn from both.
Differentiating a fit gives its gradient and curvature, and from them a map of which input matters where.
Differentiating a statistic such as HSIC shows which samples drive it, and following that gradient moves the samples until the dependence is gone.

**The essence.** Every kernel result is a smooth function of its inputs, so ask for its slope before you ask for an explanation.

**Objectives.** By the end of the chapter you can:
- fit a function to values and slopes together;
- compute gradients, curvature, divergence and curl of a fit without finite differences;
- rank inputs by sensitivity, and say why a sensitivity is not a cause;
- find the samples behind a large statistic, and move them.

**Key equations**
- Between a slope and a value: $\mathrm{cov}(\partial_i f(\vect{x}), f(\vect{x}')) = \frac{\partial k(\vect{x}, \vect{x}')}{\partial x_i}$, and between two slopes $\frac{\partial^2 k(\vect{x}, \vect{x}')}{\partial x_i \partial x_j'}$
- Gradient of a fit: $\nabla f(\vect{x}) = \sum_n \alpha_n \nabla_{\vect{x}} k(\vect{x}, \vect{x}_n)$
- Sensitivity of input $j$: $\hat{s}_j = \frac{1}{N} \sum_n (\partial_j f(\vect{x}_n))^2$
- Influence of sample $n$ on a statistic: $\nabla_{\vect{x}_n} \mathrm{HSIC}(\mat{X}, \mat{Y})$
- Towards the density's peaks: $\vect{x} \leftarrow \vect{x} + \eta \nabla \log \hat{p}(\vect{x})$

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 11.1 | The kernel: learning from values and slopes | noun | `DerivativeIndexed` (structure) | a joint kernel for a function and its derivatives, how many slopes replace how many values | exists, [kernels and JAX](kernels_and_jax.ipynb) |
| 11.2 | The fit: gradients, curvature, which input matters | noun | `gradient` (primitive) | gradient, Hessian and Laplacian of a fit, sensitivity per input and per sample, sensitivities on correlated inputs | exists in part, [kernels and JAX](kernels_and_jax.ipynb) + new, on `gradient`, `hessian`, `sensitivity` |
| 11.3 | The statistic: which points drive it, and moving them | noun | `point_sensitivity` (primitive) | gradients of HSIC, moving samples towards or away from dependence, climbing a density | exists in part, [kernels and JAX](kernels_and_jax.ipynb) + new, on `point_sensitivity`, `KernelDensity` |

**Reading.** The chapter follows [Kernel methods and their derivatives](https://doi.org/10.1371/journal.pone.0235885) (Johnson et al., 2020).
Principal curves, which follow the ridges of a density, belong to manipy ([manipy#21](https://github.com/jejjohnson/manipy/issues/21)).

(kern-part-4)=
## Part IV · Kernels for the Earth

*Where does your data live?*

**What it is.**
A plain kernel assumes that the inputs are points in a flat space and that a distance is all that matters.
Data on the Earth break that in several ways: scales change from place to place, the globe is round, rivers branch, coastlines get in the way and a current has a direction.
Each chapter takes one of these and gives the kernels that respect it.

**The essence.** Let the kernel know the shape of the place your data come from, because a distance alone is not enough.

**Objectives.** By the end of the part you can:
- read a kernel off the data with a variogram;
- choose a valid kernel for a globe, a network, a surface, a river or a flow;
- recognise when the obvious distance gives an invalid kernel;
- say which of these kernels comes from a Laplacian and which from a construction of its own.

| Where the data live | What goes wrong with plain distance | The way out |
| --- | --- | --- |
| Uneven terrain | one lengthscale is wrong somewhere | a length that varies ([12.2](#kern-ch12)) |
| Space and time | one lag hides the other, and fields move | non-separable and moving kernels ([12.3](#kern-ch12)) |
| A globe | great-circle distance breaks most kernels | go through 3-D, or use harmonics ([chapter 13](#kern-ch13)) |
| A network | straight lines cross where no road goes | a graph's Laplacian ([14.2](#kern-ch14)) |
| A coastline or a surface | near on the map, far by sea | a mesh's Laplacian ([14.4](#kern-ch14)) |
| A river | water flows one way | a moving average along the stream ([14.5](#kern-ch14)) |
| A flow | two components tied by physics | a potential or a streamfunction ([15.1](#kern-ch15)) |

(kern-ch12)=
### 12 · Space and time

**Level 2 · noun.** The kernel over space and time.

**ELI5.**
A mining engineer has drilled forty holes and wants to know how much ore lies between them.
Before guessing anything, the engineer compares the holes in pairs: close ones agree, far ones don't, and somewhere the agreement runs out.
That single curve says how far each hole can be trusted.
Then the ground gets complicated.
The ore runs further along the valley than across it, the hills behave differently from the plain, and if you ask about rain instead of rock, the whole pattern moves with the wind.

**What it is.**
The chapter follows geostatistics, where kernels came into the Earth sciences under another name.
A variogram measures how fast neighbours stop agreeing, and a kernel is fitted to it.
Then come the cases where one fixed kernel fails: a length that depends on the place, space and time that can't be pulled apart, and fields carried by a flow.
The fourth notebook covers thin plates, which are not quite kernels and work once a trend is fitted with them.
The last one turns to a covariance that is estimated from a few samples and not chosen, where far-away places seem to agree by chance and a taper removes that.

**The essence.** Measure how agreement fades with distance, then let the kernel change where that answer changes.

**Objectives.** By the end of the chapter you can:
- compute an empirical variogram, fit a kernel and a nugget to it, and check it by direction;
- let a lengthscale vary over space and keep the kernel valid;
- tell a separable space–time kernel from one that isn't, and from a moving field;
- fit a smooth surface with no lengthscale at all, by adding a trend;
- clean a covariance estimated from a small ensemble, and choose how far to trust it.

**Key equations**
- Variogram: $\gamma(\vect{h}) = \frac{1}{2} \mathbb{E} (f(\vect{x} + \vect{h}) - f(\vect{x}))^2 = k(\vect{0}) - k(\vect{h})$ for a stationary kernel
- A length that varies (Gibbs, 1-D): $k(x, x') = \sigma^2 \sqrt{\frac{2 \ell(x) \ell(x')}{\ell(x)^2 + \ell(x')^2}} \exp(-\frac{(x - x')^2}{\ell(x)^2 + \ell(x')^2})$
- Separable: $k(\vect{h}, u) = k_s(\vect{h}) k_t(u)$ for a space lag $\vect{h}$ and a time lag $u$
- Not separable (Gneiting): $k(\vect{h}, u) = \frac{\sigma^2}{\psi(u)^\tau} \exp(-\frac{c {\Vert \vect{h} \Vert}^{2\gamma}}{\psi(u)^{\beta\gamma}})$ with $\psi(u) = a {\vert u \vert}^{2\alpha} + 1$, separable at $\beta = 0$
- Carried by a flow: $k(\vect{h}, u) = k_s(\vect{h} - \vect{v} u)$
- Thin plate in 2-D: $\phi(r) = r^2 \log r$, with a linear trend $\mat{P} \gvect{\beta}$ and the condition $\mat{P}^\top \gvect{\alpha} = \vect{0}$
- Tapered ensemble covariance: $\hat{\mat{K}} \circ \mat{T}$ with $\hat{\mat{K}} = \frac{1}{M - 1} \sum_{m=1}^M (\vect{f}_m - \bar{\vect{f}}) (\vect{f}_m - \bar{\vect{f}})^\top$ for $M$ members, whose chance correlations have a size near $1 / \sqrt{M}$

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 12.1 | Variograms: how fast do neighbours stop agreeing? | verb | `empirical_variogram` (primitive) | binning pairs, nugget, sill and range, the classic models, direction and the ellipse, from a variogram to a map (kriging) | exists, [kernels on the Earth](geo_kernels.ipynb) |
| 12.2 | When the scale changes from place to place: $\ell(x)$ | adjective | `Gibbs` (structure) | a length that depends on the input, a local ellipse, why the square root in front is needed | moves here, on `Gibbs`, `PaciorekSchervish` |
| 12.3 | Space and time together: non-separable, moving fields | adjective | `Gneiting` (structure) | separable against not, a plume carried by the wind, an uncertain velocity | moves here; exists in part, [kernels on the Earth](geo_kernels.ipynb), on `Gneiting`, `Advected`, `RandomAdvectionRBF` |
| 12.4 ⚒ | Thin plates: kernels that need a trend | noun | — | conditionally valid kernels, the trend and its condition, universal kriging | new ([kernellib#288](https://github.com/jejjohnson/kernellib/issues/288)) |
| 12.5 | Too few samples: tapering away agreement by chance | verb | `localization_matrix` (primitive) | chance correlations against ensemble size, why cutting at a distance fails and fading to zero works, a taper too short against too long, tapers on a globe | new, on `gaspari_cohn`, `localization_matrix`, `GreatCircleWendland` |

**Note on 12.1.** Geostatistics has its own catalogue of kernels, and the notebook fits several to one variogram: `Spherical` and `Cubic` reach exactly zero, `Stable` and `GeneralizedCauchy` set how rough the field is or how slowly agreement fades, and `HoleEffect` lets it go negative and come back.

**Note on 12.5.** A taper multiplies a covariance, entry by entry, by a function that falls smoothly to zero with distance.
There are three reasons to do it, and they belong to different chapters.

| Why you taper | What happens to the answer | Where |
| --- | --- | --- |
| far-apart places agree only by chance | it gets better, most of all for small ensembles | 12.5, and filterax inside an ensemble filter, where it is called localisation |
| zeros make the matrix cheap to solve | it gets a little worse | [17.1](#kern-ch17) |
| far-apart places are truly unrelated | nothing is lost, because that is the model | [12.1](#kern-ch12), with `Spherical` or `Cubic` |

The tapers that are put on a time series before its spectrum, such as a Hann window, share the name and act on the data and not on a covariance; they are in diagnostix.

(kern-ch13)=
### 13 · On the sphere

**Level 2 · noun.** The kernel on a globe.

**ELI5.**
On a flat map, the two sides of the Pacific are as far apart as places can be, and in reality they are neighbours.
So you measure along the curve of the Earth, the way an aeroplane flies, and put that distance in your usual formula.
It looks right, and it breaks: the formula was made for flat space, and on a ball it starts to contradict itself.
There are two honest ways out.
You can dig a straight tunnel through the Earth and use its length, or you can forget distance and describe the globe by its own waves.

**What it is.**
The first notebook shows the trap and the simple way round it.
Great-circle distance inside an RBF is not a valid kernel on the globe, while straight-line distance through the Earth works with any kernel, and a few families are proven valid for great-circle distance.
The second builds kernels from the sphere's own waves, the spherical harmonics, by choosing how much of each scale to allow.
The same idea, restricted to a region, gives a compact basis for a continent or an ocean.

**The essence.** On a globe, either go through the Earth or use its waves, and never put the great-circle distance in a kernel without checking.

**Objectives.** By the end of the chapter you can:
- show that a kernel is invalid on the sphere by finding a negative eigenvalue;
- choose between straight-line and great-circle families;
- build a kernel from a spectrum over spherical harmonics, and read its scale;
- describe a field over a region with few functions.

**Key equations**
- Straight line through the Earth: $d = 2R \sin(\theta / 2)$ for an angle $\theta$ between two places and radius $R$
- Any valid kernel of the angle on the sphere (Schoenberg): $k(\theta) = \sum_l a_l P_l(\cos\theta)$ with every $a_l \ge 0$
- From a spectrum: $a_l \propto (2l + 1) \Phi(\lambda_l)$ with $\lambda_l = l(l + 1) / R^2$
- Heat: $\Phi(\lambda) = \exp(-\frac{\ell^2}{2} \lambda)$, and Matérn: $\Phi(\lambda) = (\frac{2\nu}{\ell^2} + \lambda)^{-(\nu + 1)}$

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 13.1 | Distance on a globe, and the trap in it | noun | `Chordal` (structure) | the dateline and the poles, a negative eigenvalue, straight-line and great-circle families, a scale that depends on latitude | moves here; exists, [kernels on the Earth](geo_kernels.ipynb), with [the guide](../guide/geo.md), on `Chordal`, `LatitudeScaled`, `JunStein` |
| 13.2 | Kernels by their spectrum: harmonics, heat, Matérn, regions | noun | `SphereMatern` (structure) | from a spectrum to a kernel and back (Funk–Hecke), how many degrees are enough, functions concentrated on a region (Slepian) | exists in part, [kernels on the Earth](geo_kernels.ipynb) + new, on `SphereMatern`, `SphereHeat`, `funk_hecke_coefficients`, `SlepianFeatures` |

(kern-ch14)=
### 14 · Networks and surfaces

**Level 2 · noun.** The kernel on a graph, a mesh or a river.

**ELI5.**
Two harbours lie on either side of a narrow strip of land.
On the map they almost touch, and by boat they are a day apart.
If you want to guess the water temperature in one from the other, the map is wrong and the boat is right.
Roads, rivers and power lines have the same problem: what matters is the way you can travel.
So you draw the connections first, and let likeness spread along them, like heat through a wire.

**What it is.**
A graph or a mesh replaces distance by connection.
Its Laplacian says how much a value differs from its neighbours, and almost every kernel in the chapter is a function of that one matrix.
The chapter builds the graph, makes kernels from it, and uses them to spread a few labels over many unlabelled points.
Then it moves to triangulated surfaces, where the Laplacian comes from finite elements, and to rivers, where direction matters and the construction is a different one.

**The essence.** Draw who is connected to whom, and let one Laplacian turn the connections into a kernel.

**Objectives.** By the end of the chapter you can:
- build a neighbour graph and say how the choice changes the result;
- turn a Laplacian into a heat, Matérn or random-walk kernel;
- predict on a whole graph from a few labelled nodes;
- put a kernel on a domain with a coastline;
- model a river network so that only connected water is related.

**Key equations**
- Graph Laplacian: $\mat{L} = \mat{D} - \mat{W}$, so $\vect{f}^\top \mat{L} \vect{f} = \frac{1}{2} \sum_{i,j} W_{ij} (f_i - f_j)^2$
- One Laplacian, many kernels: $\mat{K} = \mat{U} \Phi(\gmat{\Lambda}) \mat{U}^\top$ with $\mat{L} = \mat{U} \gmat{\Lambda} \mat{U}^\top$
- Heat: $\Phi(\lambda) = e^{-\beta\lambda}$; Matérn: $\Phi(\lambda) = (\frac{2\nu}{\ell^2} + \lambda)^{-\nu}$; random walk: $\Phi(\lambda) = (a - \lambda)^p$ with $a$ at least the largest eigenvalue
- Spreading labels: $\min_{\gvect{\alpha}} \frac{1}{N_l} \sum_{n \in \mathrm{labelled}} (y_n - f(\vect{x}_n))^2 + \lambda \gvect{\alpha}^\top \mat{K} \gvect{\alpha} + \frac{\mu}{N^2} \vect{f}^\top \mat{L} \vect{f}$ with $N_l$ the number of labelled samples
- Mesh: $\mat{G} \gvect{\phi}_j = \lambda_j \mat{C} \gvect{\phi}_j$ with $\mat{G}$ the stiffness and $\mat{C}$ the mass matrix
- River, upstream construction: the covariance is zero between places that do not share flowing water

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 14.1 | Who is my neighbour? Building the graph | noun | `knn_graph` (setup) | nearest neighbours, radius, grid, Delaunay and Gabriel graphs, edge weights, connected pieces | exists, [graphs and spatial models](graphs_and_spatial.ipynb) |
| 14.2 | One Laplacian, many kernels: heat, Matérn, random walk | noun | `laplacian_eigpairs` (setup) | functions of one spectrum, what normalising the Laplacian does, keeping only the smooth eigenvectors | moves here; exists, [graphs and spatial models](graphs_and_spatial.ipynb) |
| 14.3 | A few labels, a whole map: spreading labels over a graph | verb | `laplacian_penalty` (setup) | Laplacian-regularised least squares, graph kernels for classification, how few labels are enough | exists, [LapRLS](dependence_penalties.ipynb), [graph kernels](graph_embeddings.ipynb) |
| 14.4 | Coastlines and surfaces: kernels on a mesh | noun | `MeshMatern` (structure) | finite elements in one page, a peninsula, interpolating from the corners | moves here; exists in part, [kernels on the Earth](geo_kernels.ipynb), on `MeshMatern` |
| 14.5 | Rivers: upstream, downstream | noun | `TailUp` (structure) | distance along the stream, flow-connected sites, the two constructions and their mixture | moves here, on `RootedTree`, `TailUp`, `TailDown` |

The same Laplacian read as a sparse precision, the `structure_matrix` of a Besag or ICAR model, belongs to 4.2 and 7.1 of the [Gaussian-process series](https://jejjohnson.github.io/pyrox/tutorials/).

(kern-ch15)=
### 15 · Currents and winds

**Level 2 · adjective.** Curl-free or divergence-free, in every draw and every fit.

**ELI5.**
A few buoys tell you which way the sea is moving, and you want arrows everywhere.
If you guess the eastward part and the northward part separately, your map will show water piling up in places where nothing piles up.
Water that flows into a spot has to flow out again.
So you don't guess the arrows; you guess one hidden hill-and-valley surface and let the water run along its contours.
Every map you draw that way obeys the rule, whatever the data say.

**What it is.**
A vector field built from one hidden scalar function inherits a law of physics.
Take the gradient and the field has no rotation; turn the gradient by a right angle and it has no divergence.
Because differentiation is linear, the hidden function's kernel gives the flow's kernel directly.
Adding the two kinds splits a measured flow into the two parts.

**The essence.** Put the kernel on the hidden potential, and the law holds exactly in every draw and every fit.

**Objectives.** By the end of the chapter you can:
- derive a flow kernel from a scalar one;
- fit a divergence-free field to a few arrows and check the divergence;
- split a flow into rotating and diverging parts, and say what the data can't decide;
- say why east and north components break down near the poles.

**Key equations**
- Curl-free: $\vect{u} = \nabla \chi$, with $\mathrm{cov}(u_i(\vect{x}), u_j(\vect{x}')) = \frac{\partial^2 k(\vect{x}, \vect{x}')}{\partial x_i \partial x_j'}$
- Divergence-free in 2-D: $\vect{u} = (-\partial_y \psi, \partial_x \psi)$, so $\nabla \cdot \vect{u} = 0$ for every $\psi$
- Splitting a flow (Helmholtz): $\mat{K} = \mat{K}_{\mathrm{curl\text{-}free}} + \mat{K}_{\mathrm{div\text{-}free}}$, and each part is predicted with its own term

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 15.1 ⚒ | Curl-free, divergence-free, and splitting a flow in two | adjective | `Helmholtz` (structure) | kernels from a potential and a streamfunction, checking the divergence of a fit, splitting a flow, winds on a globe | new, on `CurlFree`, `DivergenceFree`, `Helmholtz` |

**Note on 15.1.** Only the section on the globe carries the ⚒: these kernels are built for flat coordinates, and a flow on a sphere needs vectors that stay tangent to it.
Inferring currents together with sea-surface height, with error bars, is 15.3 of the [Gaussian-process series](https://jejjohnson.github.io/pyrox/tutorials/).

(kern-part-5)=
## Part V · Too much data

*What do you give up when the matrix won't fit?*

**What it is.**
A kernel matrix has a row and a column for every sample, so ten times the data needs a hundred times the memory.
There are three things you can give up.
You can give up nothing and pay in time, by never storing the matrix.
You can replace the kernel by a simpler one.
Or you can keep the kernel and stop the solve before it is exact.
The last chapter starts from the exact solve, so that you know what the steps are heading for.

**The essence.** Keep the kernel and pay in time, simplify the kernel and pay in accuracy, or stop early and pay a little of both.

**Objectives.** By the end of the part you can:
- multiply by a kernel matrix that would never fit in memory;
- choose between zeros, features and landmarks from the smoothness of the field and the number of samples;
- say what each method changed, and measure it;
- choose between one exact solve and many cheap steps, for any model in this series.

| Give up… | You change | How the error shows |
| --- | --- | --- |
| nothing | how products are computed | it doesn't, down to rounding or a set tolerance |
| the kernel | $k \to \tilde{k}$ | only by comparing with the true $k$ |
| the exact solution | when you stop | a residual, or the held-out error per pass |

What these choices do to a posterior and its error bars is Part II of the [Gaussian-process series](https://jejjohnson.github.io/pyrox/tutorials/).

(kern-ch16)=
### 16 · Same kernel, never stored

**Level 2 · adverb.** By products alone, with the same kernel and nothing stored.

**ELI5.**
A satellite sends a million measurements, and you want to compare each with all the others.
Writing down every comparison would fill about 8 terabytes.
But you only need the totals, one per measurement, so you work out a row, add it up, and throw it away.
It takes time and almost no space.
And for things that are very far away you can cheat: from across the country, a whole city is one dot.

**What it is.**
Most kernel methods need the matrix only to multiply it by a vector.
The first notebook computes such products in blocks, so memory stays small, and uses low precision for the bulk of the work and high precision where it counts.
The second replaces the sum over far-away points by a short summary of each group, which cuts the time too.
It is the only method in Part V that is fast and leaves the kernel as it was, to a tolerance that you set.

**The essence.** You need what the matrix does, not the matrix.

**Objectives.** By the end of the chapter you can:
- solve a kernel system through products alone;
- choose a block size, and know when low precision is safe;
- explain when distant points can be summarised, and when that stops paying.

**Key equations**
- A product without the matrix: $[\mat{K} \vect{v}]_n = \sum_m k(\vect{x}_n, \vect{x}_m) v_m$, a block of rows at a time, in $O(N^2)$ time and $O(N)$ memory
- Far away, in bulk: $k(\vect{x}, \vect{z}) \approx \sum_{a,b} T_a(\vect{x}) k(\vect{c}_a, \vect{c}_b') T_b(\vect{z})$ for two distant cells with interpolation points $\vect{c}_a$ and $\vect{c}_b'$

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 16.1 | Products in batches, at two precisions | adverb | `ImplicitKernelOperator` (structure) | implicit operators, block size, mixed precision, a solve by conjugate gradients | exists, [matrix-free GP regression](matrix_free_gp.ipynb) |
| 16.2 ⚒ | Far away, in bulk: fast multipole | adverb | — | near against far, a tree of cells, accuracy against the number of interpolation points, when it loses | new ([kernellib#290](https://github.com/jejjohnson/kernellib/issues/290), if the benchmark in [kernellib#287](https://github.com/jejjohnson/kernellib/issues/287) favours it) |

(kern-ch17)=
### 17 · A simpler kernel

**Level 2 · noun.** A simpler kernel, with the error it leaves behind.

**ELI5.**
A million measurements, and the exact sum would take all week.
So you simplify.
You can decide that places more than five hundred kilometres apart have nothing to do with each other, and skip them.
You can describe each place by a hundred numbers and compare only those.
You can cut the map into tiles that overlap a little, solve each one alone and blend the edges.
Or you can pick a thousand good places and let them speak for the rest.
Each is quick, and each is a slightly different question from the one you asked, so you check it against the real one on a small corner of the map.

**What it is.**
Four simplifications, and then a way to combine them.
A taper puts exact zeros in the matrix, which keeps the short range right.
Patches keep the short range too, by solving many small problems that never see each other, and blending them afterwards.
Features and landmarks keep the long range right with few numbers, the first from the kernel alone and the second from the data as well.
What they miss is itself a valid kernel in the case of landmarks, and it is short-ranged, so a taper can handle it.

**The essence.** Keep the near part with zeros or patches, the far part with a few numbers, and measure what is missing.

**Objectives.** By the end of the chapter you can:
- taper a kernel and solve with a sparse factorisation;
- split a map into patches, choose the margin around them, and merge them without seams;
- choose between random, orthogonal and fixed features, and predict how many you need;
- build features for data that live on a globe, a graph, a surface or in a flow;
- pick landmarks, and say when a better choice beats a larger number;
- add back what a low-rank kernel missed.

**Key equations**
- Taper: $\tilde{\mat{K}} = \mat{K} \circ \mat{T}$ with $T_{nm} = 0$ beyond a set distance, valid because a product of kernels is a kernel
- Patches: $f(\vect{x}) \approx \sum_p w_p(\vect{x}) f_p(\vect{x})$ with $\sum_p w_p(\vect{x}) = 1$, where $f_p$ is fitted on the samples in patch $p$ and its margin; with $n$ samples in each of $P$ patches this costs $O(P n^3)$ and not $O(N^3)$
- Features: $\mat{K} \approx \gmat{\Phi} \gmat{\Phi}^\top$ with $\gmat{\Phi}$ of size $N \times M$, so a solve costs $O(N M^2)$
- Random frequencies: $\phi(\vect{x}) = \sigma \sqrt{2/M} \cos(\mat{W} \vect{x} + \vect{b})$ with the rows of $\mat{W}$ drawn from the kernel's spectrum and $\vect{b}$ uniform on $[0, 2\pi]$
- Fixed frequencies: $k(\vect{x}, \vect{x}') \approx \sum_{j=1}^M S(\sqrt{\lambda_j}) \phi_j(\vect{x}) \phi_j(\vect{x}')$ with the sines of a box
- On any domain: $k(\vect{x}, \vect{x}') \approx \sum_{j=1}^M \Phi(\lambda_j) \phi_j(\vect{x}) \phi_j(\vect{x}')$ with $\lambda_j$ and $\phi_j$ the eigenvalues and eigenfunctions of its Laplacian, and $\Phi$ the kernel's spectrum as in [14.2](#kern-ch14)
- Landmarks (Nyström): $\tilde{k}(\vect{x}, \vect{x}') = \vect{k}_Z(\vect{x})^\top \mat{K}_{ZZ}^{-1} \vect{k}_Z(\vect{x}')$ for $M$ landmarks $\mat{Z}$
- What was missed: $k - \tilde{k}$, valid again for Nyström, so $k \approx \tilde{k} + (k - \tilde{k}) t$ with a taper $t$

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 17.1 | Put in zeros: tapers and compact support | adjective | `Tapered` (structure) | Wendland tapers, sparse Cholesky, the taper's range as the dial, accuracy against the share of zeros | exists in part, [kernels on the Earth](geo_kernels.ipynb) + new, on `Tapered`, `tapered_operator` |
| 17.2 | Cut it into patches: split, solve, blend | noun | `KRR` (model) | a margin around each patch, seams and how blending hides them, one fit batched over patches of different sizes, a lengthscale per patch, the margin against the global solve | new, on `KRR` and geopatcher (in geotoolz) |
| 17.3 | Few features: random, orthogonal, fixed | noun | `RandomFourierFeatures` (structure) | random against orthogonal draws, FastFood, sines on a box, accuracy per feature as the dimension grows, back to the primal | exists in part, [kernel approximations](kernel_approximations.ipynb) + new ([kernellib#84](https://github.com/jejjohnson/kernellib/issues/84)) |
| 17.4 | Features beyond flat space: spheres, graphs, meshes, flows | noun | `SphericalHarmonicFeatures` (structure) | one recipe for every domain, how many functions a scale needs, products for space and time, features that keep a flow divergence-free | exists in part, [kernels on the Earth](geo_kernels.ipynb), [graphs and spatial models](graphs_and_spatial.ipynb) + new, on the features below |
| 17.5 | Few points: Nyström and choosing landmarks | noun | `nystrom_operator` (setup) | uniform, leverage and pivoted choices, landmarks against features | exists, [kernel approximations](kernel_approximations.ipynb) |
| 17.6 | What did it miss? Low rank plus neighbours | noun | `Residual` (structure) | the residual as a kernel, tapering it, large scales by landmarks and small ones by zeros | new, on `nystrom_kernel`, `Residual`, `Tapered` |

**Note on 17.2.** It works because a sample many lengthscales away hardly changes the answer, so each patch needs its own samples and a margin, not the whole map.
The margin depends on more than the lengthscale: where samples are few or noisy, the fit leans on samples further away and the margin has to grow.
geopatcher splits the domain, carries the blending windows and merges the patches; `KRR` fits them all in one `vmap`, padded to one size with a mask, with the ridge set from each patch's own number of samples.

Blending gives a good mean and not an error bar, because neighbouring patches share samples.
Local Gaussian processes and experts, with their uncertainty, are 9.6 of the [Gaussian-process series](https://jejjohnson.github.io/pyrox/tutorials/).
The same patches can also speed up the exact solve and lose nothing, as a preconditioner for the conjugate gradients of [18.2](#kern-ch18); that one is planned in [kernellib#289](https://github.com/jejjohnson/kernellib/issues/289).

**Note on 17.4.** Each domain of [Part IV](#kern-part-4) has its features: `SphericalHarmonicFeatures` for a globe and `SlepianFeatures` for a region of it, `GraphEigenFeatures` for a network, `MeshLaplaceFeatures` for a surface, `KroneckerFeatures` for a product such as space and time, and `CurlFreeFeatures`, `DivergenceFreeFeatures` and `HelmholtzFeatures` for a flow.

**Back to the primal.** Features undo the step that made kernels possible.
[4.1](#kern-ch4) moved to one weight per sample because there were too many features; with a million samples and a few hundred features, one weight per feature is cheap again.

(kern-ch18)=
### 18 · One solve, or many steps

**Level 2 · adverb.** In one solve or in many steps, and when to stop.

**ELI5.**
You have a thousand thermometers and want a map of the temperature.
A thousand is few enough to work out the best map in one go, like a puzzle with a single answer.
With a million the puzzle no longer fits on the table, so you draw a rough map and correct it, again and again.
The first corrections fix the big mistakes, the later ones fix details, and in the end you are only copying the jitter of the thermometers.
So stopping early isn't laziness: it gives nearly the same smooth map as asking for a smooth one from the start.
And if looking at every thermometer takes too long, you can correct from a handful at a time.

**What it is.**
To train a kernel model is to find its weights, and there are two families of ways.
The exact family factorises the matrix once and is done.
The descent family starts from zero and improves the weights step by step, touching the matrix only through products, and it runs from a few clever steps to very many cheap ones.
The chapter takes kernel ridge through the whole range, because its exact answer is known and every other method can be measured against it.
The last notebook does the same for the verbs that are not a solve: averages over all pairs, and leading eigenvectors.

**The essence.** Solve once if the matrix fits; if it doesn't, take steps, make each one count, and stop when the held-out error stops falling.

**Objectives.** By the end of the chapter you can:
- fit a whole range of ridges for the price of one decomposition;
- explain why conjugate gradients stall on a kernel matrix, and what a preconditioner or a set of landmarks repairs;
- show that stopping gradient descent early acts like a ridge, direction by direction;
- train on small batches, with a step size that is safe;
- estimate a statistic or a kernel PCA on data too large to compare in pairs;
- choose a method from the model, the number of samples and the memory you have.

| Family | One step costs | Number of steps | Choose it when |
| --- | --- | --- | --- |
| Cholesky or an eigendecomposition | $O(N^3)$, with $O(N^2)$ memory | one | the matrix fits |
| Conjugate gradients, preconditioned | $O(N^2)$ | few | products are affordable and you want accuracy |
| Falkon, on $M$ landmarks | $O(NM)$ | few | a few thousand landmarks describe the data |
| Gradient descent | $O(N^2)$ | many | you want to see, or use, early stopping |
| Small batches of size $B$ | $O(NB)$ | very many | even one product over all pairs is too much |

**Which models have an exact solve?** The choice exists only for some of the models in this series.

| Model | Exact route |
| --- | --- |
| Kernel ridge, the mean of a Gaussian process, kernel ridge that forgets a variable on average ([8.2](#kern-ch8)), spreading labels over a graph | one linear system |
| Kernel PCA and CCA, eigenmaps, spectral clustering | one eigenproblem |
| Kernel classifier with a squared hinge | a short series of linear systems |
| One-class boundary | a quadratic problem with limits |
| Learned lengths, spectral mixtures, a network inside a kernel, independence in full, any neural network | none, only descent |

**Key equations**
- Every ridge from one decomposition: $\gvect{\alpha}(\lambda) = \mat{U} (\gmat{\Lambda} + \lambda N \mat{I})^{-1} \mat{U}^\top \vect{y}$ with $\mat{K} = \mat{U} \gmat{\Lambda} \mat{U}^\top$
- Why conjugate gradients stall: the number of steps grows like $\sqrt{\kappa}$ with $\kappa = \frac{\lambda_1 + \lambda N}{\lambda_N + \lambda N}$
- Falkon: $(\mat{K}_{NM}^\top \mat{K}_{NM} + \lambda N \mat{K}_{MM}) \gvect{\alpha} = \mat{K}_{NM}^\top \vect{y}$ with $M$ landmarks, preconditioned by $\mat{K}_{NM}^\top \mat{K}_{NM} \approx \frac{N}{M} \mat{K}_{MM}^2$
- Gradient descent with no ridge: $\gvect{\alpha}_{t+1} = \gvect{\alpha}_t + \eta (\vect{y} - \mat{K} \gvect{\alpha}_t)$ from $\gvect{\alpha}_0 = \vect{0}$, stable for $\eta < 2 / \lambda_1$
- How much of direction $i$ is fitted: $1 - (1 - \eta \lambda_i)^t$ after $t$ steps, against $\frac{\lambda_i}{\lambda_i + \lambda N}$ for a ridge, so $\frac{1}{\eta t}$ plays roughly the part of $\lambda N$
- EigenPro: a gradient step in which the top $q$ eigendirections are scaled by $\lambda_{q+1} / \lambda_i$
- Dual descent: random rows of the gradient of $\frac{1}{2} \gvect{\alpha}^\top (\mat{K} + \lambda N \mat{I}) \gvect{\alpha} - \gvect{\alpha}^\top \vect{y}$, whose minimum is the exact answer

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 18.1 | One solve: Cholesky, and every ridge from one decomposition | adverb | `KRR` (model) | cost and memory of a dense solve, a whole ridge path, leave-one-out error along it, when the matrix stops fitting | new, on `KRR` |
| 18.2 | A few clever steps: conjugate gradients, preconditioners, Falkon | adverb | `Falkon` (model) | why plain steps stall, Nyström and pivoted preconditioners, landmarks and iterations, accuracy against time | exists, [regression at scale](regression_at_scale.ipynb), [matrix-free GP regression](matrix_free_gp.ipynb) |
| 18.3 | Many simple steps: gradient descent, where stopping early is a ridge | adverb | — | strong directions first, the filter of a step count against the filter of a ridge, a safe step size, held-out error per step | new |
| 18.4 ⚒ | Small batches: SGD, EigenPro and dual descent | adverb | `EigenPro` (model) | noise from batches, epochs and damped directions, step size against batch size, the same problem in primal and dual | exists in part, [regression at scale](regression_at_scale.ipynb) + new |
| 18.5 | The other verbs at scale: averages and eigenvectors | adverb | `CKAAccumulator` (model) | a statistic added up over batches, pairs sampled in linear time, randomised eigenvectors, what each one loses | exists in part, [representation similarity](representation_similarity.ipynb) + new, on `CKAAccumulator`, `mmd_squared`, `KernelPCA`, `laplacian_eigpairs` |

**Note on 18.3.** Early stopping and a ridge are close relatives and not twins.
Both keep the strong directions and damp the weak ones, with curves of a slightly different shape, so the notebook compares their best held-out errors and doesn't claim that they agree.

**Note on 18.4.** Only dual descent carries the ⚒; EigenPro is in kernellib today.
It follows [Stochastic Gradient Descent for Gaussian Processes Done Right](https://arxiv.org/abs/2310.20581), which shows that the dual objective allows larger steps than the primal one.

(kern-part-6)=
## Part VI · Put it to work

*Which choices fit your problem?*

**What it is.**
Four capstones go through the series once each, on data small enough to run in a notebook and, where it can be arranged, with a known truth.
Each one starts from a question and makes the same choices in order.

**The essence.** Start from the question, pick the verb, then the kernel, then the size.

**Objectives.** By the end of the part you can:
- turn a question into a choice of verb, kernel and approximation;
- defend each choice with a check from an earlier chapter;
- say what your result does not show.

| Capstone | Verb | Kernel | What was given up |
| --- | --- | --- | --- |
| 19 Climate | average | on maps and on whole distributions | nothing |
| 20 Land | decompose | from a graph over colour and place | dense eigenvectors |
| 21 Atmosphere | solve | on the sphere | the kernel, by tapers, patches or features |
| 22 Society | solve | on people, and on the variable to forget | some accuracy, on purpose |

(kern-ch19)=
### 19 · Climate

**Level 1 · sentence.** Which climate models agree with the record, and did the climate shift?

**ELI5.**
Twenty computer models describe the same climate, and they disagree.
You also have fifty years of real measurements.
Which models behave like the real thing, and which only get the average right?
And has the real thing itself changed between the first half of the record and the second?
You can't answer by looking at maps, so you compare whole patterns and count how often chance would do the same.

**What it is.**
The capstone compares a set of synthetic climate models with a synthetic record, so that the good models are known beforehand.
It ranks them by how alike their patterns are, draws them on a kernel Taylor diagram, and tests whether the record shifted, with days that are not independent of one another.

**The essence.** Compare whole distributions and whole patterns, then check the answer against chance.

**Objectives.** By the end of the chapter you can:
- rank models by pattern and not only by bias;
- detect a change in extremes that leaves the mean unchanged;
- run a test that respects the dependence between days.

**Key equations**
- Pattern agreement: $\mathrm{CKA}(\mat{K}_{\mathrm{model}}, \mat{K}_{\mathrm{record}})$, as in [10.5](#kern-ch10)
- Change: $\mathrm{MMD}^2(P_{\mathrm{early}}, P_{\mathrm{late}})$ with shuffled blocks of days, as in [10.4](#kern-ch10)

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 19.1 | Which models agree with the record, and did it shift? | sentence | `mmd_squared` (primitive) | ranking models, a Taylor diagram, a shift in the tails, shuffling blocks, which days drive the result | new, on `cka`, `taylor_statistics`, `mmd_squared`, `permutation_test` |

(kern-ch20)=
### 20 · Land

**Level 1 · sentence.** A land-cover map from a handful of labels.

**ELI5.**
From the air you have a picture with hundreds of colours in every pixel, and somebody walked the ground and named ten of them.
Ten names for a hundred thousand pixels doesn't sound like much.
But pixels with the same colour are probably the same thing, and so are pixels side by side.
So you connect each pixel to the ones it resembles and the ones next to it, and let the names spread.

**What it is.**
A hyperspectral image becomes a graph whose edges combine colour and position.
Its embedding separates the land covers, a few labelled pixels pull the classes apart, and a simple classifier finishes the map.

**The essence.** The unlabelled pixels do most of the work, because they show where the groups are.

**Objectives.** By the end of the chapter you can:
- build a graph that mixes colour and place;
- steer an embedding with a few labels;
- measure how the map degrades as labels are removed.

**Key equations**
- Steered embedding (Schrödinger eigenmap): $(\mat{L} + \alpha \mat{V}) \vect{v} = \lambda \mat{D} \vect{v}$ with $\mat{V}$ built from neighbours in the image or from labels

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 20.1 | A land-cover map from a handful of labels | sentence | `SchrodingerEigenmaps` (model) | a spatial and spectral graph, the weight between the two, clustering the embedding, a few labels | exists, [spatial-spectral eigenmaps](spatial_spectral_eigenmaps.ipynb) |

(kern-ch21)=
### 21 · Atmosphere

**Level 1 · sentence.** A global map from 100,000 satellite soundings.

**ELI5.**
A satellite circles the Earth and measures the air below it, a hundred thousand times.
There are stripes where it flew, holes where there were clouds, and nothing at all over the dark pole.
You want one smooth map of the whole globe.
The Earth is round, the measurements are many, and some gaps are wide, so the kernel, the size and the honesty about the gaps all matter at once.

**What it is.**
The capstone maps a synthetic trace gas over the whole globe from satellite soundings.
It reads the scale from a variogram, chooses a kernel that is valid on the sphere, and solves the same problem three times: with harmonics for the broad pattern, and with tapers and then patches for the detail.
A held-out orbit shows where each one fails.

**The essence.** A valid kernel on the globe, a cheap form for the size, and a held-out orbit to keep you honest.

**Objectives.** By the end of the chapter you can:
- go from soundings to a global map, justifying each choice;
- say which scales each approximation keeps;
- validate on an orbit and not on random points, and explain the difference.

**Key equations**
- Harmonic features: $f(\vect{x}) = \sum_{l,m} w_{lm} Y_{lm}(\vect{x})$ with the weight on degree $l$ set by the kernel's spectrum, as in [13.2](#kern-ch13)
- Tapered solve: $(\mat{K} \circ \mat{T} + \lambda N \mat{I}) \gvect{\alpha} = \vect{y}$, sparse, as in [17.1](#kern-ch17); patches are blended as in [17.2](#kern-ch17)

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 21.1 | A global map from 100,000 satellite soundings | sentence | `Tapered` (structure) | variogram, a valid kernel, harmonics against tapers and patches, a held-out orbit | exists in part, [kernels on the Earth](geo_kernels.ipynb) + new |

(kern-ch22)=
### 22 · Society

**Level 1 · sentence.** A fair loan model, with the trade-off drawn.

**ELI5.**
A bank trains a model on old loans to decide who gets a new one.
Women were often refused in the past, so the model learns to refuse them too.
The bank deletes the gender column and the model still does it, because the job, the part-time hours and the gaps in a career give the answer away.
So deleting isn't enough, and you have to say out loud: fit the data, but your answer may not reveal this.
It costs a little accuracy, and somebody has to decide how much is right.

**What it is.**
A fair model is one whose predictions don't depend on a protected variable such as gender or age.
There are several ways to say that precisely, and they disagree, so the capstone starts by choosing one.
It then predicts income on real census data, as a bank might before it lends, with the penalties of [chapter 8](#kern-ch8): first a kernel ridge with a closed form, then a small network.
It ends with the rates for each group on held-out people, and the curve that shows what each step towards fairness costs.

**The essence.** Fairness is a dependence you decide to forbid; the maths gives you the dial, and you choose where to set it.

**Objectives.** By the end of the chapter you can:
- show why deleting the protected column fails;
- say which definition of fairness a problem needs, and what it leaves unequal;
- trace accuracy against dependence on held-out data, and defend the point you pick;
- report the rates for each group, and not only one score.

| You ask for | In symbols, for a prediction $f$, a protected $s$ and an outcome $y$ | What can still differ between groups |
| --- | --- | --- |
| equal averages | $\mathbb{E}[f \mid s] = \mathbb{E}[f]$ | the spread and the extremes |
| independence (demographic parity) | $f \perp s$ | the rate of mistakes |
| equalised odds | $f \perp s \mid y$ | the average prediction, when the outcomes themselves differ |

**Key equations**
- Fair objective: $\min_f \frac{1}{N} \sum_n \ell(f(\vect{x}_n), y_n) + \lambda {\Vert f \Vert}_k^2 + \mu \mathrm{HSIC}(f, s)$, solved as in [8.2](#kern-ch8) or trained as in [8.4](#kern-ch8)
- Parity gap, for a decision $\hat{y}$ and two groups: $\vert P(\hat{y} = 1 \mid s = 1) - P(\hat{y} = 1 \mid s = 0) \vert$
- Odds gap: $\max_{y \in \{0, 1\}} \vert P(\hat{y} = 1 \mid s = 1, y) - P(\hat{y} = 1 \mid s = 0, y) \vert$

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 22.1 | Who gets the loan? A fair model on census data | sentence | `KRR` (model) | why deleting the column fails, three definitions, the trade-off on held-out people, rates per group | exists in part, [dependence penalties](dependence_penalties.ipynb) + port, keras-fairkl `fair_adult_census`, `tutorial_fair_krr_part1` + new, on the three definitions |

**Note on the definitions.** For a yes-or-no outcome whose rate differs between the groups, a useful prediction can't satisfy independence and equalised odds together.
Which one to ask for is a decision about the problem, and no formula makes it for you.

(kern-left-out)=
## What this page leaves out

These subjects touch kernels and are taught elsewhere, or not at all, on purpose.

- **Taught in the [Gaussian-process series](https://jejjohnson.github.io/pyrox/tutorials/):** error bars, the evidence, inducing points as an approximate posterior, priors on hyperparameters, mixing several outputs learned from data, and deep Gaussian processes.
- **Taught with embeddings (manipy):** comparing Isomap, locally linear embedding and diffusion maps, aligning data sets, and principal curves.
- **Taught where the linear algebra lives (gaussx):** conjugate gradients, preconditioners and structured operators in general. Here they appear only as far as a kernel matrix needs them.
- **Guides and reference pages, not tutorials:** [scikit-learn workflows](sklearn_workflows.ipynb), a gallery of every kernel ([kernellib#80](https://github.com/jejjohnson/kernellib/issues/80)), which method to use ([kernellib#88](https://github.com/jejjohnson/kernellib/issues/88)) and numerical precision ([kernellib#87](https://github.com/jejjohnson/kernellib/issues/87)).
- **Not planned:** kernels on strings, trees of words and whole graphs; signature kernels for paths; kernel Bayes' rule; and causal discovery.

(kern-build-list)=
## What has to be built first

Ten notebooks carry a ⚒ because part of them needs code that no library of ours has yet.
Each piece belongs to the library that owns its subject, and a row without an issue has none filed.

| For | What is missing | Where | Issue |
| --- | --- | --- | --- |
| 5.3 | a kernel classifier | kernellib | [kernellib#275](https://github.com/jejjohnson/kernellib/issues/275) |
| 6.2 | kernel CCA | kernellib | — |
| 7.1 | kernel k-means | kernellib | — |
| 7.1 | spectral clustering | manipy | [manipy#45](https://github.com/jejjohnson/manipy/issues/45) |
| 7.2 | a one-class model | kernellib | — |
| 9.4 | arc-cosine and tangent kernels at infinite width | kernellib | — |
| 10.3 | probability-product, Fisher and sliced Wasserstein kernels | kernellib | — |
| 12.4 | thin plates with a trend, and universal kriging | kernellib | [kernellib#288](https://github.com/jejjohnson/kernellib/issues/288) |
| 15.1 | flow kernels on the sphere | kernellib | — |
| 16.2 | a fast multipole operator | kernellib | [kernellib#290](https://github.com/jejjohnson/kernellib/issues/290) |
| 18.4 | stochastic dual descent | kernellib | — |

(sec-kern-examples)=
## Examples

The sidebar follows these contents: every notebook sits under the part and chapter it covers, with the number of its row, and a chapter without a notebook yet is only listed here.
The notebooks predate the contents, so one can cover a row only in part.
A notebook that covers several rows is in the sidebar once, and each of those rows links to it.
The scikit-learn workflows are under "Examples outside the series".
