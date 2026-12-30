<a href="landscape.py"><picture><source media="(prefers-reduced-motion: reduce)" srcset="assets/header-still.svg"><img src="assets/header.svg" width="100%" alt="Daan Zunnenberg: mathematician, machine learning and AI enthusiast, and quant researcher. A moving random landscape at dusk, with one connected chain of light jumping through finer and finer nets to its summit."></picture></a>

I'm **Daan Zunnenberg**, a mathematician, **machine learning** and **AI** enthusiast, and quant researcher, with knowledge in high-dimensional probability, empirical process theory, **statistical learning theory**, stochastic processes, volatility modelling and market making.

I'm a PhD researcher at Leiden University, where I study the kind of mathematics that explains why machine learning models generalize. Before that, I built market-making algorithms as a quantitative developer.

### Generic chaining

Let $`(X_t)_{t \in T}`$ be a centered Gaussian process, and equip $`T`$ with the metric $`d(s,t) = (\mathbb{E}|X_s - X_t|^2)^{1/2}`$. How large is $`\mathbb{E}\sup_{t \in T} X_t`$? Chaining approximates each $`t \in T`$ on successively finer scales and controls the increments of the process along the way. Generic chaining organizes these approximations in an admissible sequence, that is, an increasing sequence $`(\mathcal{A}_n)_{n \ge 0}`$ of partitions of $`T`$ with $`|\mathcal{A}_0| = 1`$ and $`|\mathcal{A}_n| \le 2^{2^n}`$ for $`n \ge 1`$. Write $`A_n(t)`$ for the element of $`\mathcal{A}_n`$ that contains $`t`$, and $`\Delta(A)`$ for the diameter of $`A \subseteq T`$ with respect to $`d`$. Talagrand's functional is then defined by

```math
\gamma_2(T,d) = \inf_{(\mathcal{A}_n)} \, \sup_{t \in T} \, \sum_{n \ge 0} 2^{n/2} \Delta(A_n(t)),
```

where the infimum is taken over all admissible sequences. The majorizing measure theorem states that

```math
\frac{1}{L} \, \gamma_2(T,d) \le \mathbb{E} \sup_{t \in T} X_t \le L \, \gamma_2(T,d)
```

for a universal constant $`L > 0`$. Since the supremum is taken outside the sum, each point contributes only through its own chain of cells. Dudley's entropy integral takes the supremum at every scale separately, and it is not sharp in general. In statistical learning theory, the upper bound extends to processes with subgaussian increments and yields uniform deviation bounds over classes of functions.

<a href="partitions.py"><img src="assets/chaining.svg" width="100%" alt="An endless zoom into a Gaussian field. Each cell bursts into 4, 4 and then 16 smaller cells, and each level adds a link to the chain of the point being followed, while bars show the terms of the gamma-2 functional for that point."></a>

In joint work in progress with Alexander Dürre, I extend these ideas to dependent data. We prove maximal inequalities for empirical processes of $`\beta`$-mixing random variables by combining admissible partitions with coupling.

### Research and projects

<p align="center">
<a href="https://github.com/DaanZunnenberg/FunctionalScale"><img src="assets/volatility.svg" width="49%" alt="Functional volatility: a glowing three-dimensional surface in which a shock to the volatility curve of one day rises in the centre and ripples outward into later days"></a>
<a href="https://github.com/DaanZunnenberg/FunctionalMH"><img src="assets/stationarity.svg" width="49%" alt="Stationarity: a diffusion wanders between three wells while its occupation measure builds up"></a>
<a href="https://daanzunnenberg.com/publications/"><img src="assets/depth.svg" width="49%" alt="Tukey depth: nested convex regions rise into a rotating tower with the Tukey median at the summit, while a halfspace boundary rolls around it"></a>
<a href="gallery.py"><img src="assets/market-making.svg" width="49%" alt="Market making: a flight through a limit order book, with bid and ask depth as canyon walls, the mid price as a river, and quotes that form price ladders and climb deeper into the book when the price is volatile"></a>
</p>

- **[Functional volatility surface modelling](https://daanzunnenberg.com/projects/functional-volatility-surface-modelling/)**: score-driven GAS-GARCH dynamics for whole intraday volatility curves in $`L^2[0,1]`$, with a B-spline basis and a Student *t* likelihood that damps outliers. [Code](https://github.com/DaanZunnenberg/FunctionalScale)
- **[Functional scale estimation](https://daanzunnenberg.com/projects/functional-scale-estimation/)**: quasi-maximum likelihood for functional GARCH(1,1). Kernel operators are expanded in Bernstein polynomials and JIT-compiled for large Monte Carlo studies. [Code](https://github.com/DaanZunnenberg/FunctionalScale)
- **[Functional stationarity test](https://daanzunnenberg.com/projects/functional-stationarity-test/)**: a nonparametric test for multivariate Itô diffusions. It compares a time-domain and a state-domain estimator of the diffusion matrix, whose rates separate when the occupation measure grows sublinearly. [Code](https://github.com/DaanZunnenberg/FunctionalMH)
- **[Tardis.dev data fetcher](https://daanzunnenberg.com/projects/tardis-dev-fetcher/)**: a command-line client for historical crypto trades and order-book snapshots. [Code](https://github.com/DaanZunnenberg/TardisDevParser)
- **[Foreign exchange data](https://daanzunnenberg.com/projects/foreign-exchange-data/)**: a public-domain EUR/USD dataset of 2-minute bars, with resampling and plotting tools. [Code](https://github.com/DaanZunnenberg/ForeignExchangeData)

The diffusion in the second picture follows Langevin dynamics, the same kind of stochastic differential equation that score-based **generative AI** samples from.

### Activity

<a href="https://github.com/DaanZunnenberg?tab=overview"><img src="assets/activity.svg" width="100%" alt="A year of GitHub contributions as a glowing skyline with one column per day. The fitted intensity of a count process runs behind it."></a>

Contributions cluster, much like volatility. The curve is the fitted intensity $`\lambda_t`$ of a Poisson autoregression for the daily counts $`N_t`$, the analogue of a GARCH(1,1) model for count data. Click on a month to see what I worked on.

<!-- activity -->
<details open>
<summary><b>December 2026</b> · 64 contributions on 17 days</summary>

- [DaanZunnenberg](https://github.com/DaanZunnenberg/DaanZunnenberg/commits?author=DaanZunnenberg&since=2026-12-01&until=2026-12-31): 13 commits
- [DaanZunnenberg.github.io](https://github.com/DaanZunnenberg/DaanZunnenberg.github.io/commits?author=DaanZunnenberg&since=2026-12-01&until=2026-12-31): 11 commits
- [FunctionalMH](https://github.com/DaanZunnenberg/FunctionalMH/commits?author=DaanZunnenberg&since=2026-12-01&until=2026-12-31): 3 commits
- [FunctionalScale](https://github.com/DaanZunnenberg/FunctionalScale/commits?author=DaanZunnenberg&since=2026-12-01&until=2026-12-31): 1 commit
- [Everything in December](https://github.com/DaanZunnenberg?tab=overview&from=2026-12-01&to=2026-12-31)

</details>

<details>
<summary><b>November 2026</b> · 89 contributions on 20 days</summary>

- [DaanZunnenberg.github.io](https://github.com/DaanZunnenberg/DaanZunnenberg.github.io/commits?author=DaanZunnenberg&since=2026-11-01&until=2026-11-30): 14 commits
- [RiskFunctions](https://github.com/DaanZunnenberg/RiskFunctions/commits?author=DaanZunnenberg&since=2026-11-01&until=2026-11-30): 10 commits
- [AthenaBot](https://github.com/DaanZunnenberg/AthenaBot/commits?author=DaanZunnenberg&since=2026-11-01&until=2026-11-30): 10 commits
- [Aletheia](https://github.com/DaanZunnenberg/Aletheia/commits?author=DaanZunnenberg&since=2026-11-01&until=2026-11-30): 10 commits
- [MultipleSignalClassification](https://github.com/DaanZunnenberg/MultipleSignalClassification/commits?author=DaanZunnenberg&since=2026-11-01&until=2026-11-30): 1 commit
- [Everything in November](https://github.com/DaanZunnenberg?tab=overview&from=2026-11-01&to=2026-11-30)

</details>

<details>
<summary><b>October 2026</b> · 80 contributions on 22 days</summary>

- [DaanZunnenberg.github.io](https://github.com/DaanZunnenberg/DaanZunnenberg.github.io/commits?author=DaanZunnenberg&since=2026-10-01&until=2026-10-31): 25 commits
- [FunctionalScale](https://github.com/DaanZunnenberg/FunctionalScale/commits?author=DaanZunnenberg&since=2026-10-01&until=2026-10-31): 2 commits
- [DynamicCluster](https://github.com/DaanZunnenberg/DynamicCluster/commits?author=DaanZunnenberg&since=2026-10-01&until=2026-10-31): 1 commit
- [Everything in October](https://github.com/DaanZunnenberg?tab=overview&from=2026-10-01&to=2026-10-31)

</details>

<details>
<summary><b>September 2026</b> · 238 contributions on 26 days</summary>

- [Aletheia](https://github.com/DaanZunnenberg/Aletheia/commits?author=DaanZunnenberg&since=2026-09-01&until=2026-09-30): 24 commits
- [AthenaBot](https://github.com/DaanZunnenberg/AthenaBot/commits?author=DaanZunnenberg&since=2026-09-01&until=2026-09-30): 21 commits
- [DaanZunnenberg.github.io](https://github.com/DaanZunnenberg/DaanZunnenberg.github.io/commits?author=DaanZunnenberg&since=2026-09-01&until=2026-09-30): 2 commits
- [TardisDevParser](https://github.com/DaanZunnenberg/TardisDevParser/commits?author=DaanZunnenberg&since=2026-09-01&until=2026-09-30): 1 commit
- [RiskFunctions](https://github.com/DaanZunnenberg/RiskFunctions/commits?author=DaanZunnenberg&since=2026-09-01&until=2026-09-30): 1 commit
- [Everything in September](https://github.com/DaanZunnenberg?tab=overview&from=2026-09-01&to=2026-09-30)

</details>

<details>
<summary><b>August 2026</b> · 371 contributions on 30 days</summary>

- [DaanZunnenberg.github.io](https://github.com/DaanZunnenberg/DaanZunnenberg.github.io/commits?author=DaanZunnenberg&since=2026-08-01&until=2026-08-31): 40 commits
- [FunctionalMH](https://github.com/DaanZunnenberg/FunctionalMH/commits?author=DaanZunnenberg&since=2026-08-01&until=2026-08-31): 10 commits
- [FunctionalCurves](https://github.com/DaanZunnenberg/FunctionalCurves/commits?author=DaanZunnenberg&since=2026-08-01&until=2026-08-31): 8 commits
- [FunctionalScale](https://github.com/DaanZunnenberg/FunctionalScale/commits?author=DaanZunnenberg&since=2026-08-01&until=2026-08-31): 7 commits
- [DynamicCluster](https://github.com/DaanZunnenberg/DynamicCluster/commits?author=DaanZunnenberg&since=2026-08-01&until=2026-08-31): 7 commits
- [Everything in August](https://github.com/DaanZunnenberg?tab=overview&from=2026-08-01&to=2026-08-31)

</details>

<details>
<summary><b>July 2026</b> · 959 contributions on 21 days</summary>

- [DaanZunnenberg.github.io](https://github.com/DaanZunnenberg/DaanZunnenberg.github.io/commits?author=DaanZunnenberg&since=2026-07-01&until=2026-07-31): 795 commits
- [FunctionalScale](https://github.com/DaanZunnenberg/FunctionalScale/commits?author=DaanZunnenberg&since=2026-07-01&until=2026-07-31): 33 commits
- [Aletheia](https://github.com/DaanZunnenberg/Aletheia/commits?author=DaanZunnenberg&since=2026-07-01&until=2026-07-31): 32 commits
- [ForeignExchangeData](https://github.com/DaanZunnenberg/ForeignExchangeData/commits?author=DaanZunnenberg&since=2026-07-01&until=2026-07-31): 22 commits
- [FunctionalMH](https://github.com/DaanZunnenberg/FunctionalMH/commits?author=DaanZunnenberg&since=2026-07-01&until=2026-07-31): 17 commits
- [Everything in July](https://github.com/DaanZunnenberg?tab=overview&from=2026-07-01&to=2026-07-31)

</details>
<!-- /activity -->

<sub>Every picture is computed in Python. The simulations, except generic chaining, are redrawn each Monday from a new random seed, and the activity is updated daily.</sub>

[Website](https://daanzunnenberg.com) · [Publications](https://daanzunnenberg.com/publications/) · [Google Scholar](https://scholar.google.com/citations?user=JLg2KjEAAAAJ) · [LinkedIn](https://www.linkedin.com/in/daanzunnenberg/)
