<a href="landscape.py"><picture><source media="(prefers-reduced-motion: reduce)" srcset="assets/landscape-still.svg"><img src="assets/landscape.svg" width="100%" alt="Daan Zunnenberg: mathematician, machine learning and AI enthusiast, and quant researcher. A moving random landscape at dusk, with chains of light hopping through finer and finer nets to its summit."></picture></a>

I'm **Daan Zunnenberg**, a mathematician, **machine learning** and **AI** enthusiast, and quant researcher, with knowledge in high-dimensional probability, empirical process theory, **statistical learning theory**, stochastic processes, volatility modelling and market making.

I'm a PhD researcher at Leiden University, where I study the kind of mathematics that explains why machine learning models generalize. Before that, I built market-making algorithms as a quantitative developer.

### Generic chaining

How large does a random process $(X_t)_{t \in T}$ get? Chaining writes $X_t$ as a sum of increments along finer and finer approximations of $t$. **Generic** chaining replaces fixed nets with an admissible sequence of partitions, $|\mathcal A_n| \le 2^{2^n}$, that adapts to the geometry of $T$:

$$\gamma_2(T,d) = \inf_{(\mathcal A_n)} \sup_{t \in T} \sum_{n \ge 0} 2^{n/2} \Delta\big(A_n(t)\big)$$

The supremum sits *outside* the sum, so each point pays only for its own chain of cells. Dudley's entropy integral takes the worst cell at every scale, and can be far from sharp. For Gaussian processes, $\gamma_2$ gives the right order in both directions. In learning theory, the same quantity controls uniform deviations over a function class.

<a href="partitions.py"><img src="assets/partitions.svg" width="100%" alt="An endless zoom into a Gaussian field. Each cell bursts into 4, 4, 16 and then 256 smaller cells, while bars show the terms of the gamma-2 functional for the point being followed."></a>

My papers in progress take this beyond independence: maximal inequalities for empirical processes of $\beta$-mixing data, built on admissible partitions and coupling.

### Research and projects

<p align="center">
<a href="https://github.com/DaanZunnenberg/FunctionalScale"><img src="assets/volatility.svg" width="49%" alt="Functional volatility: rings, one for each trading day, expand outward and bulge where volatility was high"></a>
<a href="https://github.com/DaanZunnenberg/FunctionalMH"><img src="assets/stationarity.svg" width="49%" alt="Stationarity: a diffusion wanders between three wells while its occupation measure builds up"></a>
<a href="https://daanzunnenberg.com/publications/"><img src="assets/depth.svg" width="49%" alt="Tukey depth: rotating halfspaces leave nested regions around the median of a point cloud"></a>
<a href="gallery.py"><img src="assets/market.svg" width="49%" alt="Market making: trades collide with a bid and an ask plate, and inventory pushes both plates sideways"></a>
</p>

- **[Functional volatility surface modelling](https://daanzunnenberg.com/projects/functional-volatility-surface-modelling/)**: score-driven GAS-GARCH dynamics for whole intraday volatility curves in $L^2[0,1]$, with a B-spline basis and a Student *t* likelihood that damps outliers. [Code](https://github.com/DaanZunnenberg/FunctionalScale)
- **[Functional scale estimation](https://daanzunnenberg.com/projects/functional-scale-estimation/)**: quasi-maximum likelihood for functional GARCH(1,1). Kernel operators are expanded in Bernstein polynomials and JIT-compiled for large Monte Carlo studies. [Code](https://github.com/DaanZunnenberg/FunctionalScale)
- **[Functional stationarity test](https://daanzunnenberg.com/projects/functional-stationarity-test/)**: a nonparametric test for multivariate Itô diffusions. It compares a time-domain and a state-domain estimator of the diffusion matrix, whose rates separate when the occupation measure grows sublinearly. [Code](https://github.com/DaanZunnenberg/FunctionalMH)
- **[Tardis.dev data fetcher](https://daanzunnenberg.com/projects/tardis-dev-fetcher/)**: a command-line client for historical crypto trades and order-book snapshots. [Code](https://github.com/DaanZunnenberg/TardisDevParser)
- **[Foreign exchange data](https://daanzunnenberg.com/projects/foreign-exchange-data/)**: a public-domain EUR/USD dataset of 2-minute bars, with resampling and plotting tools. [Code](https://github.com/DaanZunnenberg/ForeignExchangeData)

The diffusion in the second picture follows Langevin dynamics, the same kind of stochastic differential equation that score-based **generative AI** samples from.

<sub>Every picture is simulated in Python from the model it shows, and redrawn each Monday from a new random seed.</sub>

[Website](https://daanzunnenberg.com) · [Publications](https://daanzunnenberg.com/publications/) · [Google Scholar](https://scholar.google.com/citations?user=JLg2KjEAAAAJ) · [LinkedIn](https://www.linkedin.com/in/daanzunnenberg/)
