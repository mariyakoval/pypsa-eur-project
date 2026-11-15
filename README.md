# Renewable Penetration and Synchronization Stability in the European Grid

**Research question:** To what extent does increasing renewable energy penetration affect synchronization stability in the European electricity grid, and how effectively can strategically placed synchronous condensers mitigate the resulting instability?

**Approach:** The PyPSA-Eur transmission network is turned into a weighted graph. Each node is one effective machine with an inertia and a power injection, and the dynamics follow the second-order Kuramoto model:

```
M_i * theta_i'' = P_i - D_i * theta_i' + sum_j K_ij * sin(theta_j - theta_i)
```

## Data

PyPSA-Eur v0.7.0 networks, [Zenodo record 7646728](https://zenodo.org/records/7646728). The notebooks download the single file needed (`elec_s_256_ec_lcopt_Co2L-3H.nc`) into `data/networks/` on first run.

## Notebooks

Each notebook reads the outputs of the previous one from `outputs/`.

| # | Notebook | Purpose | Status |
|---|---|---|---|
| 01 | `01_data_and_graph.ipynb` | Load network, extract synchronous zone, coupling, node attributes, network metrics | Done |
| 02 | `02_model.ipynb` | Dispatch, inertia, steady-state check, Kuramoto simulator and a validation test | To do |
| 03 | `03_experiments.ipynb` | Renewable scenarios, disturbances, vulnerability (basin stability) and the condenser comparison | To do |
| 04 | `04_results.ipynb` | Statistics and the final figures | To do |

## Project layout

```
data/networks/    downloaded .nc network files (git-ignored)
outputs/          nodes.csv, edges.csv, config.json, graph files, figures
src/              reusable code (model, metrics, scenarios)
```

## Units and conventions

- Power in MW, coupling `K` in MW per radian, inertia constants `H` in seconds.
- Synchronous zone is the largest connected AC component (continental Europe).
- Seed and carrier classes are defined in `config.json`.

## Main assumptions and limitations

- Each node is one effective machine, so plants inside a node swing together.
- The Kuramoto model is lossless and ignores voltage and reactive power.
- Inertia constants per carrier are literature-based assumptions, tested through sensitivity analysis.
- The data consists of one weather year (2013), 3-hourly snapshots.
- DC links to other synchronous areas are ignored.