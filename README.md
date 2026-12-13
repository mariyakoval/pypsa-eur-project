# Synchronization Stability in the Continental European Grid

## Overview
How do disturbances spread through the European electricity grid, and where is it most vulnerable? We study this with a second-order Kuramoto (swing equation) model on a realistic network of the continental European grid, focusing on network structure and statistics rather than engineering detail.

## Data
[PanTaGruEl](https://doi.org/10.1371/journal.pone.0213550), a model of the synchronous grid of continental Europe.
Generation dispatch is not included in the dataset, so we compute it with a DC optimal power flow.

# Project structure
```
pypsa-eur-project/
├── src/
│ ├── data/ # PanTaGruEl input data
│ ├── outputs/ # Generated results and figures
│ ├── report/ # Project report
│ ├── 01_network_construction.ipynb # Graph construction, dispatch
│ ├── 02_dynamics_baseline.ipynb # Toy grid, full-grid steady state, generator loss
│ ├── 03_line_outages.ipynb # Screening of line outages
│ ├── 04_frequency_oscillations.ipynb # Linearisation, oscillation modes
│ ├── pantagruel_model.py # Shared model code (network, swing equation)
│ └── outage_maps.gif # Animation of outage spreading on the map
└── README.md
```

## What we did
1. **Network construction and validation:** build the graph, check parameters against the reference model, compute dispatch via DC-OPF.
2. **Baseline dynamics:** test on a toy grid (phase shift, overload, line outage), then find the full-grid steady state.
3. **Generator loss:** remove 1000 MW at plants in 17 countries and relate the response to local inertia and effective resistance.
4. **Line outages:** screen all 6889 single-circuit outages statically, then simulate 60 of them dynamically.
5. **Frequency oscillations:** linearise the model, compute oscillation modes, validate against nonlinear simulations, and scan a 1000 MW loss at all 618 machines.

## Main findings
- Most line outages are harmless. A few stand-alone lines with no parallel partner (Spain, Italy, France) can cause loss of synchronism within about 1.5 s. 4 of the 20 most severe outages did.
- The slowest modes swing Iberia against south-eastern Europe, while the strongly connected core (France, Germany, Benelux) barely takes part.
- Generator loss response depends on local inertia and electrical remoteness: low inertia and large effective resistance give larger swings.
- The linearised model matches the nonlinear peak deviation within about 1% in most cases.
- Mode frequencies scale as 1/√M, so they can indicate how much synchronous inertia is online.

## Limitations
- Inertia uses maximum capacities and includes idle machines, so total inertia is overstated.
- Damping is overstated because primary control from generators at full output is counted.
- No voltage regulators, stabilisers, load dynamics, or protection.
- The reference grid runs close to thermal limits, and only one dispatch scenario was tested.
- Generation capacities in Germany, France and Austria are 15–30% below the reference model.
