# Advanced Shortest Path and Network Optimization Lab

An integrated Streamlit laboratory for shortest-path algorithms and advanced network decision support. The practical model is a supply-chain and transportation network with edge attributes for cost, distance, travel time, emissions and uncertainty.

## Why a separate repository?

This is the advanced companion to a basic Dijkstra implementation. It does not replace the original repository; it extends the subject into a multi-algorithm optimization laboratory.

## Features

- **Dijkstra:** non-negative edge weights and priority-queue shortest paths.
- **Bellman–Ford:** negative edges and reachable negative-cycle detection.
- **A\* Search:** heuristic-guided path search with editable node heuristic values.
- **Algorithm benchmarking:** compare Dijkstra, Bellman–Ford and A* (zero heuristic).
- **Dynamic network simulation:** close a link or increase its weight to model disruption or congestion.
- **Multi-objective routing:** weighted-sum optimization of cost, distance, time and emissions.
- **Stochastic shortest paths:** Monte Carlo uncertainty analysis, route frequencies and cost distributions.
- **Network analytics:** density, components, degree and betweenness centrality.
- **Visualizations:** network diagrams, highlighted routes, runtime charts, stochastic histograms and centrality plots.
- **Exports:** network JSON, algorithm trace CSV and Monte Carlo results CSV.

## Important theoretical conditions

- Dijkstra requires **all edge weights to be non-negative**. Absence of a negative cycle is not sufficient.
- Bellman–Ford supports negative edges and detects negative cycles reachable from the selected source.
- A* optimality requires an **admissible heuristic** (it must not overestimate the remaining optimal cost). The all-zero heuristic is safe. Arbitrary user-entered values do not automatically guarantee optimality.
- Multi-objective routing uses normalized weighted-sum scalarization; it does not compute a full Pareto frontier.
- Monte Carlo assumes independent normal perturbations, with standard deviation set by each edge's uncertainty percentage. Negative draws are clipped to zero.

## Edge data model

| Field | Meaning |
|---|---|
| From / To | Link endpoints |
| Cost | Monetary or generalized cost |
| Distance_km | Distance in kilometres |
| Time_min | Travel time in minutes |
| Emissions_kg | Emissions in kg CO2e |
| Uncertainty_pct | Relative standard deviation for Monte Carlo |

Distance, time and emissions must be non-negative. Cost may be negative for Bellman–Ford demonstrations. Dijkstra and A* are disabled when the selected objective contains a negative edge.

## Installation

Python 3.10 or later is recommended.

```bash
python -m venv .venv
```

Windows:
```bash
.venv\Scripts\activate
```

macOS/Linux:
```bash
source .venv/bin/activate
```

Install and run:
```bash
pip install -r requirements.txt
streamlit run app.py
```

## How to use

1. Select a case study and directed/undirected network semantics.
2. Select the objective: cost, distance, travel time or emissions.
3. Edit the edge table in the sidebar.
4. Select source and destination.
5. Choose Dijkstra, Bellman–Ford or A* as permitted by the selected weights.
6. Review the route, leg-level attributes and execution trace.
7. Compare algorithm runtimes and route costs.
8. Test a road closure or congestion multiplier.
9. Set importance weights in the multi-objective module.
10. Run Monte Carlo replications and inspect route frequencies.
11. Review network analytics and export the network.

## Case studies

- Regional supply chain
- Urban parcel delivery
- Emergency relief distribution
- Negative-edge demonstration for Bellman–Ford

## Complexity overview

| Algorithm | Typical time complexity | Conditions |
|---|---|---|
| Dijkstra (binary heap) | O((V + E) log V) | Non-negative weights |
| Bellman–Ford | O(VE) | Negative edges allowed; detects reachable negative cycles |
| A* | Depends on explored region; worst-case exponential in search space | Admissible heuristic for optimality |

## Limitations

- This is a single-pair shortest-path laboratory, not a fleet vehicle-routing solver.
- Capacity, time windows, delivery precedence, fleet assignment and driver constraints are not modeled.
- The network drawing is schematic, not a geographic map.
- Weighted-sum optimization does not generate the full Pareto frontier.
- Stochastic modeling assumes independent normal perturbations.
- Single-run runtimes are noisy; use repeated experiments and larger graphs for rigorous benchmarking.
- A* guarantees depend on the heuristic supplied.

## Suggested extensions

CSV/Excel import, repeated benchmark trials with confidence intervals, Pareto-frontier generation, correlated uncertainty, robust optimization, geographic map integration, time-dependent routing, critical-link analysis and vehicle-routing integration.

## Repository structure

```text
Advanced_Shortest_Path_and_Network_Optimization_Lab/
├── app.py
├── requirements.txt
├── README.md
└── docs/
    └── Advanced_Shortest_Path_Lab_Functionality_Guide.docx
```

## Responsible use

This is a research, teaching and decision-support prototype. Validate edge costs, route availability, graph directionality, A* heuristic admissibility and stochastic assumptions before operational use.
