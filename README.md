# Vehicle Routing Decision-Support System

RouteWise is an interactive decision-support application for the classical single-depot capacitated vehicle routing problem (CVRP). Upload a compatible standard `.vrp` file to inspect its instance, build a feasible fleet plan, explore routes, or compare operating scenarios.

## Benchmark results

Fresh 30-second, seed-42 runs after the focused speed pass. Feasibility is independently validated; reference objectives are used only to calculate the displayed gap and never influence the solver.

| Instance | Customers | Capacity | Lower bound | Construction | Distance | Reference | Gap | Vehicles | Time | Feasible |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| Instance_1 | 400 | 745 | 29 | 68,975 | 68,481 | 66,154 | 3.518% | 29 | 29.301 s | Yes |
| Instance_2 | 410 | 216 | 19 | 21,716 | 21,133 | 19,712 | 7.209% | 19 | 29.300 s | Yes |
| Instance_3 | 428 | 536 | 61 | 68,614 | 68,610 | 65,449 | 4.830% | 62 | 29.301 s | Yes |

## Method

The solver is implemented in this project and does not use a routing package or optimization solver. It uses multi-start parallel Clarke–Wright savings and sweep construction, capacity-aware granular local search, and ruin-and-recreate with simulated-annealing acceptance. A separate validator recomputes customer coverage, depot placement, route loads, and integer edge distances directly from the parsed input before reporting a plan as feasible.

For `EUC_2D`, every edge is rounded using `floor(sqrt(dx² + dy²) + 0.5)` and the rounded integer edges (including both depot legs) are summed. The benchmark defaults to original capacity, unrestricted homogeneous fleet, total integer distance, a 30-second optimization limit, and seed 42. A heuristic cannot prove infeasibility or optimality.

## Run locally

Use Python 3.11, 3.12, or 3.13 and the project-specific environment:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The app reads uploads in memory, keeps analysis in the current Streamlit session, and does not require the supplied local instances.

## Command-line solver

The CLI uses the same parser, solver, defaults, and validator as the app:

```powershell
.\.venv\Scripts\python.exe cli.py path\to\instance.vrp --time 30 --seed 42 --reference VALUE --out result.json
```

`--reference` is optional and is used only to report a percentage gap. The JSON output includes complete depot-delimited routes, settings, elapsed optimization time, best-found time, iterations, convergence snapshots, construction results, and the independent validation verdict.

## Application

The Streamlit interface includes an overview, route map, fleet table and downloads, separate scenario lab, algorithm insights, and method notes. Scenario runs, capacity/fleet sweeps, and illustrative cost lenses are kept separate from benchmark results. The cost lens never changes the routing objective.

For a public classroom deployment, publish only project source and dependency files, then select `app.py` in Streamlit Community Cloud. Keep instructor inputs, local records, virtual environments, credentials, and confidential data out of the public repository. Do not upload confidential or personally identifying data to a public classroom app.
