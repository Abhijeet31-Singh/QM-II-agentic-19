from __future__ import annotations

import hashlib
import math
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from cvrp import SolveResult, VRPInstance, parse_vrp_text, solve
from cvrp.distance import euclidean_edge_distance


PALETTE = [
    "#0072B2",
    "#E69F00",
    "#009E73",
    "#D55E00",
    "#CC79A7",
    "#56B4E9",
    "#8A6D3B",
    "#332288",
    "#44AA99",
    "#AA4499",
    "#999933",
    "#882255",
]


def _init_state() -> None:
    defaults: dict[str, Any] = {
        "upload_identity": None,
        "instance": None,
        "upload_name": None,
        "benchmark_result": None,
        "scenario_runs": {},
        "active_mode": "BENCHMARK",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _clear_analysis() -> None:
    st.session_state["instance"] = None
    st.session_state["upload_identity"] = None
    st.session_state["upload_name"] = None
    st.session_state["benchmark_result"] = None
    st.session_state["scenario_runs"] = {}
    st.session_state["active_mode"] = "BENCHMARK"
    for key in ("snapshot_index", "map_result_choice", "fleet_result_choice", "insights_result_choice"):
        st.session_state.pop(key, None)


def _route_data(
    instance: VRPInstance,
    result: SolveResult,
    routes: list[list[int]],
) -> pd.DataFrame:
    capacity = int(result.settings["capacity"])
    demand_scale = float(result.settings["demand_scale"])
    rows = []
    for index, route in enumerate(routes, start=1):
        customers = route[1:-1]
        load = sum(math.ceil(instance.demands[node] * demand_scale) for node in customers)
        distance = sum(
            euclidean_edge_distance(instance.coordinates[left], instance.coordinates[right])
            for left, right in zip(route, route[1:])
        )
        rows.append(
            {
                "Vehicle": index,
                "Visit sequence": " → ".join(map(str, route)),
                "Stops": len(customers),
                "Distance units": distance,
                "Load": load,
                "Capacity": capacity,
                "Utilization %": 100.0 * load / capacity if capacity else 0.0,
                "Consolidation review": "Review" if capacity and load / capacity < 0.60 else "",
            }
        )
    return pd.DataFrame(rows)


def _map_figure(
    instance: VRPInstance,
    routes: list[list[int]],
    selected_vehicles: list[int] | None = None,
) -> go.Figure:
    selected = set(selected_vehicles) if selected_vehicles is not None else set(range(1, len(routes) + 1))
    figure = go.Figure()
    for vehicle, route in enumerate(routes, start=1):
        if vehicle not in selected:
            continue
        color = PALETTE[(vehicle - 1) % len(PALETTE)]
        x_values = [instance.coordinates[node][0] for node in route]
        y_values = [instance.coordinates[node][1] for node in route]
        cumulative = 0
        hover = []
        sizes = []
        for stop, node_id in enumerate(route):
            if node_id == instance.depot:
                hover.append(
                    [f"Vehicle {vehicle}", "Depot", node_id, 0, cumulative]
                )
                sizes.append(19)
            else:
                cumulative += instance.demands[node_id]
                hover.append(
                    [
                        f"Vehicle {vehicle}",
                        f"Stop {stop}",
                        node_id,
                        instance.demands[node_id],
                        cumulative,
                    ]
                )
                sizes.append(
                    8 + 14 * instance.demands[node_id] / max(1, max(instance.demands.values()))
                )
        figure.add_trace(
            go.Scatter(
                x=x_values,
                y=y_values,
                mode="lines+markers",
                name=f"Vehicle {vehicle}",
                legendgroup=f"vehicle-{vehicle}",
                line={"color": color, "width": 2},
                marker={"color": color, "size": sizes, "line": {"color": "#FFFFFF", "width": 0.8}},
                customdata=hover,
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>%{customdata[1]}"
                    "<br>Node ID: %{customdata[2]}<br>Demand: %{customdata[3]}"
                    "<br>Cumulative load: %{customdata[4]}<extra></extra>"
                ),
            )
        )
    depot_x, depot_y = instance.coordinates[instance.depot]
    figure.add_trace(
        go.Scatter(
            x=[depot_x],
            y=[depot_y],
            mode="markers+text",
            name="Depot",
            text=["DEPOT"],
            textposition="top center",
            marker={"symbol": "star", "size": 20, "color": "#17263C", "line": {"color": "white", "width": 1}},
            hovertemplate=f"Depot · node {instance.depot}<extra></extra>",
        )
    )
    figure.update_layout(
        template="plotly_white",
        height=570,
        margin={"l": 10, "r": 15, "t": 20, "b": 10},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        xaxis_title="X coordinate",
        yaxis_title="Y coordinate",
        xaxis={"showgrid": True, "gridcolor": "#E9EEF4", "zeroline": False},
        yaxis={"showgrid": True, "gridcolor": "#E9EEF4", "zeroline": False, "scaleanchor": "x"},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return figure


def _render_progress(time_limit: float, progress_bar: Any, status: Any) -> Any:
    def update(info: dict[str, Any]) -> None:
        elapsed = float(info.get("elapsed", 0.0))
        progress_bar.progress(min(1.0, elapsed / time_limit))
        best = info.get("best_distance")
        best_text = f"{best:,}" if best is not None else "searching for a feasible plan"
        status.caption(
            f"{info.get('phase', 'search').title()} · {elapsed:.1f}s / {time_limit:.0f}s"
            f" · best candidate distance: {best_text}"
            f" · {int(info.get('iterations', 0)):,} iterations"
        )

    return update


def _run_solver(
    instance: VRPInstance,
    time_limit: float,
    seed: int,
    capacity: int | None = None,
    max_vehicles: int | None = None,
    demand_scale: float = 1.0,
) -> SolveResult:
    progress_bar = st.progress(0.0)
    status = st.empty()
    return solve(
        instance,
        time_limit=time_limit,
        seed=seed,
        capacity=capacity,
        max_vehicles=max_vehicles,
        demand_scale=demand_scale,
        progress_callback=_render_progress(time_limit, progress_bar, status),
    )


def _show_result_notice(result: SolveResult) -> None:
    if result.validation.get("feasible"):
        st.success(
            f"Feasible – independently validated · {result.distance:,} distance units"
        )
    else:
        st.error("No feasible solution found within limits.")
        for reason in result.validation.get("reasons", []):
            st.caption(f"• {reason}")


def _overview(instance: VRPInstance, result: SolveResult | None) -> None:
    lower_bound = math.ceil(instance.total_demand / instance.capacity)
    st.markdown("#### Instance at a glance")
    summary = st.columns(4)
    summary[0].metric("Customers", f"{len(instance.customers):,}")
    summary[1].metric("Vehicle capacity", f"{instance.capacity:,} units")
    summary[2].metric("Total demand", f"{instance.total_demand:,} units")
    summary[3].metric("Capacity lower bound", f"{lower_bound:,} vehicles")

    reference = st.number_input(
        "Optional reference objective · comparison only",
        min_value=0.0,
        value=0.0,
        step=100.0,
        help="Used only to display a percentage gap; never influences construction or search.",
        key="benchmark_reference",
    )
    if st.button("Run optimization · Benchmark", type="primary", use_container_width=True):
        with st.spinner("Building and improving a feasible routing plan…"):
            result = _run_solver(instance, time_limit=30.0, seed=42)
        st.session_state["benchmark_result"] = result
        st.session_state["active_mode"] = "BENCHMARK"
        st.rerun()

    if result is None:
        st.info("Run the 30-second benchmark to calculate an independently validated plan.")
        return

    _show_result_notice(result)
    route_df = _route_data(instance, result, result.routes)
    utilizations = route_df["Utilization %"].tolist() if not route_df.empty else []
    average_utilization = sum(utilizations) / len(utilizations) if utilizations else 0.0
    minimum_utilization = min(utilizations) if utilizations else 0.0
    best_found = f"{result.best_found_at:.2f} s" if result.best_found_at is not None else "n/a"
    metrics = st.columns(4)
    metrics[0].metric("Total distance", f"{result.distance:,}" if result.distance is not None else "n/a", help="Sum of rounded integer EUC_2D edge lengths.")
    metrics[1].metric("Vehicles used / lower bound", f"{result.vehicles} / {lower_bound}")
    metrics[2].metric("Average / minimum utilization", f"{average_utilization:.1f}% / {minimum_utilization:.1f}%")
    metrics[3].metric("Optimization time", f"{result.elapsed:.2f} s", help=f"Best solution first found at {best_found}.")
    secondary = st.columns(3)
    secondary[0].metric("Time best plan found", best_found)
    secondary[1].metric(
        "Improvement over best construction",
        f"{result.improvement_pct:.2f}%" if result.improvement_pct is not None else "n/a",
    )
    gap = (
        (result.distance - reference) / reference * 100.0
        if reference > 0 and result.distance is not None
        else None
    )
    secondary[2].metric("Reference gap", f"{gap:.2f}%" if gap is not None else "—")
    if result.validation.get("feasible") and len(result.routes) != result.vehicles:
        st.warning("Vehicle count and route list differ; review the reported validator details.")


def _route_map(instance: VRPInstance, result: SolveResult | None) -> None:
    if result is None or not result.validation.get("feasible"):
        st.info("Run a feasible benchmark or scenario first to explore its routes.")
        return
    source = st.radio(
        "Plan to display",
        ["Final plan", "Clarke–Wright starting plan"],
        horizontal=True,
        key="map_source",
        help="Compare the initial Clarke–Wright construction with the final incumbent.",
    )
    routes = result.routes
    label = source
    if source == "Clarke–Wright starting plan":
        if not result.starting_routes:
            st.info("A feasible Clarke–Wright start was not recorded for this run.")
            return
        routes = result.starting_routes
    elif result.snapshots:
        snapshots = result.snapshots
        max_index = len(snapshots) - 1
        if "snapshot_index" not in st.session_state:
            st.session_state["snapshot_index"] = max_index
        if st.button("Play next improvement snapshot", disabled=max_index == 0):
            st.session_state["snapshot_index"] = min(
                max_index, int(st.session_state.get("snapshot_index", 0)) + 1
            )
        index = st.slider(
            "Replay best-plan snapshots",
            min_value=0,
            max_value=max_index,
            key="snapshot_index",
            format="Snapshot %d",
            help="Step through saved incumbent snapshots from the optimization run.",
        )
        snapshot = snapshots[index]
        routes = snapshot["routes"]
        label = f"Best plan snapshot · {snapshot['time']:.1f}s · {snapshot['distance']:,}"

    vehicles = list(range(1, len(routes) + 1))
    selected = st.multiselect(
        "Isolate vehicles",
        options=vehicles,
        default=vehicles,
        format_func=lambda value: f"Vehicle {value}",
    )
    st.caption(f"{label} · coordinates and route geometry from the uploaded instance.")
    st.plotly_chart(_map_figure(instance, routes, selected), use_container_width=True)


def _fleet_routes(instance: VRPInstance, result: SolveResult | None) -> None:
    if result is None or not result.validation.get("feasible"):
        st.info("A feasible plan is needed to display the fleet and route details.")
        return
    table = _route_data(instance, result, result.routes)
    st.dataframe(
        table,
        hide_index=True,
        use_container_width=True,
        column_config={
            "Utilization %": st.column_config.ProgressColumn(
                "Capacity utilization", min_value=0, max_value=100, format="%.1f%%"
            )
        },
    )
    if not table.empty and (table["Consolidation review"] == "Review").any():
        st.info("Routes below 60% utilization are flagged as consolidation candidates for managerial review.")
    figure = go.Figure(
        go.Bar(
            x=table["Vehicle"],
            y=table["Utilization %"],
            marker_color=[PALETTE[(int(v) - 1) % len(PALETTE)] for v in table["Vehicle"]],
            hovertemplate="Vehicle %{x}<br>Utilization %{y:.1f}%<extra></extra>",
        )
    )
    figure.add_hline(y=100, line_dash="dash", line_color="#D55E00", annotation_text="Capacity")
    figure.update_layout(
        template="plotly_white",
        height=350,
        xaxis_title="Vehicle",
        yaxis_title="Capacity utilization (%)",
        yaxis={"range": [0, max(110, float(table["Utilization %"].max()) + 5)]},
        margin={"l": 5, "r": 10, "t": 25, "b": 5},
    )
    st.plotly_chart(figure, use_container_width=True)
    csv_bytes = table.to_csv(index=False).encode("utf-8")
    solution_text = "\n".join(
        [f"Route #{index}: {' '.join(map(str, route))}" for index, route in enumerate(result.routes, 1)]
        + [f"Cost {result.distance}"]
    )
    downloads = st.columns(2)
    downloads[0].download_button(
        "Download route table · CSV",
        data=csv_bytes,
        file_name="routewise_routes.csv",
        mime="text/csv",
        use_container_width=True,
    )
    downloads[1].download_button(
        "Download route plan · SOL",
        data=solution_text.encode("utf-8"),
        file_name="routewise_solution.sol",
        mime="text/plain",
        use_container_width=True,
    )


def _scenario_comparison(instance: VRPInstance) -> None:
    benchmark: SolveResult | None = st.session_state.get("benchmark_result")
    saved: dict[str, SolveResult] = st.session_state.get("scenario_runs", {})
    if not saved:
        st.caption("Saved scenarios are held only in this browser session.")
        return
    rows = []
    if benchmark is not None:
        rows.append(
            {
                "Plan": "Benchmark",
                "Mode": benchmark.mode.title(),
                "Distance units": benchmark.distance,
                "Vehicles": benchmark.vehicles,
                "Feasible": bool(benchmark.validation.get("feasible")),
                "Time (s)": round(benchmark.elapsed, 2),
            }
        )
    for name, result in saved.items():
        rows.append(
            {
                "Plan": name,
                "Mode": result.mode.title(),
                "Distance units": result.distance,
                "Vehicles": result.vehicles,
                "Feasible": bool(result.validation.get("feasible")),
                "Time (s)": round(result.elapsed, 2),
            }
        )
    comparison = pd.DataFrame(rows)
    st.dataframe(comparison, hide_index=True, use_container_width=True)
    chart_data = comparison.dropna(subset=["Distance units"])
    if not chart_data.empty:
        figure = go.Figure()
        figure.add_bar(name="Distance", x=chart_data["Plan"], y=chart_data["Distance units"], marker_color="#0072B2")
        figure.add_bar(name="Vehicles", x=chart_data["Plan"], y=chart_data["Vehicles"], yaxis="y2", marker_color="#E69F00")
        figure.update_layout(
            barmode="group",
            template="plotly_white",
            height=390,
            yaxis={"title": "Distance units"},
            yaxis2={"title": "Vehicles", "overlaying": "y", "side": "right"},
            legend={"orientation": "h", "y": 1.1},
        )
        st.plotly_chart(figure, use_container_width=True)


def _scenario_lab(instance: VRPInstance) -> None:
    st.markdown("#### Model operating conditions separately from the benchmark")
    st.caption("Each solver invocation has its own hard maximum of 30 seconds; scenario runs never overwrite benchmark results.")
    with st.form("scenario_form"):
        name = st.text_input("Scenario name", value="Capacity & demand scenario")
        col1, col2 = st.columns(2)
        capacity_change = col1.slider("Capacity change (%)", -50, 100, 0, 5)
        demand_growth = col2.slider("Demand growth (%)", 0, 100, 0, 5)
        use_fleet_limit = st.checkbox("Apply a maximum fleet size")
        max_fleet = (
            st.number_input("Maximum vehicles", min_value=1, value=max(1, math.ceil(instance.total_demand / instance.capacity)))
            if use_fleet_limit
            else None
        )
        col3, col4 = st.columns(2)
        time_limit = col3.number_input("Time limit per run (seconds)", min_value=1, max_value=30, value=10, step=1)
        seed = col4.number_input("Random seed", min_value=0, value=42, step=1)
        run_scenario = st.form_submit_button("Run and save scenario", type="primary", use_container_width=True)
    if run_scenario:
        effective_capacity = max(1, round(instance.capacity * (1.0 + capacity_change / 100.0)))
        result = _run_solver(
            instance,
            time_limit=float(time_limit),
            seed=int(seed),
            capacity=effective_capacity,
            max_vehicles=int(max_fleet) if max_fleet is not None else None,
            demand_scale=1.0 + demand_growth / 100.0,
        )
        saved = st.session_state.get("scenario_runs", {})
        saved[name.strip() or f"Scenario {len(saved) + 1}"] = result
        st.session_state["scenario_runs"] = saved
        st.session_state["active_mode"] = "SCENARIO"
        st.rerun()

    st.markdown("##### Illustrative cost lens")
    st.caption("These are user-entered assumptions for comparison only; they do not change the distance objective.")
    lens_col1, lens_col2 = st.columns(2)
    distance_cost = lens_col1.number_input("Cost per distance unit", min_value=0.0, value=1.0, step=0.1)
    fixed_cost = lens_col2.number_input("Fixed cost per vehicle", min_value=0.0, value=0.0, step=100.0)
    benchmark = st.session_state.get("benchmark_result")
    saved: dict[str, SolveResult] = st.session_state.get("scenario_runs", {})
    if benchmark is not None and benchmark.distance is not None:
        st.metric(
            "Illustrative benchmark cost",
            f"{benchmark.distance * distance_cost + benchmark.vehicles * fixed_cost:,.2f}",
            help="Distance × entered rate + vehicles × entered fixed cost.",
        )
    for scenario_name, scenario in saved.items():
        if scenario.distance is not None:
            st.caption(
                f"{scenario_name}: "
                f"{scenario.distance * distance_cost + scenario.vehicles * fixed_cost:,.2f} assumed cost"
            )

    st.markdown("##### Fleet-size trade-off sweep")
    sweep_limit = st.number_input("Seconds per sweep run", min_value=1, max_value=30, value=3, step=1, key="fleet_sweep_time")
    if st.button("Run fleet-size sweep", use_container_width=True):
        lower = math.ceil(instance.total_demand / instance.capacity)
        fleet_values = sorted(set(max(1, lower + offset) for offset in (0, 2, 5)))
        for vehicle_count in fleet_values:
            result = _run_solver(
                instance,
                time_limit=float(sweep_limit),
                seed=42,
                capacity=instance.capacity,
                max_vehicles=vehicle_count,
            )
            st.session_state["scenario_runs"][f"Fleet ≤ {vehicle_count}"] = result
        st.session_state["active_mode"] = "SCENARIO"
        st.rerun()

    st.markdown("##### Capacity sensitivity sweep")
    if st.button("Run capacity sensitivity sweep", use_container_width=True):
        for change in (-10, 0, 10):
            changed_capacity = max(1, round(instance.capacity * (1.0 + change / 100.0)))
            result = _run_solver(
                instance,
                time_limit=float(sweep_limit),
                seed=42,
                capacity=changed_capacity,
            )
            st.session_state["scenario_runs"][f"Capacity {change:+d}%"] = result
        st.session_state["active_mode"] = "SCENARIO"
        st.rerun()
    _scenario_comparison(instance)


def _algorithm_insights(instance: VRPInstance, result: SolveResult | None) -> None:
    if result is None:
        st.info("Run an optimization to inspect constructions and convergence.")
        return
    if result.convergence_history:
        history = pd.DataFrame(result.convergence_history, columns=["Elapsed seconds", "Best distance"])
        figure = go.Figure()
        figure.add_trace(
            go.Scatter(
                x=history["Elapsed seconds"],
                y=history["Best distance"],
                mode="lines+markers",
                line={"color": "#0072B2", "width": 3},
                marker={"size": 6},
                name="Best feasible incumbent",
            )
        )
        if result.best_found_at is not None:
            figure.add_vline(x=result.best_found_at, line_dash="dot", line_color="#009E73", annotation_text="Best found")
        if result.construction_costs:
            construction_time = min(float(row["elapsed"]) for row in result.construction_costs)
            figure.add_vline(x=construction_time, line_dash="dot", line_color="#E69F00", annotation_text="Construction")
        figure.add_vline(x=result.elapsed, line_dash="dash", line_color="#D55E00", annotation_text="Deadline")
        reference = st.number_input(
            "Reference objective for chart (optional)",
            min_value=0.0,
            value=0.0,
            step=100.0,
            key="insights_reference",
        )
        if reference > 0:
            figure.add_hline(y=reference, line_dash="dash", line_color="#8A6D3B", annotation_text="User reference")
            if result.distance is not None:
                gap = (result.distance - reference) / reference * 100.0
                st.metric("Gap to entered reference", f"{gap:.2f}%")
        figure.update_layout(
            template="plotly_white",
            height=400,
            xaxis_title="Elapsed optimization time (s)",
            yaxis_title="Total distance units",
            margin={"l": 10, "r": 10, "t": 25, "b": 10},
        )
        st.plotly_chart(figure, use_container_width=True)
    constructions = pd.DataFrame(result.construction_costs)
    if not constructions.empty:
        st.markdown("##### Construction comparison")
        st.dataframe(constructions, hide_index=True, use_container_width=True)
        chart = go.Figure(
            go.Bar(
                x=[
                    f"{row['method']} λ={row['lambda']}"
                    if row["lambda"] is not None
                    else row["method"]
                    for row in result.construction_costs
                ],
                y=[row["distance"] for row in result.construction_costs],
                marker_color="#009E73",
            )
        )
        chart.update_layout(template="plotly_white", height=330, xaxis_title="Construction", yaxis_title="Distance units")
        st.plotly_chart(chart, use_container_width=True)
    iterations_per_second = result.iterations / result.elapsed if result.elapsed else 0.0
    st.metric("Search iterations", f"{result.iterations:,}", f"{iterations_per_second:,.1f} iterations/s")


def _about() -> None:
    st.markdown(
        """
        ### Method and operating contract
        The capacitated vehicle routing problem assigns each customer to exactly one depot-based route while respecting vehicle capacity and minimizing total travel distance.

        - **Distance:** `EUC_2D`; each edge is independently rounded with `floor(sqrt(dx² + dy²) + 0.5)` and the integer edges are summed, including both depot legs.
        - **Construction:** multi-start parallel Clarke–Wright savings and a polar-angle sweep.
        - **Improvement:** granular capacity-aware 2-opt, Or-opt, relocate, swap, 2-opt*, and short cross-exchange neighborhoods.
        - **Diversification:** ruin-and-recreate with randomized insertion orders, simulated-annealing acceptance, and route-elimination attempts.
        - **Reproducibility:** default seed 42, fresh solve from uploaded data, and the same `cvrp.solve` implementation is used by the local CLI and app.
        - **Validation:** a separate validator recomputes coverage, depot placement, loads, and integer edge distances directly from the parsed input before a plan can be called feasible.
        - **Limitations:** this is a heuristic, not a proof of optimality. Failure to find a feasible solution within the time/fleet limits is not proof of infeasibility.

        Scenario analyses are kept separate from the original-capacity benchmark. Cost-per-distance and fixed-vehicle cost lenses are illustrative user assumptions and do not alter the routing objective.
        """
    )


def main() -> None:
    st.set_page_config(
        page_title="RouteWise · Fleet Routing",
        page_icon="↗",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _init_state()
    st.markdown(
        """
        <style>
        .block-container {padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1500px;}
        .routewise-kicker {color:#0C8A87; text-transform:uppercase; letter-spacing:.14em;
          font-size:.72rem; font-weight:800; margin:0 0 .45rem 0;}
        .routewise-title {font-size:2.35rem; line-height:1.08; letter-spacing:-.04em;
          font-weight:800; color:#17263C; margin:0;}
        .routewise-subtitle {color:#5C6B7E; font-size:1.02rem; margin:.45rem 0 0 0;}
        .mode-pill {display:inline-block; padding:.38rem .72rem; border-radius:999px;
          background:#E4F4F2; color:#08746F; font-size:.72rem; font-weight:800;
          letter-spacing:.08em; border:1px solid #BCE4DF;}
        div[data-testid="stMetric"] {background:white; border:1px solid #E5EBF2;
          border-radius:12px; padding:14px 16px; box-shadow:0 3px 12px rgba(20,40,70,.035);}
        div[data-testid="stTabs"] button {font-weight:650;}
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown('<p class="routewise-kicker">Operations research · route intelligence</p>', unsafe_allow_html=True)
    badge = st.session_state.get("active_mode", "BENCHMARK")
    st.markdown(
        f'<div style="display:flex;justify-content:space-between;align-items:end;gap:1rem">'
        f'<div><h1 class="routewise-title">RouteWise — Fleet Routing Decision Support</h1>'
        f'<p class="routewise-subtitle">Turn customer demand and coordinates into practical, capacity-aware route plans.</p></div>'
        f'<span class="mode-pill">{badge}</span></div>',
        unsafe_allow_html=True,
    )
    st.divider()

    uploaded = st.file_uploader(
        "Upload a compatible CVRP `.vrp` file",
        type=["vrp"],
        help="Standard EUC_2D CVRP with coordinates, demands, one depot and vehicle capacity. Processed in memory for this session.",
        key="vrp_uploader",
    )
    if uploaded is None:
        if st.session_state.get("upload_identity") is not None:
            _clear_analysis()
        st.info("Upload a `.vrp` file to inspect its depot, customers and capacity before optimization.")
        st.caption("Public classroom app — do not upload confidential or personally identifying data.")
        st.markdown(
            """
            <div style="padding:1.1rem 1.25rem;border:1px solid #DDE7EE;border-radius:14px;background:#FFFFFF">
              <b>One upload. One isolated analysis.</b><br>
              <span style="color:#5C6B7E">Files are parsed in memory, are not written to disk, and are not shared between browser sessions.</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    raw_bytes = uploaded.getvalue()
    upload_identity = f"{uploaded.name}:{hashlib.sha256(raw_bytes).hexdigest()}"
    if upload_identity != st.session_state.get("upload_identity"):
        st.session_state["benchmark_result"] = None
        st.session_state["scenario_runs"] = {}
        for key in ("snapshot_index", "map_result_choice", "fleet_result_choice", "insights_result_choice"):
            st.session_state.pop(key, None)
        try:
            text = raw_bytes.decode("utf-8-sig")
            instance = parse_vrp_text(text, uploaded.name)
        except (UnicodeError, ValueError) as exc:
            st.session_state["instance"] = None
            st.session_state["upload_identity"] = upload_identity
            st.error(f"Could not read this CVRP file: {exc}")
            st.caption("Check the standard sections, node IDs, EUC_2D edge type and capacity values.")
            return
        st.session_state["instance"] = instance
        st.session_state["upload_identity"] = upload_identity
        st.session_state["upload_name"] = uploaded.name
        st.session_state["active_mode"] = "BENCHMARK"

    instance = st.session_state.get("instance")
    if instance is None:
        st.error("No valid instance is loaded. Remove the file or upload a corrected `.vrp` file.")
        return
    st.caption(
        f"Loaded **{st.session_state.get('upload_name', uploaded.name)}** · "
        f"{len(instance.customers):,} customers · node IDs preserved · "
        f"{instance.edge_weight_type} · session-isolated, in-memory input"
    )
    tabs = st.tabs(
        [
            "Overview",
            "Route Map",
            "Fleet & Routes",
            "Scenario Lab",
            "Algorithm Insights",
            "About & Method",
        ]
    )
    benchmark_result: SolveResult | None = st.session_state.get("benchmark_result")
    with tabs[0]:
        _overview(instance, benchmark_result)
    with tabs[1]:
        result_for_map = benchmark_result
        saved_scenarios: dict[str, SolveResult] = st.session_state.get("scenario_runs", {})
        if saved_scenarios:
            names = list(saved_scenarios)
            chosen = st.selectbox("Route plan", ["Benchmark"] + names, key="map_result_choice")
            if chosen != "Benchmark":
                result_for_map = saved_scenarios[chosen]
        _route_map(instance, result_for_map)
    with tabs[2]:
        result_for_fleet = benchmark_result
        saved_scenarios = st.session_state.get("scenario_runs", {})
        if saved_scenarios:
            names = list(saved_scenarios)
            chosen = st.selectbox("Fleet plan", ["Benchmark"] + names, key="fleet_result_choice")
            if chosen != "Benchmark":
                result_for_fleet = saved_scenarios[chosen]
        _fleet_routes(instance, result_for_fleet)
    with tabs[3]:
        _scenario_lab(instance)
    with tabs[4]:
        result_for_insights = benchmark_result
        saved_scenarios = st.session_state.get("scenario_runs", {})
        if saved_scenarios:
            names = list(saved_scenarios)
            chosen = st.selectbox("Run to inspect", ["Benchmark"] + names, key="insights_result_choice")
            if chosen != "Benchmark":
                result_for_insights = saved_scenarios[chosen]
        _algorithm_insights(instance, result_for_insights)
    with tabs[5]:
        _about()


if __name__ == "__main__":
    main()
