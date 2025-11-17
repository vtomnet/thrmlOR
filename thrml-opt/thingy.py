import os
os.environ['JAX_PLATFORM_NAME'] = 'cpu'

from thrml.pgm import CategoricalNode
import jax.numpy as jnp
import numpy as np
from typing import List, Callable, Tuple, Optional, Dict
from thrml.block_management import Block
from thrml.block_sampling import BlockGibbsSpec, SamplingSchedule, sample_states
from thrml.models.discrete_ebm import CategoricalEBMFactor, CategoricalGibbsConditional
from thrml.factor import FactorSamplingProgram
import jax
import random
import time
from rich.console import Console
from rich.table import Table


# CONSTRAINT-BASED OPTIMIZATION FOR DISCRETE VARIABLES
# 
# h_i(x) <= 0  : inequality constraints
# g_j(x) = 0   : equality constraints  
# f(x)         : objective to minimize
#
# Strategy: Convert to energy-based model where:
#   E(x) = f(x) + penalty_ineq * sum_i max(0, h_i(x))^2 
#                + penalty_eq * sum_j |g_j(x)|^2
#
# Lower energy = better solution


def _prng_key(seed: int):
    return jax.random.key(seed) if hasattr(jax.random, "key") else jax.random.PRNGKey(seed)


def solve(
    num_variables: int,
    num_states: int,  # each variable can take values 0..num_states-1
    hx: List[Callable[[np.ndarray], float]] = None,  # inequality constraints
    gx: List[Callable[[np.ndarray], float]] = None,  # equality constraints
    f: Callable[[np.ndarray], float] = None,  # objective function
    # Optional structure/speed hints:
    edge_list: Optional[List[Tuple[int, int]]] = None,  # restrict pairwise interactions to these edges
    clamp_values: Optional[Dict[int, int]] = None,      # map var index -> fixed state (0..num_states-1)
    same_value_penalty: Optional[float] = None,         # if set, directly build pairwise factor with this diagonal weight and skip energy-based pairwise derivation
    penalty_ineq: float = 100.0,
    penalty_eq: float = 100.0,
    steps_per_sample: int = 12,
    samples_per_iter: int = 2048,
    n_restarts: int = 5,
    rng_seed: Optional[int] = None,
    print_metrics: bool = True,
) -> Tuple[Tuple[int, ...], float]:
    """
    Solve a discrete optimization problem with arbitrary constraints.
    
    Args:
        num_variables: Number of decision variables
        num_states: Number of states each variable can take (0..num_states-1)
        hx: List of inequality constraint functions (h(x) <= 0)
        gx: List of equality constraint functions (g(x) = 0)
        f: Objective function to minimize
        penalty_ineq: Penalty weight for inequality constraint violations
        penalty_eq: Penalty weight for equality constraint violations
        steps_per_sample: MCMC steps between samples
        samples_per_iter: Number of samples per restart
        n_restarts: Number of random restarts
        rng_seed: Random seed (optional)
        print_metrics: If True, print a metrics summary with timing info
        
    Returns:
        (best_assignment, best_energy)
        
    Example:
        # Minimize x[0]^2 + x[1]^2 subject to x[0] + x[1] >= 5
        def objective(x):
            return x[0]**2 + x[1]**2
        
        def constraint(x):
            return 5 - x[0] - x[1]  # h(x) <= 0  =>  5 - x[0] - x[1] <= 0
        
        best, energy = solve(
            num_variables=2,
            num_states=10,  # each var in {0,1,...,9}
            hx=[constraint],
            f=objective
        )
    """
    hx = hx or []
    gx = gx or []
    
    # Build variables and (optionally) clamp given values
    nodes = [CategoricalNode() for _ in range(num_variables)]
    clamp_values = clamp_values or {}
    free_nodes = [nodes[i] for i in range(num_variables) if i not in clamp_values]
    clamped_nodes = [nodes[i] for i in range(num_variables) if i in clamp_values]
    free_blocks = [Block([n]) for n in free_nodes]
    clamped_blocks = [Block(clamped_nodes)] if clamped_nodes else []
    # Build interaction edges (sparse if provided)
    if edge_list is not None:
        edges = [(int(i), int(j)) for (i, j) in edge_list]
    else:
        edges = [(i, j) for i in range(num_variables) for j in range(i + 1, num_variables)]
    u_nodes = [nodes[i] for (i, j) in edges] if edges else []
    v_nodes = [nodes[j] for (i, j) in edges] if edges else []
    
    # Timing and profiling accumulators
    t_total_start = time.perf_counter()
    metrics = {}
    energy_eval_count = 0
    energy_time_accum = 0.0
    
    def compute_energy(x: np.ndarray) -> float:
        """Compute total energy for assignment x from objective and constraints."""
        nonlocal energy_eval_count, energy_time_accum
        t0 = time.perf_counter()
        try:
            energy = 0.0
            if f is not None:
                energy += float(f(x))
            for h_func in hx:
                violation = max(0.0, float(h_func(x)))
                energy += penalty_ineq * violation**2
            for g_func in gx:
                deviation = float(g_func(x))
                energy += penalty_eq * deviation**2
            return energy
        finally:
            dt = time.perf_counter() - t0
            energy_time_accum += dt
            energy_eval_count += 1
    
    # Compile additive energies into THRML weights derived from f/h/g
    factors = []
    
    # Derive a second-order approximation:
    #   phi_i(s)   = E(x_i=s, x_-i=baseline) - E0
    #   phi_ij(si,sj) = E(x_i=s, x_j=t, x_-{i,j}=baseline) - E0 - phi_i(s) - phi_j(t)
    # We then set weights = -phi to bias the sampler toward low energy.
    t_weights_start = time.perf_counter()
    energy_count_before_weights = energy_eval_count
    energy_time_before_weights = energy_time_accum
    baseline = np.zeros(num_variables, dtype=np.int32)
    # Pre-fill baseline with clamped assignments if any (so unary energies reference the clamped context)
    if clamp_values:
        for idx, val in clamp_values.items():
            baseline[idx] = int(val)
    E0 = compute_energy(baseline) if (f or hx or gx) else 0.0
    
    # Unary terms
    Wu = np.zeros((num_variables, num_states), dtype=np.float32)
    for i in range(num_variables):
        for s in range(num_states):
            x = baseline.copy()
            x[i] = s
            Wu[i, s] = float(compute_energy(x) - E0) if (f or hx or gx) else 0.0
    if num_variables > 0:
        weights_unary = jnp.array(-Wu, dtype=jnp.float32)
        factors.append(CategoricalEBMFactor([Block(nodes)], weights_unary))
    
    # Pairwise terms
    if edges:
        if same_value_penalty is not None:
            # Build pairwise "not-equal" penalties without expensive energy evaluations
            diag = jnp.eye(num_states, dtype=jnp.float32)
            weights_pairwise = (same_value_penalty) * jnp.broadcast_to(diag, (len(edges), num_states, num_states))
            factors.append(CategoricalEBMFactor([Block(u_nodes), Block(v_nodes)], weights_pairwise))
        else:
            # Derive pairwise weights from energy differences (generic, but slower)
            E = len(edges)
            Wp = np.zeros((E, num_states, num_states), dtype=np.float32)
            for e_idx, (i, j) in enumerate(edges):
                for si in range(num_states):
                    for sj in range(num_states):
                        x = baseline.copy()
                        x[i] = si
                        x[j] = sj
                        Wp[e_idx, si, sj] = float(compute_energy(x) - E0 - Wu[i, si] - Wu[j, sj])
            weights_pairwise = jnp.array(-Wp, dtype=jnp.float32)
            factors.append(CategoricalEBMFactor([Block(u_nodes), Block(v_nodes)], weights_pairwise))
    t_weights_end = time.perf_counter()
    metrics["weights_derivation_time_s"] = t_weights_end - t_weights_start
    metrics["weights_energy_eval_count"] = energy_eval_count - energy_count_before_weights
    metrics["weights_energy_eval_time_s"] = energy_time_accum - energy_time_before_weights
    
    gibbs_spec = BlockGibbsSpec(free_blocks, clamped_blocks)
    sampler = CategoricalGibbsConditional(num_states)
    samplers = [sampler for _ in free_blocks]
    
    t_build_start = time.perf_counter()
    program = FactorSamplingProgram(
        gibbs_spec=gibbs_spec,
        samplers=samplers,
        factors=factors,
        other_interaction_groups=[],
    )
    t_build_end = time.perf_counter()
    metrics["program_build_time_s"] = t_build_end - t_build_start
    
    nodes_to_sample = [Block(free_nodes)] if free_nodes else []
    
    # Sampling and scoring loop
    schedule = SamplingSchedule(n_warmup=0, n_samples=samples_per_iter, steps_per_sample=steps_per_sample)
    best_energy = float('inf')
    best_assignment = None
    
    base_seed = int(rng_seed) if rng_seed is not None else random.randint(0, 10**9)
    
    for r in range(max(1, n_restarts)):
        init_state_free = [
            jnp.array([random.randint(0, num_states - 1)], dtype=jnp.uint8)
            for _ in free_blocks
        ]
        key = _prng_key(base_seed + r)
        
        # Sample timing
        t_sample_start = time.perf_counter()
        samples_list = sample_states(
            key=key,
            program=program,
            schedule=schedule,
            init_state_free=init_state_free,
            state_clamp=[jnp.array([clamp_values[i] for i in range(num_variables) if i in clamp_values], dtype=jnp.uint8)] if clamped_blocks else [],
            nodes_to_sample=nodes_to_sample,
        )
        samples_jax = samples_list[0]
        samples_jax.block_until_ready()
        t_sample_end = time.perf_counter()
        metrics["sampling_time_s"] = metrics.get("sampling_time_s", 0.0) + (t_sample_end - t_sample_start)
        
        # Array conversion timing
        t_conversion_start = time.perf_counter()
        batch_samples = np.array(samples_jax, dtype=np.int32)
        t_conversion_end = time.perf_counter()
        metrics["conversion_time_s"] = metrics.get("conversion_time_s", 0.0) + (t_conversion_end - t_conversion_start)
        
        # Score each sample
        t_scoring_start = time.perf_counter()
        energy_count_before_scoring = energy_eval_count
        energy_time_before_scoring = energy_time_accum
        found_optimal = False
        # Choose scoring method
        use_conflict_score = (f is None and not hx and not gx and same_value_penalty is not None and edges)
        # Precompute free indices if needed
        free_indices = [idx for idx in range(num_variables) if idx not in clamp_values] if clamped_blocks else None
        for i in range(batch_samples.shape[0]):
            # Reconstruct full assignment
            if clamped_blocks:
                x_eval = np.array(baseline, dtype=np.int32)
                for k, idx in enumerate(free_indices):
                    x_eval[idx] = int(batch_samples[i, k])
            else:
                x_eval = np.array(batch_samples[i], dtype=np.int32)
            if use_conflict_score:
                # Count equalities on provided edges as "energy"
                conf = 0
                for (a, b) in edges:
                    if x_eval[a] == x_eval[b]:
                        conf += 1
                energy = float(conf)
            else:
                energy = compute_energy(x_eval)
            if energy < best_energy:
                best_energy = energy
                best_assignment = tuple(int(v) for v in x_eval.tolist())
            if use_conflict_score and best_energy == 0.0:
                found_optimal = True
                break
        t_scoring_end = time.perf_counter()
        metrics["scoring_time_s"] = metrics.get("scoring_time_s", 0.0) + (t_scoring_end - t_scoring_start)
        metrics["scoring_energy_eval_count"] = metrics.get("scoring_energy_eval_count", 0) + (energy_eval_count - energy_count_before_scoring)
        metrics["scoring_energy_eval_time_s"] = metrics.get("scoring_energy_eval_time_s", 0.0) + (energy_time_accum - energy_time_before_scoring)
        metrics["samples_scored"] = metrics.get("samples_scored", 0) + int(batch_samples.shape[0])
        metrics["restarts"] = metrics.get("restarts", 0) + 1
        if found_optimal:
            break
    
    if best_assignment is None:
        best_assignment = tuple(0 for _ in range(num_variables))
        best_energy = float('inf')
    
    metrics["energy_eval_count_total"] = energy_eval_count
    metrics["energy_eval_time_total_s"] = energy_time_accum
    metrics["total_time_s"] = time.perf_counter() - t_total_start
    
    if print_metrics:
        console = Console()
        table = Table(title="[bold cyan]Timing Breakdown[/bold cyan]", show_header=True, header_style="bold magenta")
        table.add_column("Phase", style="cyan", width=30)
        table.add_column("Time (s)", justify="right", style="green")
        table.add_column("% of Total", justify="right", style="yellow")
        
        total = metrics['total_time_s']
        weights_time = metrics['weights_derivation_time_s']
        build_time = metrics['program_build_time_s']
        sampling_time = metrics.get('sampling_time_s', 0.0)
        conversion_time = metrics.get('conversion_time_s', 0.0)
        scoring_time = metrics.get('scoring_time_s', 0.0)
        
        # Calculate unaccounted overhead time
        accounted_time = weights_time + build_time + sampling_time + conversion_time + scoring_time
        other_time = total - accounted_time
        
        table.add_row(
            "Weights Derivation",
            f"{weights_time:.6f}",
            f"{100 * weights_time / total:.1f}%"
        )
        table.add_row(
            "Program Build",
            f"{build_time:.6f}",
            f"{100 * build_time / total:.1f}%"
        )
        table.add_row(
            "Sampling",
            f"{sampling_time:.6f}",
            f"{100 * sampling_time / total:.1f}%"
        )
        table.add_row(
            "Array Conversion",
            f"{conversion_time:.6f}",
            f"{100 * conversion_time / total:.1f}%"
        )
        table.add_row(
            "Scoring",
            f"{scoring_time:.6f}",
            f"{100 * scoring_time / total:.1f}%"
        )
        table.add_row(
            "Other/Overhead",
            f"{other_time:.6f}",
            f"{100 * other_time / total:.1f}%"
        )
        table.add_row(
            "[bold]Total[/bold]",
            f"[bold]{total:.6f}[/bold]",
            "[bold]100.0%[/bold]"
        )
        
        console.print(table)
    
    return best_assignment, best_energy


if __name__ == "__main__":
    
    def objective(x):
        return x[0]**2 + x[1]**2
    
    def constraint_h(x):
        return 5 - x[0] - x[1] # should be <= 0
    
    def constraint_g(x):
        return x[0] - x[1] # should be 0
    
    best, energy = solve(
        num_variables=2,
        num_states=10,
        hx=[constraint_h],
        gx=[constraint_g],
        f=objective,
        penalty_ineq=50.0,
        n_restarts=5,
        samples_per_iter=1024,
        rng_seed=42
    )
    
    print(f"Best solution: x = {best}")
    print(f"Energy: {energy:.2f}")
    print(f"Objective value: {objective(np.array(best))}")
    print(f"Constraint value: {constraint_h(np.array(best))} (should be <= 0)")
    print(f"Constraint satisfied: {constraint_h(np.array(best)) <= 0}")
    print(f"Constraint value: {constraint_g(np.array(best))} (should be 0)")
    print(f"Constraint satisfied: {constraint_g(np.array(best)) == 0}")
