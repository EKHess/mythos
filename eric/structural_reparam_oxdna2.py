"""Fit oxDNA2 to structural targets and persistence length.

Two systems are simulated with oxDNA and fitted together with DiffTRe:

- structural: your DNA duplex. Diameter, pitch, rise, and RMSE to a PDB structure.
- mechanical: a long duplex (60 bp by default). Persistence length.

Simplified from examples/full_reparam_oxdna1.py on upstream/full-reparam-script-oxdna1, and moved
from oxDNA1 to oxDNA2.

Needs this repo's mythos, not a separately installed copy: run `pip install -e .` once, or put
PYTHONPATH="$PWD" in front of the commands below.

Usage, from the repo root:
    python eric/structural_reparam_oxdna2.py --dump-config my_system.json
    # edit the targets in my_system.json, then:
    python eric/structural_reparam_oxdna2.py --system-dir <oxDNA dir> --pdb <file.pdb> \
        --oxdna-source ~/software/oxDNA --config my_system.json
"""

import argparse
import copy
import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import jax_md
import mythos.energy.dna2 as dna2_energy
import numpy as np
import optax
import ray
from mythos.energy.base import EnergyFunction
from mythos.input import oxdna_input, topology, trajectory
from mythos.observables.base import get_duplex_quartets
from mythos.observables.diameter import Diameter
from mythos.observables.persistence_length import PersistenceLength
from mythos.observables.pitch import PitchAngle
from mythos.observables.rise import Rise
from mythos.observables.rmse import RMSE
from mythos.optimization.objective import DiffTReObjective
from mythos.optimization.optimization import Optimizer, RayOptimizer
from mythos.simulators.io import SimulatorTrajectory
from mythos.simulators.oxdna import oxDNASimulator
from mythos.simulators.oxdna.utils import DEFAULT_OXDNA_VARIABLE_MAPPER
from mythos.ui.loggers.console import ConsoleLogger
from mythos.ui.loggers.disk import FileLogger
from mythos.ui.loggers.logger import Logger
from mythos.ui.loggers.multilogger import MultiLogger
from mythos.utils.constants import NUCLEOTIDES_IDX
from mythos.utils.types import Params, oxDNAFormat
from mythos.utils.units import NM_PER_OXDNA_LENGTH, get_kt_from_string
from oxDNA_analysis_tools.PDB_oxDNA import PDB_oxDNA

jax.config.update("jax_enable_x64", val=True)
jax.config.update("jax_platforms", "cpu")  # the systems are small, and a GPU would be reserved for nothing
LOGGER = logging.getLogger("structural_reparam")

# Starting values only. Override any of them with --config. Sampling, dt, learning rate and resampling follow the
# pitch and persistence length fits in Krueger et al., PNAS 2026 (doi:10.1073/pnas.2508255123).
DEFAULT_CONFIG: dict[str, Any] = {
    "structural": {
        "temperature": "300K",
        "salt_concentration": 0.5,  # molar
        "dt": 0.005,  # oxDNA time units
        "n_replicas": 10,
        "n_steps": 250_000,
        "snapshot_interval": 1_000,
        "targets": {"diameter": 20.0, "pitch": 10.5, "rise": 3.4, "rmse": 0.0},
        "weights": {"diameter": 1.0, "pitch": 1.0, "rise": 1.0, "rmse": 1.0},
    },
    "mechanical": {
        "system_dir": "data/templates/simple-helix-60bp",
        "truncate": 40,  # longest separation (in base pairs) used in the persistence length fit
        "temperature": "300K",
        "salt_concentration": 0.5,  # molar
        "dt": 0.005,  # oxDNA time units
        "n_replicas": 64,
        "n_steps": 2_500_000,
        "snapshot_interval": 10_000,
        "targets": {"persistence_length": 50.0},
        "weights": {"persistence_length": 1.0},
    },
    "optimization": {
        "learning_rate": 1e-3,
        "opt_steps": 100,
        "n_equilibration_steps": 20,  # snapshots dropped from the start of each trajectory
        "min_n_eff_factor": 0.95,
        "max_valid_opt_steps": 5,
    },
}
UNITS = {"diameter": "Angstrom", "pitch": "bp/turn", "rise": "Angstrom", "rmse": "Angstrom", "persistence_length": "nm"}

# The diameter observable adds the backbone excluded volume. It is held at the oxDNA2 default so the
# fit cannot reach the target just by redefining the width of a backbone site.
SIGMA_BACKBONE = 0.70
MAX_PAIR_DISTANCE = 2.5  # oxDNA lengths. Paired nucleotides sit about 1.2 apart.

# oxDNA uses one set of constants for each of these pairs of angles, read from the second name, while
# mythos has separate parameters for each. They must stay equal or the simulation and the energy
# function describe different models.
TIED_PARAMS = {
    f"{kind}_{follower}": f"{kind}_{leader}"
    for kind in ("a", "theta0", "delta_theta_star")
    for follower, leader in (
        ("stack_6", "stack_5"),
        ("hb_3", "hb_2"),
        ("hb_8", "hb_7"),
        ("cross_3", "cross_2"),
        ("cross_8", "cross_7"),
        ("coax_6", "coax_5"),
    )
}
# mythos measures this angle as pi minus oxDNA's, so it moves opposite to theta0_hb_7. (The same is true
# for cross stacking, but that term is symmetric about pi / 2.)
MIRRORED_PARAMS = {"theta0_hb_8"}
# mythos writes the new FENE_DELTA2 to oxDNA's model.h and then the original value after it, so a
# change to this parameter never reaches the simulation.
NOT_APPLIED = {"delta_backbone"}

# (trajectory, weights) -> reweighted average of an observable
MeasureFn = Callable[[SimulatorTrajectory, jnp.ndarray], jnp.ndarray]


def merge_config(base: dict[str, Any], overrides: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Return base updated with overrides, rejecting keys that base does not have."""
    merged = copy.deepcopy(base)
    for key, value in overrides.items():
        if key not in base:
            raise ValueError(f"Unknown config key '{prefix}{key}'. Valid keys: {sorted(base)}")
        if isinstance(base[key], dict) != isinstance(value, dict):
            raise ValueError(f"Config key '{prefix}{key}' should look like: {json.dumps(base[key])}")
        merged[key] = merge_config(base[key], value, f"{prefix}{key}.") if isinstance(value, dict) else value
    return merged


def load_duplex(
    system_dir: Path, system_config: dict[str, Any]
) -> tuple[topology.Topology, jnp.ndarray, EnergyFunction]:
    """Load an oxDNA duplex: its topology, box size and oxDNA2 energy function."""
    inputs = oxdna_input.read_input_dir(system_dir)
    top = inputs.topology
    seq = np.asarray(top.seq)
    # A=0, C=1, G=2, T=3, so the indices of a Watson-Crick pair sum to 3
    if len(top.strand_counts) != 2 or top.strand_counts[0] != top.strand_counts[1] or np.any(seq + seq[::-1] != 3):  # noqa: PLR2004
        raise ValueError(f"{system_dir} must hold two fully complementary strands of equal length.")

    energy_fn = dna2_energy.create_default_energy_fn(
        topology=top, displacement_fn=jax_md.space.periodic(inputs.box_size)[0]
    ).with_params(kt=get_kt_from_string(system_config["temperature"]), salt_conc=system_config["salt_concentration"])
    return top, inputs.box_size, energy_fn


def fittable_params(energy_fn: EnergyFunction) -> Params:
    """Return the oxDNA2 parameters whose changes reach the simulation.

    The others (Debye-Hueckel constants, FENE range and caps) keep their defaults. Fitting them would
    change the energy function but not the simulation.
    """
    reaches_oxdna = set(DEFAULT_OXDNA_VARIABLE_MAPPER) - NOT_APPLIED
    params = {name: value for name, value in energy_fn.opt_params().items() if name in reaches_oxdna}
    if unequal := [name for name, leader in TIED_PARAMS.items() if params[name] != params[leader]]:
        raise ValueError(f"Tied parameters must start out equal: {unequal}")
    return params


def tie_gradients(grads: Params) -> Params:
    """Give tied parameters their combined gradient, so that they get the same (or mirrored) update."""
    tied = dict(grads)
    for name, leader in TIED_PARAMS.items():
        if name in grads:
            sign = -1 if name in MIRRORED_PARAMS else 1
            tied[leader] = grads[leader] + sign * grads[name]
            tied[name] = sign * tied[leader]
    return tied


def read_initial_state(system_dir: Path) -> jax_md.rigid_body.RigidBody:
    """Read the starting configuration, in mythos's 3'->5' order."""
    config = oxdna_input.read(system_dir / "input")
    top, fmt = topology.from_oxdna_file(system_dir / config["topology"], return_format=True)
    conf = trajectory.from_file(system_dir / config["conf_file"], top.strand_counts, is_5p_3p=(fmt == oxDNAFormat.NEW))
    return conf.slice(slice(0, 1)).state_rigid_body


def check_strands_together(system_dir: Path) -> None:
    """Check that the strands start in the same periodic image.

    Rise, pitch, persistence length and RMSE use raw coordinates, so they are wrong if one strand
    is stored a box length away from the other.
    """
    center = np.asarray(read_initial_state(system_dir).center[0])
    pair_distance = np.median(np.linalg.norm(center - center[::-1], axis=1))
    if pair_distance > MAX_PAIR_DISTANCE:
        raise ValueError(
            f"Paired nucleotides in {system_dir} are {pair_distance:.1f} oxDNA lengths apart (expected about 1.2). "
            "The strands are not paired antiparallel, or are stored in different periodic images."
        )


def load_pdb_reference(
    pdb_path: Path, top: topology.Topology, initial_state: jax_md.rigid_body.RigidBody, transform_fn: Callable
) -> jax_md.rigid_body.RigidBody:
    """Convert a PDB duplex to an oxDNA reference with the simulated system's nucleotide order."""
    confs, systems = PDB_oxDNA(pdb_path.read_text())
    if not confs:
        raise ValueError(f"No DNA found in {pdb_path}.")
    if len(confs) > 1:
        LOGGER.warning("%s has %d models, using the first.", pdb_path, len(confs))

    strands = systems[0].strands
    if len(strands) != 2 or any(strand.type != "DNA" for strand in strands):  # noqa: PLR2004
        raise ValueError(f"{pdb_path} must hold exactly two DNA strands, found {[s.type for s in strands]}.")

    # PDB strands run 5'->3', mythos stores them 3'->5'
    strands = [list(strand.monomers)[::-1] for strand in strands]
    names = {index: base for base, index in NUCLEOTIDES_IDX.items() if base != "U"}
    system_seq = "".join(names[int(i)] for i in top.seq)
    start = SimulatorTrajectory.from_rigid_body(initial_state)

    # Either PDB strand may come first in the simulated system. Self-complementary DNA matches both
    # ways round, in which case take the one closer to the starting configuration.
    candidates = []
    for order in (strands, strands[::-1]):
        monomers = [m for strand in order for m in strand]
        if "".join(m.btype for m in monomers) != system_seq or len(order[0]) != top.strand_counts[0]:
            continue
        state = np.array([[*m.pos, *m.a1, *m.a3, *np.zeros(6)] for m in monomers], dtype=np.float64)
        reference = trajectory.NucleotideState(array=state).to_rigid_body()
        rmse = float(RMSE(rigid_body_transform_fn=transform_fn, target_state=reference)(start)[0])
        candidates.append((rmse, reference))

    if not candidates:
        n = int(top.strand_counts[0])
        raise ValueError(
            "The PDB and the simulated system have different sequences (5'->3'):\n"
            f"  PDB:       {' / '.join(''.join(m.btype for m in s[::-1]) for s in strands)}\n"
            f"  simulated: {system_seq[:n][::-1]} / {system_seq[n:][::-1]}"
        )
    rmse, reference = min(candidates, key=lambda c: c[0])
    LOGGER.info("RMSE between the starting configuration and the PDB: %.2f Angstrom", rmse)
    return reference


def structural_measures(
    top: topology.Topology, box: jnp.ndarray, transform_fn: Callable, reference: jax_md.rigid_body.RigidBody | None
) -> dict[str, MeasureFn]:
    """Build the structural observables. RMSE is left out when there is no reference."""
    displacement_fn = jax_md.space.periodic(box)[0]
    quartets = get_duplex_quartets(top.n_nucleotides // 2)
    # Each quartet is two adjacent base pairs, so these are all the base pairs in order
    base_pairs = jnp.concatenate([quartets[:, 0], quartets[-1:, 1]])

    diameter = Diameter(
        rigid_body_transform_fn=transform_fn, h_bonded_base_pairs=base_pairs, displacement_fn=displacement_fn
    )
    pitch_angle = PitchAngle(rigid_body_transform_fn=transform_fn, quartets=quartets, displacement_fn=displacement_fn)
    rise = Rise(rigid_body_transform_fn=transform_fn, quartets=quartets, displacement_fn=displacement_fn)

    measures = {
        "diameter": lambda traj, weights: jnp.dot(weights, diameter(traj, SIGMA_BACKBONE)),
        # Not mythos's compute_pitch: that returns pi / angle, which is half the bp per turn
        "pitch": lambda traj, weights: 2 * jnp.pi / jnp.dot(weights, pitch_angle(traj)),
        "rise": lambda traj, weights: jnp.dot(weights, rise(traj)),
    }
    if reference is not None:
        rmse = RMSE(rigid_body_transform_fn=transform_fn, target_state=reference)
        measures["rmse"] = lambda traj, weights: jnp.dot(weights, rmse(traj))
    return measures


def mechanical_measures(
    top: topology.Topology, box: jnp.ndarray, transform_fn: Callable, truncate: int
) -> dict[str, MeasureFn]:
    """Build the persistence length observable."""
    persistence_length = PersistenceLength(
        rigid_body_transform_fn=transform_fn,
        quartets=get_duplex_quartets(top.n_nucleotides // 2),
        displacement_fn=jax_md.space.periodic(box)[0],
        truncate=truncate,
    )
    return {"persistence_length": lambda traj, weights: persistence_length(traj, weights) * NM_PER_OXDNA_LENGTH}


def make_loss_fn(measure: MeasureFn, target: float, weight: float) -> Callable:
    """Build a DiffTRe loss: weight * |measured - target|."""

    def loss_fn(traj: SimulatorTrajectory, weights: jnp.ndarray, *_: Any) -> tuple:
        value = measure(traj, weights)
        return weight * jnp.abs(value - target), (("value", value), {})

    return loss_fn


def build_optimizer(
    name: str,
    system_dir: Path,
    energy_fn: EnergyFunction,
    measures: dict[str, MeasureFn],
    system_config: dict[str, Any],
    opt_config: dict[str, Any],
    oxdna_source: Path,
) -> RayOptimizer:
    """Build the simulators and objectives for one system."""
    interval = system_config["snapshot_interval"]
    if system_config["n_steps"] // interval <= opt_config["n_equilibration_steps"]:
        raise ValueError(f"{name}: n_steps / snapshot_interval must exceed n_equilibration_steps.")

    simulators = oxDNASimulator.create_n(
        system_config["n_replicas"],
        name=name,
        input_dir=str(system_dir.resolve()),
        energy_fn=energy_fn,
        source_path=oxdna_source,
        input_overrides={
            # Match the energy function, whatever the input file was written for
            "interaction_type": "DNA2_nomesh",
            "T": system_config["temperature"],
            "salt_concentration": system_config["salt_concentration"],
            "dh_half_charged_ends": True,
            "use_average_seq": True,
            "dt": system_config["dt"],
            "steps": system_config["n_steps"],
            "print_conf_interval": interval,
            "print_energy_every": interval,
            # When on, oxDNA recenters each strand separately and can split a duplex across the box
            "fix_diffusion": False,
        },
    )
    objectives = [
        DiffTReObjective(
            name=target_name,
            required_observables=[obs for sim in simulators for obs in sim.exposes()],
            grad_or_loss_fn=make_loss_fn(
                measure, system_config["targets"][target_name], system_config["weights"][target_name]
            ),
            energy_fn=energy_fn,
            # Keep these identical within a system, so that its objectives all resample together
            n_equilibration_steps=opt_config["n_equilibration_steps"],
            min_n_eff_factor=opt_config["min_n_eff_factor"],
            max_valid_opt_steps=opt_config["max_valid_opt_steps"],
        )
        for target_name, measure in measures.items()
    ]
    return RayOptimizer(
        objectives=objectives,
        simulators=simulators,
        aggregate_grad_fn=sum_trees,
        optimizer=optax.set_to_zero(),  # run_fit makes the update
    )


def sum_trees(trees: list[Any]) -> Any:
    """Add up matching leaves."""
    return jax.tree.map(lambda *leaves: sum(leaves), *trees)


def run_fit(
    optimizers: list[Optimizer],
    opt_params: Params,
    update_rule: optax.GradientTransformation,
    n_steps: int,
    logger: Logger,
    on_step: Callable[[Params], None],
) -> Params:
    """Fit one set of parameters to every system.

    Each system has its own optimizer, used only for its gradient. Sharing one RayOptimizer is not
    safe: when two systems resample in the same step it can bring back an expired trajectory.
    """
    states = [None] * len(optimizers)
    update_state = update_rule.init(opt_params)
    for step in range(n_steps):
        outputs = [opt.step(opt_params, state) for opt, state in zip(optimizers, states, strict=True)]
        states = [output.state for output in outputs]
        for output in outputs:
            for objective, metrics in output.observables.items():
                for metric, value in metrics.items():
                    logger.log_metric(f"{objective}.{metric}", float(value), step=step)

        grads = tie_gradients(sum_trees([output.grads for output in outputs]))
        if bad := [name for name, grad in grads.items() if not jnp.all(jnp.isfinite(grad))]:
            raise RuntimeError(f"NaN or infinite gradient at step {step} for: {bad}. Try a lower learning rate.")

        updates, update_state = update_rule.update(grads, update_state, opt_params)
        opt_params = optax.apply_updates(opt_params, updates)
        on_step(opt_params)
    return opt_params


def parse_args() -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\nSimplified")[0],
        epilog="Target units: " + ", ".join(f"{name} in {unit}" for name, unit in UNITS.items()) + ".",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--system-dir", type=Path, help="oxDNA directory (input, topology, configuration) to simulate")
    parser.add_argument("--pdb", type=Path, help="legacy-format PDB of the same duplex, the RMSE reference")
    parser.add_argument("--oxdna-source", type=Path, help="oxDNA source directory, recompiled as parameters change")
    parser.add_argument("--config", type=Path, help="JSON with the targets and settings to change")
    parser.add_argument("--dump-config", type=Path, help="write the settings to this JSON file and exit")
    parser.add_argument("--objectives", default=",".join(UNITS), help="comma-separated subset (default: %(default)s)")
    parser.add_argument("--metrics-file", type=Path, help="also log metrics to this file")
    parser.add_argument(
        "--params-out",
        type=Path,
        default=Path("reparam_params.json"),
        help="fitted parameters, rewritten after every step (default: %(default)s)",
    )
    args = parser.parse_args()
    args.objectives = [name.strip() for name in args.objectives.split(",")]

    if args.dump_config:
        return args
    if unknown := set(args.objectives) - set(UNITS):
        parser.error(f"unknown objectives {sorted(unknown)}, choose from {list(UNITS)}")
    if args.oxdna_source is None:
        parser.error("--oxdna-source is required")
    if set(args.objectives) - {"persistence_length"} and args.system_dir is None:
        parser.error("--system-dir is required for the structural objectives")
    if "rmse" in args.objectives and args.pdb is None:
        parser.error("--pdb is required for the rmse objective")
    for path in (args.params_out, args.params_out.with_suffix(".config.json"), args.metrics_file):
        if path is not None and path.exists():
            parser.error(f"{path} already exists, move it or choose another name")
    return args


def main() -> None:
    """Run the fit."""
    args = parse_args()
    logging.basicConfig(level=logging.INFO)
    config = merge_config(DEFAULT_CONFIG, json.loads(args.config.read_text()) if args.config else {})
    if args.dump_config:
        with args.dump_config.open("x") as f:  # never overwrite an edited config
            json.dump(config, f, indent=2)
        return

    struct_config, mech_config, opt_config = config["structural"], config["mechanical"], config["optimization"]
    oxdna_source = args.oxdna_source.expanduser().resolve()
    optimizers = []

    if structural := [name for name in args.objectives if name != "persistence_length"]:
        top, box, energy_fn = load_duplex(args.system_dir, struct_config)
        check_strands_together(args.system_dir)
        transform_fn = energy_fn.energy_fns[0].transform_fn
        reference = None
        if "rmse" in structural:
            reference = load_pdb_reference(args.pdb, top, read_initial_state(args.system_dir), transform_fn)
        measures = structural_measures(top, box, transform_fn, reference)
        measures = {name: measures[name] for name in structural}
        optimizers.append(
            build_optimizer("structural", args.system_dir, energy_fn, measures, struct_config, opt_config, oxdna_source)
        )

    if "persistence_length" in args.objectives:
        system_dir = Path(mech_config["system_dir"])
        top, box, energy_fn = load_duplex(system_dir, mech_config)
        check_strands_together(system_dir)
        measures = mechanical_measures(top, box, energy_fn.energy_fns[0].transform_fn, mech_config["truncate"])
        optimizers.append(
            build_optimizer("mechanical", system_dir, energy_fn, measures, mech_config, opt_config, oxdna_source)
        )

    targets, weights = ({**struct_config[key], **mech_config[key]} for key in ("targets", "weights"))
    for name in args.objectives:
        LOGGER.info("Target %s = %g %s (weight %g)", name, targets[name], UNITS[name], weights[name])

    args.params_out.with_suffix(".config.json").write_text(json.dumps(config, indent=2))
    loggers = [ConsoleLogger()]
    if args.metrics_file:
        loggers.append(FileLogger(args.metrics_file, mode="w"))

    def save_params(params: Params) -> None:
        args.params_out.write_text(json.dumps({k: np.asarray(v).tolist() for k, v in params.items()}, indent=2))

    # Ray workers do not inherit the driver's JAX settings
    ray.init(runtime_env={"env_vars": {"JAX_ENABLE_X64": "True", "JAX_PLATFORMS": "cpu"}})
    try:
        run_fit(
            optimizers=optimizers,
            opt_params=fittable_params(energy_fn),  # the same oxDNA2 defaults for every system
            update_rule=optax.adam(opt_config["learning_rate"]),
            n_steps=opt_config["opt_steps"],
            logger=MultiLogger(loggers),
            on_step=save_params,
        )
    finally:
        ray.shutdown()
    LOGGER.info("Done. Fitted parameters are in %s", args.params_out)


if __name__ == "__main__":
    main()
