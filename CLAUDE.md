# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Mythos (PyPI: `mythos-bio`, import: `mythos`) simulates coarse-grained molecular models (oxDNA1/2, oxRNA2, DNA/RNA hybrid, MARTINI 2/3) and fits their parameters to experimental data by gradient descent through JAX.

## Fork workflow

- This is my fork. `upstream` is my supervisor's repo; never push to it.
- Never commit on `master`. It only mirrors upstream/master.
- My work goes on `eric-working`, inside `eric/`.
- Don't edit files outside `eric/` without asking me first.
- Import from the package; don't copy its code into my scripts.
- Show me the diff before committing.

## Commands

Python 3.11. CI runs everything through tox:

```bash
tox -e test             # pytest with coverage
tox -e check-style      # ruff check ./mythos
tox -e format           # ruff format + import sorting (rewrites files)
tox -e check-security   # bandit
tox -e build-docs       # sphinx; CI's docs job sets SPHINXOPTS=-W
tox -e build-dist       # sdist + wheel (CONTRIBUTING.md calls this `build`)
```

For faster iteration, install the tools directly and skip tox:

```bash
pip install -e . -r requirements/test.txt
python -m pytest mythos/energy/dna1/tests/test_integration.py            # one file
python -m pytest mythos/energy/tests/test_base.py::test_BaseEnergyFunction_add  # one test
python -m pytest -n auto                                                 # parallel (xdist)
```

- Use `python -m pytest`, not bare `pytest`, which can resolve to a system install outside the environment.
- Run tests from the repo root: many open `data/test-data/...` by relative path.
- Arguments after `--` reach the tool: `tox -e test -- path/to/test.py`.
- CONTRIBUTING.md requires 90% overall coverage and 80% on new code.

## Architecture

The optimization loop connects four abstractions: a **Simulator** produces **observables**, an **Objective** turns them into gradients, and an **Optimizer** coordinates both and applies optax updates.

### Immutability and state

Nearly every core class is a frozen `chex.dataclass`. Use `.replace()`, `with_params()` or `with_props()` to get a modified copy. State that must survive between steps is returned explicitly (`SimulatorOutput.state`, `ObjectiveOutput.state`), stored in `OptimizerState.component_state` under the component's name, and passed back as **keyword arguments** to the next `run()` / `calculate()`. A new state key therefore needs a matching parameter on that method.

`chex.dataclass` also makes instances mappings: `dict(obj)`, `.items()` and `in` work on fields, and `len()` is the field count (hence `SimulatorTrajectory.length()`).

### Energy functions (`mythos/energy/`)

- Each term is a pair: a `BaseEnergyFunction` subclass implementing `compute_energy`, and a `BaseConfiguration` subclass holding its parameters.
- Configurations declare `required_params`, `dependent_params` (smoothing constants and similar, derived in `init_params()`) and `non_optimizable_required_params`. `with_params()` reruns `init_params()`, which keeps dependent values consistent and differentiable. Merging with `config | {...}` alone does not.
- Terms combine into a `ComposedEnergyFunction`, where parameters share **one global namespace**: `with_params(kt=...)` sets `kt` in every term that has it, and unknown names raise unless `strict_params=False`. `QualifiedComposedEnergyFunction` uses `Term.param` names instead.
- `transform_fn` converts a `RigidBody` into a model-specific `Nucleotide` with interaction sites before the energy is computed.
- Models reuse each other's terms: `dna2` imports most of its terms from `dna1`, and MARTINI `m3` takes its bond term from `m2`. Changing a `dna1` term can change `dna2`.
- `dna1` and `dna2` provide `create_default_energy_fn(topology)`. Default parameters live in `mythos/input/<model>/default_{energy,simulation}.toml`.
- MARTINI differs: its configuration is dictionary-based (not a `BaseConfiguration`), supports `couplings` (one proxy parameter driving several), and is built from a `MartiniTopology` rather than the oxDNA `Topology`.

### Simulators (`mythos/simulators/`)

- `JaxMDSimulator` runs in-process and can be differentiated directly. oxDNA, LAMMPS and GROMACS run external binaries, so they can only be fitted through DiffTRe.
- External simulators extend `InputDirSimulator`, which copies `input_dir` to a temporary directory that is **deleted after the run** unless `overwrite_input=True`.
- Each backend injects parameters its own way. oxDNA rewrites `model.h` and **recompiles from source** (`source_path`); with `binary_path`, passing parameters raises unless `ignore_params=True`. LAMMPS rewrites its input script, GROMACS its topology file.
- Optimizable parameters need a mapping to the backend's names, e.g. `DEFAULT_OXDNA_VARIABLE_MAPPER` in `simulators/oxdna/utils.py` and `REPLACEMENT_MAP` in `simulators/lammps/lammps_oxdna.py`.
- All return a `SimulatorTrajectory`: a `RigidBody` with optional box size, metadata and per-state `temperature`, which is in **kT**, not Kelvin.

### Objectives and optimizers (`mythos/optimization/`)

- Observables are matched by the string `"{observable}.{ClassName}.{simulator_name}"`. Fill an objective's `required_observables` from `simulator.exposes()`. Pass `name` explicitly, since simulator names default to a random UUID.
- `Objective.grad_or_loss_fn` has two contracts. The base class expects `(*observables) -> (grads, aux)`. `DiffTReObjective` expects `(ref_states, weights, energy_fn, opt_params, observables) -> (loss, ((name, value), aux))` and differentiates it itself.
- DiffTRe reuses a trajectory by reweighting it. When the effective sample size falls below `min_n_eff_factor`, or `max_valid_opt_steps` is reached, it returns `is_ready=False` with `needs_update`, and the optimizer reruns the simulator. It needs `temperature` on the trajectory.
- `SimpleOptimizer` runs one simulator and one objective in-process. `RayOptimizer` runs many in parallel, with resources set through `scheduler_hints`.

### Precision

oxDNA-family code expects 64-bit JAX. Tests set `jax.config.update("jax_enable_x64", True)` at module level. That setting does not reach Ray workers, which need `JAX_ENABLE_X64` passed through `ray.init(runtime_env={"env_vars": ...})`.

## Conventions

- Ruff runs with `select = ["ALL"]`: non-test code needs type annotations and Google-style docstrings. Line length is 120.
- Tests sit in a `tests/` directory beside the code they cover. The `symbolic_*.py` files there are reference implementations, not tests.
- `data/test-data/` holds test fixtures; `data/templates/` and `data/sys-defs/` hold simulation inputs. `examples/` has a full workflow notebook for each backend.
