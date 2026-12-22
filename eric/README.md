# oxDNA2 structural reparameterization

`structural_reparam_oxdna2.py` adjusts the oxDNA2 parameters so that simulations match target values for five
properties of DNA. It is a smaller version of `examples/full_reparam_oxdna1.py` (branch
`upstream/full-reparam-script-oxdna1`), moved from oxDNA1 to oxDNA2.

| Target | Unit | Default | Measured on |
|---|---|---|---|
| `diameter` | Angstrom | 20.0 | your duplex |
| `pitch` | bp/turn | 10.5 | your duplex |
| `rise` | Angstrom | 3.4 | your duplex |
| `rmse` (to a PDB structure) | Angstrom | 0.0 | your duplex |
| `persistence_length` | nm | 50.0 | 60 bp duplex, `data/templates/simple-helix-60bp` |

The defaults are starting values. Set your own for each system.

## Running it

Run everything from the repo root. The script needs this repo's mythos, not a separately installed copy, so do this once:

```bash
pip install -e .
```

It also needs `oxDNA_analysis_tools` (reads the PDB; not a mythos dependency) and the oxDNA source code.

```bash
# 1. Write the default settings to a file, then edit the targets in it
python eric/structural_reparam_oxdna2.py --dump-config my_system.json

# 2. Fit
python eric/structural_reparam_oxdna2.py \
    --system-dir <oxDNA dir> --pdb <file.pdb> --oxdna-source ~/software/oxDNA \
    --config my_system.json --metrics-file metrics.csv --params-out my_params.json
```

**Inputs**

- `--system-dir`: a folder with an oxDNA `input` file and the topology and configuration it names. It must be a fully
  paired duplex. The script overrides the model, temperature, salt and run length in `input`.
- `--pdb`: the same duplex in legacy PDB format, DNA only. The sequence must match; strand order does not matter.
- `--config`: only needs the values you want to change. Misspelled names are an error.
- `--objectives`: fit a subset, e.g. `--objectives rise,pitch`.

**Outputs**

- `my_params.json`: the parameters, rewritten after every step.
- `my_params.config.json`: the settings that were used.
- `metrics.csv`: the measured value, loss and effective sample size of each target at every step.

Existing output files are never overwritten; the script stops instead.

## How it works

1. oxDNA is recompiled with the current parameters and simulates both systems.
2. Each property is measured, and its loss is `weight * |measured - target|`.
3. DiffTRe gives the gradient of each loss by reweighting the trajectory, without differentiating through the simulation.
4. The gradients are added up and Adam updates one shared set of parameters.
5. Trajectories are reused until the parameters have moved too far (`min_n_eff_factor`) or for `max_valid_opt_steps`
   steps, then simulated again.

All five targets share the same parameters, so the result is a compromise. The losses have different units, so use
`weights` to rebalance them if one dominates.

## Problems found in mythos

Found in December 2026 while writing this script. Only the first is fixed in the package; the script works around the
rest. Other scripts, including the upstream full reparameterization, are still exposed to them if they use that code.

### Parameter changes that do not reach oxDNA correctly

DiffTRe assumes the simulation and the mythos energy function use the same parameters. In these cases they drift apart
as the fit proceeds, which makes the gradients wrong without any error. At the default parameters everything agrees, so
it is easy to miss.

| Problem | Where | Workaround |
|---|---|---|
| Changes to `delta_backbone` are lost. The new `FENE_DELTA2` is written to `model.h`, then the original value is written after it. | `write_src_h` in `mythos/simulators/oxdna/utils.py` | Held fixed |
| oxDNA uses one set of constants for some pairs of angles (theta 2/3, 5/6 and 7/8, depending on the term). mythos has separate parameters for each, and oxDNA ignores the second. | `HYDR_F4_THETA3` etc. in oxDNA's `model.h` | Each pair moves together (`TIED_PARAMS`) |
| mythos measures theta 8 as pi minus oxDNA's angle. In hydrogen bonding, `theta0_hb_8` therefore has the opposite sense. | `mythos/energy/dna1/hydrogen_bonding.py` | Moves opposite to `theta0_hb_7` (`MIRRORED_PARAMS`) |
| The Debye-Hueckel constants (`q_eff`, `lambda_factor`, `prefactor_coeff`) and FENE caps (`fmax`, `finf`) can be optimized but are never sent to oxDNA. | `DEFAULT_OXDNA_VARIABLE_MAPPER` in `mythos/simulators/oxdna/utils.py` | Held fixed |

Check: all 97 fitted parameters were changed by 3% and the energies from oxDNA and mythos compared on the 60 bp duplex.
The largest difference is 0.002 kT. Without the theta 8 correction it was 11 kT.

The first three are in code shared by oxDNA1 and oxDNA2, so they affect both.

### Other bugs

- **`RMSE` could not be created (fixed).** It raised a `NameError` because `__post_init__` used `target_state` instead of
  `self.target_state`. Fixed in `mythos/observables/rmse.py`, with tests in `mythos/observables/tests/test_rmse.py`.
- **`compute_pitch` returns half the bp/turn.** It computes `pi / angle` where `2 * pi / angle` is needed: 5.2 instead of
  10.4 on the bundled 20 bp duplex. Its test expects the current behaviour. The script does its own calculation.
- **`RayOptimizer` can reuse an expired trajectory.** When two systems need new simulations in the same step, `step()` can
  bring back the old trajectory of one of them and treat it as new. It filters `state.observables` where it should
  filter `state_observables`. Reproduced with mock simulators. The script gives each system its own optimizer.

### oxDNA settings to watch

- **`fix_diffusion` is on by default in oxDNA** and recenters each strand separately, so it can leave the two strands of a
  duplex in different periodic images. Rise, pitch, persistence length and RMSE use raw coordinates and would then be
  wrong. This was found by reading the code, not seen in a run. The script turns it off and checks the starting
  configuration.
- **Temperature and salt are set in two places**, the oxDNA `input` file and the mythos energy function. The script sets
  both from the config. The upstream script uses 300 K for the energy function while its `input` files say 296.15 K.

## Current limits

- **Only short test runs so far.** They show that the script runs end to end, not that a fit converges or that the fitted
  parameters are good.
- **The 60 bp system is expensive.** In testing it needed new simulations at every step at the default learning rate. A
  lower `learning_rate` should help.
- **Persistence length is noisy.** It ranged from 37 to 50 nm in very short runs. Raise `n_replicas` or `n_steps` if it
  jumps around.
- **The default diameter target pulls hard.** oxDNA2 gives about 21.9 Angstrom before fitting. This measurement includes
  the backbone's excluded volume, so choose a target defined the same way.
- **RMSE will not reach 0**, because of thermal motion and the coarse-graining of the PDB structure.
