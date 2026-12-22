"""Tests for the RMSE observable."""

import jax.numpy as jnp
import numpy as np
import pytest
from jax_md import rigid_body

import mythos.observables.base as b
import mythos.observables.rmse as r
from mythos.energy.dna1 import default_transform_fn
from mythos.simulators.io import SimulatorTrajectory
from mythos.utils.units import ANGSTROMS_PER_OXDNA_LENGTH

CENTER = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]])


def _body(center: np.ndarray) -> rigid_body.RigidBody:
    vec = jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0, 0.0]), (*center.shape[:-1], 4))
    return rigid_body.RigidBody(center=jnp.asarray(center), orientation=rigid_body.Quaternion(vec))


def _rmse(states: np.ndarray) -> jnp.ndarray:
    obs = r.RMSE(rigid_body_transform_fn=default_transform_fn(), target_state=_body(CENTER))
    return obs(SimulatorTrajectory.from_rigid_body(_body(states)))


def test_rmse_ignores_rotation_and_translation() -> None:
    c, s = np.cos(0.7), np.sin(0.7)
    rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    states = np.stack([CENTER, CENTER @ rotation.T + 5.0])
    np.testing.assert_allclose(_rmse(states), [0.0, 0.0], atol=1e-4)


def test_rmse_value() -> None:
    # Uniform scaling about the centroid leaves the optimal rotation as the identity, so the RMSE
    # is the scale change times the radius of gyration
    centered = CENTER - CENTER.mean(axis=0)
    expected = 0.1 * np.sqrt(np.mean(np.sum(centered**2, axis=1))) * ANGSTROMS_PER_OXDNA_LENGTH
    np.testing.assert_allclose(_rmse(1.1 * centered[None]), [expected], rtol=1e-4)


def test_rmse_init_raises() -> None:
    with pytest.raises(ValueError, match=b.ERR_RIGID_BODY_TRANSFORM_FN_REQUIRED):
        r.RMSE(rigid_body_transform_fn=None, target_state=_body(CENTER))
    with pytest.raises(ValueError, match=r.ERR_SINGLE_TARGET_STATE_REQUIRED):
        r.RMSE(rigid_body_transform_fn=lambda x: x, target_state=_body(CENTER[None]))
    with pytest.raises(ValueError, match="center positions"):
        r.RMSE(rigid_body_transform_fn=lambda x: x, target_state=_body(CENTER[:, :2]))
