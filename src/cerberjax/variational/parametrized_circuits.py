"""
cerberjax.variational.parametrized_circuits
===========================================

Pulse sequences with adjustable angles ("parametrized circuits") acting on the qutrit.

Structure
---------
A layer is a fixed, ordered tuple of pulse generators, e.g. ("Fx", "Fz", "Fx", "Fy2"). A circuit of depth L repeats the
layer L times; pulse p of layer l has its own angle phi_lp, so the angles form an array of shape (L, P), P = number of
pulses per layer. The circuit acts on |m=+1> unless another initial state is given:

    |psi(phi)> = U_L ... U_2 U_1 |m=+1>,      U_l = exp(-i phi_{l,P-1} G_{P-1}) ... exp(-i phi_{l,0} G_0).

How the angles are chosen is not fixed here. They may be free parameters (state preparation, gate optimisation) or
given numbers.

Contents
--------
STANDARD_LAYERS                                             two standard layers: with and without the quadratic gate
get_number_of_angles(depth, layer)                          L * P
get_circuit_output_state(angles, layer, initial_state)      output state (vector or density matrix)
get_circuit_unitary(angles, layer)                          unitary of the whole circuit
"""
from __future__ import annotations

from typing import Sequence

import jax

from .. import configuration
from ..gates import apply_pulse_sequence, get_pulse_sequence_unitary
from ..states import prepare_basis_state

configuration.require_explicit_configuration(__name__)   # precision and device must be chosen explicitly

Array = jax.Array
Layer = Sequence[str]

STANDARD_LAYERS: dict[str, tuple[str, ...]] = {
    # field pulses along x, z, x followed by the quadratic gate: reaches all qutrit states (alignment control)
    "quadratic": ("Fx", "Fz", "Fx", "Fy2"),
    # the same layer with the quadratic gate replaced by a z pulse: rotations only, states stay spin-coherent
    "rotations": ("Fx", "Fz", "Fx", "Fz"),
}
"""Two standard layers: rotations about x, z, x followed by the quadratic gate Q_y, or by a rotation about z."""


def get_number_of_angles(depth: int, layer: Layer) -> int:
    """Total number of pulse angles L * P of a circuit of depth L built from `layer`."""
    return depth * len(layer)


def get_circuit_output_state(angles: Array, layer: Layer, initial_state: Array | None) -> Array:
    """Output state of the circuit with pulse angles `angles` of shape (L, P).

    initial_state: state vector (3,) or density matrix (3, 3), or None for |m=+1>.
    Implementation: the (L, P) angles are flattened in time order (layer by layer) and the generator tuple is repeated
    L times, so the whole circuit is one call to gates.apply_pulse_sequence (matrix-free for state vectors).
    `layer` must be static under jit; batches of angle sets are evaluated with jax.vmap over `angles`.
    """
    depth = angles.shape[0]
    state = prepare_basis_state(+1) if initial_state is None else initial_state
    return apply_pulse_sequence(state, tuple(layer) * depth, angles.reshape(-1))


def get_circuit_unitary(angles: Array, layer: Layer) -> Array:
    """Unitary of the whole circuit (3, 3), angles of shape (L, P); the earliest pulse acts first."""
    depth = angles.shape[0]
    return get_pulse_sequence_unitary(tuple(layer) * depth, angles.reshape(-1))
