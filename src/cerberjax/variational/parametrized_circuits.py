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
from .. import type_checks
from ..expectation_values import _is_density_matrix   # one state: vector (3,) or density matrix (3, 3)
from ..gates import apply_pulse_sequence, apply_unitary, get_gate_unitary
from ..operators import IDENTITY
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


@type_checks.checked(initial_state="optional_state")
def get_circuit_output_state(angles: Array, layer: Layer, initial_state: Array | None) -> Array:
    """Output state of the circuit with pulse angles `angles` of shape (L, P).

    initial_state: state vector (3,) or density matrix (3, 3), or None for |m=+1>.
    Implementation: a state vector goes through jax.lax.scan over the L layers, each layer one call of
    gates.apply_pulse_sequence (matrix-free), so the compiled program holds one layer and its size and compile time do
    not grow with L; a density matrix gets U rho U^dagger with U = get_circuit_unitary. The pulses are applied in the
    same order and with the same operations as one loop over all L * P pulses.
    `layer` must be static under jit; batches of angle sets are evaluated with jax.vmap over `angles`.
    """
    state = prepare_basis_state(+1) if initial_state is None else initial_state
    layer = tuple(layer)
    if _is_density_matrix(state):
        return apply_unitary(state, get_circuit_unitary(angles, layer))

    def one_layer(current, layer_angles):
        return apply_pulse_sequence(current, layer, layer_angles), None

    final, _ = jax.lax.scan(one_layer, state, angles)          # the layer is traced once, whatever the depth
    return final


def get_circuit_unitary(angles: Array, layer: Layer) -> Array:
    """Unitary of the whole circuit (3, 3), angles of shape (L, P); the earliest pulse acts first.
    Implementation: jax.lax.scan over the layers, each multiplying the pulse unitaries onto the product in time order
    (the same products in the same order as one loop over all pulses)."""
    layer = tuple(layer)

    def one_layer(unitary, layer_angles):
        for p, name in enumerate(layer):
            unitary = get_gate_unitary(name, layer_angles[p]) @ unitary
        return unitary, None

    unitary, _ = jax.lax.scan(one_layer, IDENTITY, angles)
    return unitary
