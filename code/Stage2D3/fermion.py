"""Signed fixed-sector rotations from post_review_extension/h4_transfer_validation.py."""
from dataclasses import dataclass
from typing import Sequence
import numpy as np

@dataclass(frozen=True)
class Generator:
    source: np.ndarray
    target: np.ndarray
    sign: np.ndarray
def annihilate(bits: int, orbital: int) -> tuple[int, int] | None:
    if not (bits >> orbital) & 1:
        return None
    sign = -1 if (bits & ((1 << orbital) - 1)).bit_count() % 2 else 1
    return bits ^ (1 << orbital), sign


def create(bits: int, orbital: int) -> tuple[int, int] | None:
    if (bits >> orbital) & 1:
        return None
    sign = -1 if (bits & ((1 << orbital) - 1)).bit_count() % 2 else 1
    return bits | (1 << orbital), sign


def make_generator(
    excitation: tuple[tuple[int, ...], tuple[int, ...]],
    determinant_bits: Sequence[int],
) -> Generator:
    occupied, virtual = excitation
    bit_to_index = {bits: index for index, bits in enumerate(determinant_bits)}
    sources: list[int] = []
    targets: list[int] = []
    signs: list[int] = []
    for source_index, source_bits in enumerate(determinant_bits):
        bits = source_bits
        total_sign = 1
        valid = True
        for orbital in occupied:
            result = annihilate(bits, orbital)
            if result is None:
                valid = False
                break
            bits, sign = result
            total_sign *= sign
        if not valid:
            continue
        for orbital in reversed(virtual):
            result = create(bits, orbital)
            if result is None:
                valid = False
                break
            bits, sign = result
            total_sign *= sign
        if not valid or bits not in bit_to_index:
            continue
        sources.append(source_index)
        targets.append(bit_to_index[bits])
        signs.append(total_sign)
    return Generator(
        np.asarray(sources, dtype=int),
        np.asarray(targets, dtype=int),
        np.asarray(signs, dtype=float),
    )


def generator_action(state: np.ndarray, generator: Generator) -> np.ndarray:
    result = np.zeros_like(state)
    result[generator.target] += generator.sign * state[generator.source]
    result[generator.source] -= generator.sign * state[generator.target]
    return result


def rotate(state: np.ndarray, generator: Generator, angle: float) -> np.ndarray:
    result = np.array(state, copy=True)
    cosine = np.cos(angle)
    sine = np.sin(angle)
    source_values = state[generator.source]
    target_values = state[generator.target]
    result[generator.source] = (
        cosine * source_values - generator.sign * sine * target_values
    )
    result[generator.target] = (
        cosine * target_values + generator.sign * sine * source_values
    )
    return result


def state_and_gradient(
    parameters: np.ndarray,
    hamiltonian: np.ndarray,
    generators: Sequence[Generator],
    reference_index: int,
) -> tuple[float, np.ndarray, np.ndarray]:
    initial = np.zeros(hamiltonian.shape[0])
    initial[reference_index] = 1.0
    forward = [initial]
    for angle, generator in zip(parameters, generators):
        forward.append(rotate(forward[-1], generator, float(angle)))
    state = forward[-1]
    h_state = hamiltonian @ state
    energy = float(state @ h_state)
    gradient = np.zeros(len(generators))
    backward = h_state
    for index in range(len(generators) - 1, -1, -1):
        gradient[index] = 2.0 * float(
            backward @ generator_action(forward[index + 1], generators[index])
        )
        backward = rotate(backward, generators[index], -float(parameters[index]))
    return energy, gradient, state


