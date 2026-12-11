"""Build and query the first Brillouin zone of a reciprocal lattice."""

from __future__ import annotations

import itertools

import numpy as np


def neighbour_G(rlat: np.ndarray, n: int = 2) -> np.ndarray:
    """Return nearby nonzero reciprocal-lattice vectors.

    ``rlat`` contains the three reciprocal-lattice vectors as rows.
    Integer combinations from ``-n`` to ``n`` are included.
    """
    coefficients = [
        np.array(values)
        for values in itertools.product(range(-n, n + 1), repeat=3)
        if any(values)
    ]
    return np.array(coefficients) @ rlat


def in_first_bz(
    q: np.ndarray, rlat: np.ndarray, tol: float = 1e-8
) -> np.ndarray:
    """Return whether each reciprocal-space point is in the first BZ.

    A point ``q`` is in the first BZ if it is no farther from the origin
    than from any translated point ``q - G``.
    """
    reciprocal_vectors = neighbour_G(rlat)
    dot_products = q @ reciprocal_vectors.T
    half_squared_lengths = 0.5 * np.sum(reciprocal_vectors**2, axis=1)
    return np.all(
        dot_products <= half_squared_lengths + tol,
        axis=-1,
    )


def plane_polygon(rlat: np.ndarray, kz: float = 0.0) -> np.ndarray:
    """Return counter-clockwise vertices of the first BZ cut at ``z = kz``.

    The coordinates are in reciprocal-length units.
    """
    from scipy.spatial import HalfspaceIntersection

    reciprocal_vectors = neighbour_G(rlat)
    in_plane_parts = reciprocal_vectors[:, :2]
    allowed_dot_products = (
        0.5 * np.sum(reciprocal_vectors**2, axis=1)
        - reciprocal_vectors[:, 2] * kz
    )

    # scipy expects each half-space as A.x + b <= 0.
    halfspaces = np.column_stack((in_plane_parts, -allowed_dot_products))

    has_in_plane_part = np.linalg.norm(in_plane_parts, axis=1) > 1e-9
    is_outside_a_z_boundary = (
        ~has_in_plane_part & (allowed_dot_products < 0)
    )
    if np.any(is_outside_a_z_boundary):
        raise ValueError(f"kz={kz} lies outside the first Brillouin zone")

    intersections = HalfspaceIntersection(
        halfspaces[has_in_plane_part], np.zeros(2)
    ).intersections
    angles = np.arctan2(intersections[:, 1], intersections[:, 0])
    vertices = intersections[np.argsort(angles)]

    # Different half-spaces can produce the same vertex.
    unique_vertices = [vertices[0]]
    for vertex in vertices[1:]:
        if np.linalg.norm(vertex - unique_vertices[-1]) > 1e-6:
            unique_vertices.append(vertex)
    if np.linalg.norm(unique_vertices[0] - unique_vertices[-1]) < 1e-6:
        unique_vertices.pop()
    return np.array(unique_vertices)


def inplane_reciprocal_basis(
    rlat: np.ndarray, tol: float = 1e-6
) -> np.ndarray:
    """Return two shortest independent reciprocal vectors in the xy plane.

    The result has shape ``(2, 2)`` and contains only the x and y components.
    """
    in_plane_vectors = []
    for coefficients in itertools.product(range(-4, 5), repeat=3):
        if not any(coefficients):
            continue

        vector = np.array(coefficients) @ rlat
        if abs(vector[2]) < tol:
            in_plane_vectors.append(vector[:2])

    in_plane_vectors.sort(key=np.linalg.norm)
    if not in_plane_vectors:
        raise ValueError(
            "no in-plane reciprocal vectors found for this lattice"
        )

    first_vector = in_plane_vectors[0]
    for second_vector in in_plane_vectors[1:]:
        determinant = (
            first_vector[0] * second_vector[1]
            - first_vector[1] * second_vector[0]
        )
        if abs(determinant) > 1e-6:
            return np.array([first_vector, second_vector])

    raise ValueError(
        "could not find two independent in-plane reciprocal vectors"
    )
