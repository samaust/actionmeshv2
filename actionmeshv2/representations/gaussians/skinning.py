"""Moves the Gaussians of a splat with a node sequence, instead of decoding new ones.

ActionMeshV2 skins a mesh to its nodes, but decodes new Gaussians at every frame, from a
compressed identity: fine detail of the input splat, such as a face, is lost. Here the
skinning of meshes (``mesh/deformation.py``) is applied to the splat itself, with a
nearest-neighbor graph of the Gaussian centers in place of the mesh edges. Every frame has
the same Gaussians, in the same order, with the same sizes, opacities and colors: nothing
is lost, and nothing new can appear.
"""

from collections.abc import Iterator

import numpy as np
import torch
from actionmeshv2.representations.gaussians.gaussians import (
    _quaternion_multiply,
    Gaussians,
)
from actionmeshv2.representations.mesh.deformation import MeshDeformation, Skinning
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

NUM_POINTS = 30_000  # Gaussians the skinning is solved on; the others copy the nearest
MIN_OPACITY = 0.1  # of these Gaussians
NEIGHBORS = 8
MAX_EDGE = 4.0  # longest edge kept, in median edges: longer ones bridge separate parts
MAX_SEPARATION = 1.0  # in node spacings: parts moving apart by more are not linked


@torch.no_grad()
def skin_gaussians(
    gaussians: Gaussians,
    node_indices: np.ndarray,
    positions: torch.Tensor,
    rotations: torch.Tensor,
) -> Iterator[Gaussians]:
    """The Gaussians at every frame of a node sequence, in the frame of the nodes.

    Args:
        gaussians: N reference Gaussians, posed as frame 0.
        node_indices: (K,) Gaussian carrying each node.
        positions: (T, K, 3) node positions, frame 0 on the reference.
        rotations: (T, K, 3, 3) node rotations from the reference pose.
    """
    skinning = _solve(gaussians, node_indices, positions, rotations)
    for frame in range(len(positions)):
        yield _pose(gaussians, skinning, frame)


def _solve(
    gaussians: Gaussians,
    node_indices: np.ndarray,
    positions: torch.Tensor,
    rotations: torch.Tensor,
) -> Skinning:
    """Skinning of every Gaussian: solved on a subset of the opaque ones, the nodes
    first, then given to each Gaussian by its nearest solved one."""
    centers = gaussians.positions.float().cpu().numpy()
    opaque = np.flatnonzero(gaussians.opacities.cpu().numpy() >= MIN_OPACITY)
    others = np.random.default_rng(0).permutation(np.setdiff1d(opaque, node_indices))
    others = others[: max(0, NUM_POINTS - len(node_indices))]
    points = centers[np.concatenate([node_indices, others])]
    tree = cKDTree(points)

    edges = _neighbor_edges(points, tree)
    edges = _cut_separating(edges, points, positions.float().cpu().numpy())
    edges = _attach_fragments(edges, points, len(node_indices))
    skinning = MeshDeformation().solve(
        points,
        edges,
        torch.arange(len(node_indices), device=positions.device),
        positions.float(),
        rotations.float(),
    )
    nearest = torch.from_numpy(tree.query(centers, workers=-1)[1])
    return skinning.for_vertices(nearest.to(skinning.indices.device))


def _pose(gaussians: Gaussians, skinning: Skinning, frame: int) -> Gaussians:
    """The Gaussians at one frame: centers by linear blend skinning, rotations by the
    blended quaternions of their joints."""
    centers = gaussians.positions.float()
    device = centers.device
    joints = skinning.indices.to(device)
    weights = skinning.weights.to(device).float()
    turns = skinning.rotations[frame].to(device).float()
    moves = skinning.positions[frame].to(device).float() - torch.einsum(
        "mij,mj->mi", turns, skinning.rest_positions.to(device).float()
    )
    # The weight missing to 1 keeps a Gaussian at rest (see ``Skinning``).
    rest = (1.0 - weights.sum(dim=1, keepdim=True)).clamp_min(0.0)
    blended = torch.einsum("nk,nkij->nij", weights, turns[joints])
    moved = (
        torch.einsum("nij,nj->ni", blended, centers)
        + torch.einsum("nk,nki->ni", weights, moves[joints])
        + rest * centers
    )

    # q and -q are the same rotation: blend them on the side of the strongest joint.
    quaternions = _quaternions(turns)[joints]
    strongest = quaternions[
        torch.arange(len(quaternions), device=device), weights.argmax(dim=1)
    ]
    side = torch.where((quaternions * strongest[:, None]).sum(dim=-1) < 0, -1.0, 1.0)
    turn = torch.einsum("nk,nki->ni", weights * side, quaternions)
    turn[:, 0] += rest[:, 0] * torch.where(strongest[:, 0] < 0, -1.0, 1.0)
    turn = torch.nn.functional.normalize(turn, dim=1)
    return Gaussians(
        moved,
        _quaternion_multiply(turn, gaussians.rotations.float()),
        gaussians.scales,
        gaussians.opacities,
        gaussians.colors,
    )


def _quaternions(rotations: torch.Tensor) -> torch.Tensor:
    """(N, 4) unit quaternions (w, x, y, z) of (N, 3, 3) rotations, each from its
    largest component (as ``gaussians._matrix_to_quaternion``)."""
    m = rotations
    x, y, z = m[:, 0, 0], m[:, 1, 1], m[:, 2, 2]
    wx, wy, wz = (
        m[:, 2, 1] - m[:, 1, 2],
        m[:, 0, 2] - m[:, 2, 0],
        m[:, 1, 0] - m[:, 0, 1],
    )
    xy, xz, yz = (
        m[:, 0, 1] + m[:, 1, 0],
        m[:, 0, 2] + m[:, 2, 0],
        m[:, 1, 2] + m[:, 2, 1],
    )
    rows = torch.stack(
        [
            torch.stack([1 + x + y + z, wx, wy, wz], dim=1),
            torch.stack([wx, 1 + x - y - z, xy, xz], dim=1),
            torch.stack([wy, xy, 1 - x + y - z, yz], dim=1),
            torch.stack([wz, xz, yz, 1 - x - y + z], dim=1),
        ],
        dim=1,
    )
    largest = rows.diagonal(dim1=1, dim2=2).argmax(dim=1)
    return torch.nn.functional.normalize(
        rows[torch.arange(len(m), device=m.device), largest], dim=1
    )


# ----------------------------------------------------------------------
# Graph of the points
# ----------------------------------------------------------------------


def _neighbor_edges(points: np.ndarray, tree: cKDTree) -> np.ndarray:
    """(E, 2) edges between nearest neighbors, without the longest."""
    distances, neighbors = tree.query(points, k=NEIGHBORS + 1, workers=-1)
    source = np.repeat(np.arange(len(points)), NEIGHBORS)
    target, length = neighbors[:, 1:].ravel(), distances[:, 1:].ravel()
    keep = (length > 0) & (length <= MAX_EDGE * np.median(length))
    return np.unique(np.sort(np.stack([source[keep], target[keep]], 1), axis=1), axis=0)


def _cut_separating(
    edges: np.ndarray, points: np.ndarray, nodes: np.ndarray
) -> np.ndarray:
    """The edges without those between parts that only touch in the first frame: their
    nearest nodes move apart later."""
    tree = cKDTree(nodes[0])
    spacing = np.median(tree.query(nodes[0], k=2)[0][:, 1])
    distances = np.linalg.norm(nodes[:, :, None] - nodes[:, None], axis=-1)
    apart = (distances - distances[0]).max(axis=0) > MAX_SEPARATION * spacing
    owner = tree.query(points, workers=-1)[1]
    return edges[~apart[owner[edges[:, 0]], owner[edges[:, 1]]]]


def _attach_fragments(
    edges: np.ndarray, points: np.ndarray, num_nodes: int
) -> np.ndarray:
    """The edges with one more per group of points that no node (the first points)
    reaches, to the nearest point that one does: it would stay behind otherwise."""
    count, group = connected_components(
        coo_matrix(
            (np.ones(len(edges)), (edges[:, 0], edges[:, 1])),
            shape=(len(points), len(points)),
        ),
        directed=False,
    )
    reached = np.zeros(count, dtype=bool)
    reached[group[:num_nodes]] = True
    home, lost = np.flatnonzero(reached[group]), np.flatnonzero(~reached[group])
    if len(lost) == 0:
        return edges
    distances, nearest = cKDTree(points[home]).query(points[lost], workers=-1)
    order = np.argsort(distances)
    _, first = np.unique(group[lost][order], return_index=True)
    closest = order[first]
    links = np.stack([lost[closest], home[nearest[closest]]], axis=1)
    return np.concatenate([edges, links])
