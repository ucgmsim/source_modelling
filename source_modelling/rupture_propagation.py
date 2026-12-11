"""
Rupture Propagation Module

This module provides functions for computing likely rupture paths from
information about the distances between faults.

References
----------
To understand the purpose and implementation of the algorithms in the
'Rupture Propagation' page[0] on the source modelling wiki.

[0]: https://github.com/ucgmsim/source_modelling/wiki/Rupture-Propagation
"""

import itertools
import random
import warnings
from collections import defaultdict, namedtuple
from collections.abc import Generator
from typing import Literal, overload

import networkx as nx
import numpy as np
from networkx.algorithms.tree import mst

from source_modelling import sources
from source_modelling.crs import check_same_crs, wgs_depth_to_projected

DistanceGraph = dict[str, dict[str, float]]
Tree = dict[str, str | None]


def spanning_tree_with_probabilities(
    graph: nx.Graph,
) -> tuple[list[nx.Graph], list[float]]:
    r"""
    Compute all spanning trees of a graph and their unnormalised weights.

    Each spanning tree T is assigned the weight:

    P(T) = \prod_{(u, v) \in T} w(u, v) * \prod_{(u, v) \notin T}(1 - w(u, v)),

    where w(u, v) is the weight of the edge between u and v. Subgraphs that
    are not spanning trees are not enumerated, so these weights do not in
    general sum to 1. Divide by their sum to obtain probabilities conditioned
    on the outcome being a spanning tree.

    Parameters
    ----------
    graph : nx.Graph
        Graph with weighted edges.

    Returns
    -------
    list[nx.Graph]
        A list of spanning trees of the graph.
    list[float]
        The unnormalised weight P(T) of each spanning tree, in the same order
        as the list of trees.
    """

    trees = []
    probabilities = []

    for tree in mst.SpanningTreeIterator(graph):  # ty: ignore[invalid-argument-type]
        p_tree = 1.0
        for u, v in graph.edges:
            if tree.has_edge(u, v):
                p_tree *= graph[u][v]["weight"]
            else:
                p_tree *= 1 - graph[u][v]["weight"]
        trees.append(tree)
        probabilities.append(p_tree)

    return trees, probabilities


@overload
def sampled_spanning_tree(
    graph: nx.Graph, n_samples: Literal[1] = ...
) -> nx.Graph:  # numpydoc ignore=GL08
    ...


@overload
def sampled_spanning_tree(
    graph: nx.Graph, n_samples: int
) -> list[nx.Graph] | nx.Graph:  # numpydoc ignore=GL08
    ...


def sampled_spanning_tree(
    graph: nx.Graph, n_samples: int = 1
) -> list[nx.Graph] | nx.Graph:
    r"""
    Sample spanning trees from a graph based on edge weights.

    Trees are sampled according to their probabilities, which are defined as:

    P(T) = \prod_{(u, v) \in T} w(u, v) * \prod_{(u, v) \notin T} (1 - w(u, v)),

    where w(u, v) is the weight of the edge between nodes u and v.

    Parameters
    ----------
    graph : nx.Graph
        The graph from which to sample the spanning trees. Higher weighted edges
        are more likely to be included.
    n_samples : int, optional
        The number of trees to sample. Default is 1.

    Returns
    -------
    list[nx.Graph] or nx.Graph
        A list of sampled spanning trees, or a graph if `n_samples = 1`.

    Raises
    ------
    ValueError
        If `graph` is not connected.
    """
    if not nx.is_connected(graph):
        raise ValueError("The graph must be connected to find a spanning tree.")
    weight_graph = graph.copy()
    for u, v in weight_graph.edges:
        weight_graph[u][v]["weight"] /= 1 - weight_graph[u][v]["weight"]

    # `nx.random_spanning_tree` has a warning related to a deprecated use of
    # the `nx.total_spanning_tree_weight` function.  Because we don't cause
    # the deprecation, the warning is silenced (and should be removed when
    # the function is updated in networkx code).
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", category=DeprecationWarning, module="networkx"
        )
        trees = [
            nx.random_spanning_tree(weight_graph, weight="weight")
            for _ in range(n_samples)
        ]

    if n_samples == 1:
        return trees[0]

    return trees


def graph_to_tree(tree: nx.DiGraph) -> Tree:
    """
    Convert a directed graph to a tree representation.

    Parameters
    ----------
    tree : nx.DiGraph
        Directed acyclic graph to be converted into a tree.

    Returns
    -------
    Tree
        A dictionary where each key is a node, and the value is its parent node.
        The root node is mapped to `None`.
    """
    root = tree_root(tree)
    return {v: u for u, v in tree.edges} | {root: None}


def tree_root(tree: nx.DiGraph) -> str:
    """
    Identify the root of a directed tree.

    The root node is defined as the node with no incoming edges.

    Parameters
    ----------
    tree : nx.DiGraph
        Directed acyclic graph representing the tree.

    Returns
    -------
    str
        The root node of the tree.
    """
    return next(n for n in tree.nodes if tree.in_degree(n) == 0)


def select_top_spanning_trees(
    graph: nx.Graph, probability_threshold: float
) -> list[nx.Graph]:
    r"""
    Generate a list of top spanning trees from a graph based on a probability threshold.

    The list will containing the smallest number of spanning trees such that

    \sum P(T) >= probability_threshold

    Parameters
    ----------
    graph : nx.Graph
        The input graph from which to generate spanning trees. Edge
        weights are probabilities of inclusion in the range [0, 1).
    probability_threshold : float
        The cumulative probability threshold to determine the number of spanning trees to return.

    Returns
    -------
    list of nx.Graph
        A list of spanning trees that cumulatively meet or exceed the probability threshold.
    """
    weighted_graph = graph.copy()
    # See https://github.com/ucgmsim/source_modelling/wiki/Rupture-Propagation#using-networkx-to-order-spanning-trees
    # First pass converts the graph into one with weights appropriate
    # for finding spanning trees by probability.
    for node_u, node_v in weighted_graph.edges:
        weighted_graph[node_u][node_v]["weight"] /= (
            1 - weighted_graph[node_u][node_v]["weight"]
        )

    # Used to compute the marginal probability of spanning trees
    total_tree_weight = nx.number_of_spanning_trees(weighted_graph, weight="weight")

    # Second pass computes log of edge-weights so that spanning tree
    # iterator returns trees in descending order of probability.
    for node_u, node_v in weighted_graph.edges:
        edge_weight = weighted_graph[node_u][node_v]["weight"]
        weighted_graph[node_u][node_v]["weight"] = np.log(edge_weight)

    cumulative_tree_weight = 0.0
    spanning_trees = []

    for spanning_tree in mst.SpanningTreeIterator(weighted_graph, minimum=False):  # ty: ignore[invalid-argument-type]
        spanning_trees.append(spanning_tree)
        tree_log_probability = sum(
            spanning_tree[node_u][node_v]["weight"]
            for node_u, node_v in spanning_tree.edges
        )
        cumulative_tree_weight += np.exp(tree_log_probability)

        if cumulative_tree_weight / total_tree_weight >= probability_threshold:
            break

    return spanning_trees


def most_likely_spanning_tree(graph: nx.Graph) -> nx.Graph:
    """
    Generate the most likely spanning tree for a probability graph G.

    Edges of equal probability are taken in order of increasing
    ``distance`` where the edges have that attribute (as those built
    by :func:`probability_graph` do).

    Parameters
    ----------
    graph : nx.Graph
        The input graph from which to generate spanning trees. Edge
        weights are probabilities of inclusion in the range [0, 1).
        An optional ``distance`` edge attribute breaks ties between
        edges of equal weight.

    Returns
    -------
    nx.Graph
        The most likely maximum spanning tree for this graph. Edge
        weights are the log-odds, log(w / (1 - w)), of the input weights.

    Raises
    ------
    ValueError
        If `graph` is not connected.
    """
    if not nx.is_connected(graph):
        raise ValueError("The graph must be connected to find a spanning tree.")
    weighted_graph = graph.copy()

    # See `select_top_spanning_trees` for an explanation of what the following
    # loop does. This is just the same except we combine the two passes into one step and
    # use log(w / (1 - w)) = log(w) - log(1 - w) to eliminate the division.
    for node_u, node_v in weighted_graph.edges:
        edge_weight = weighted_graph[node_u][node_v]["weight"]
        weighted_graph[node_u][node_v]["weight"] = np.log(edge_weight) - np.log(
            1 - edge_weight
        )

    # Kruskal's algorithm, with the sort key extended by distance. The
    # sort is stable, so edges that tie on both keys keep insertion order,
    # which is what nx.maximum_spanning_tree would do for every tie.
    edges = sorted(
        weighted_graph.edges(data=True),
        key=lambda edge: (-edge[2]["weight"], edge[2].get("distance", 0.0)),
    )
    tree = nx.Graph()
    tree.add_nodes_from(weighted_graph.nodes(data=True))
    components = nx.utils.UnionFind(weighted_graph.nodes)
    for node_u, node_v, data in edges:
        if components[node_u] != components[node_v]:
            components.union(node_u, node_v)
            tree.add_edge(node_u, node_v, **data)
    return tree


JumpPair = namedtuple("JumpPair", ["from_point", "to_point"])


def shaw_dieterich_distance_model(distance: float, d0: float, delta: float) -> float:
    """
    Calculate fault jump probabilities using the Shaw-Dieterich distance model.

    This model computes the likelihood of a rupture propagating between two faults
    based on their separation distance and physical parameters.

    Parameters
    ----------
    distance : float
        The distance between two faults (in kilometres).
    d0 : float
        The characteristic distance parameter (in kilometres).
    delta : float
        The characteristic slip distance parameter (in kilometres).

    Returns
    -------
    float
        The calculated probability, clipped to a maximum of 1.

    References
    ----------
    [0] Shaw, B. E., & Dieterich, J. H. (2007). Probabilities for jumping fault
        segment stepovers. *Geophysical Research Letters*, 34(1).
    """
    return min(1, np.exp(-(distance - delta) / d0))


def prune_distance_graph(
    distances: DistanceGraph, cutoff: float, tolerance: float = 100.0
) -> DistanceGraph:
    """
    Remove edges from a distance graph that exceed a cutoff.

    Parameters
    ----------
    distances : DistanceGraph
        A dictionary representing the graph of distances between faults.
    cutoff : float
        The maximum allowed distance (in metres) for edges in the graph.
        A pair at exactly the cutoff is kept: the cutoff is a maximum
        separation, as in the rupture-set construction that it mirrors.
    tolerance : float, optional
        Allowance (in metres) added to the cutoff. Default is 100 m. The
        separations here are measured on the continuous fault surfaces,
        whereas a rupture set (e.g. the NZ NSHM 2022, built with a 15 km
        jump limit) measured them on its own discretised subsections, so a
        pair that the rupture set admitted at the limit can be measured a
        few tens of metres beyond it. Without the allowance such ruptures
        would be reported as disconnected.

    Returns
    -------
    DistanceGraph
        A pruned copy of the input distance graph, containing only edges with
        distances less than or equal to the cutoff plus the tolerance.
    """
    limit = cutoff + tolerance
    return {
        fault_u: {
            fault_v: distance
            for fault_v, distance in neighbours_fault_u.items()
            if distance <= limit
        }
        for fault_u, neighbours_fault_u in distances.items()
    }


def probability_graph(
    distances: DistanceGraph, d0: float = 3, delta: float = 1
) -> nx.Graph:
    """
    Convert a distance graph into a probability graph.

    The edge probabilities are computed using the Shaw-Dieterich model, and they
    represent the likelihood of rupture propagation between faults. Each edge
    probability is capped at 0.99 for numerical stability.

    Parameters
    ----------
    distances : DistanceGraph
        A dictionary representing distances between faults.
    d0 : float, optional
        The `d0` parameter for the Shaw-Dieterich model (in kilometres). Default is 3.
    delta : float, optional
        The `delta` parameter for the Shaw-Dieterich model (in kilometres). Default is 1.

    Returns
    -------
    nx.Graph
        An undirected graph where edges are weighted by probabilities of rupture
        propagation between faults. Each edge also carries its separation, in
        the units of `distances`, as ``distance``, which
        :func:`most_likely_spanning_tree` uses to break ties between edges
        at the probability cap.
    """

    return nx.from_dict_of_dicts(
        {
            fault_u: {
                fault_v: {
                    "weight": min(
                        shaw_dieterich_distance_model(distance / 1000, d0, delta), 0.99
                    ),
                    "distance": distance,
                }
                for fault_v, distance in neighbours_fault_u.items()
            }
            for fault_u, neighbours_fault_u in distances.items()
        },
        create_using=nx.Graph,
    )


def distance_between(
    source_a: sources.IsSource,
    source_b: sources.IsSource,
    source_a_point: np.ndarray,
    source_b_point: np.ndarray,
) -> float:
    """
    Calculate the distance between two points on different sources.

    This function converts local fault coordinates to coordinates in the
    projected CRS of the sources and returns the straight-line (3D)
    distance between them in that CRS.

    Parameters
    ----------
    source_a : sources.IsSource
        The first source object.
    source_b : sources.IsSource
        The second source object.
    source_a_point : np.ndarray
        The local coordinates on the first source.
    source_b_point : np.ndarray
        The local coordinates on the second source.

    Returns
    -------
    float
        The distance between the two points in metres.

    Raises
    ------
    ValueError
        If the sources do not have the same CRS.
    """
    crs = check_same_crs(source_a, source_b)
    point_a = wgs_depth_to_projected(
        source_a.fault_coordinates_to_wgs_depth_coordinates(source_a_point), crs
    )
    point_b = wgs_depth_to_projected(
        source_b.fault_coordinates_to_wgs_depth_coordinates(source_b_point), crs
    )
    return float(np.linalg.norm(point_a - point_b))


def sample_rupture_propagation(
    sources_map: dict[str, sources.IsSource],
    initial_source: str | None = None,
    initial_source_distribution: dict[str, float] | None = None,
    strategy: Literal["random", "maximising"] = "random",
    jump_impossibility_limit_distance: int = 15000,
) -> Tree:
    """
    Generate a rupture causality tree from source faults.

    The rupture tree is constructed by sampling a spanning tree from a graph of
    faults, where edge probabilities represent the likelihood of rupture
    propagation between faults. The Shaw-Dieterich distance model is used to
    compute these probabilities.

    Parameters
    ----------
    sources_map : dict[str, sources.IsSource]
        A mapping of fault names to their corresponding source objects.
        All sources must have the same CRS; distances are measured in it.
    initial_source : str, optional
        The fault to use as the root of the rupture tree. If not provided, the root
        is selected randomly based on the possible valid rupture trees.
    initial_source_distribution : dict[str, float], optional
        A probability distribution over the initial sources. Cannot be specified
        alongside `initial_source`.
    strategy : `random` or `maximising`
        The sampling strategy for the rupture propagation tree. If
        `strategy=random`, then a spanning tree is sampled randomly
        according to it's probability via `sampled_spanning_tree`. If
        `strategy=maximising`, only the most likely spanning tree is used,
        see `most_likely_spanning_tree`.
    jump_impossibility_limit_distance : int, optional
        The maximum distance (in metres) for a fault-to-fault jump to be considered
        possible. Default is 15,000.

    Returns
    -------
    Tree
        A tree representing rupture causality, where each node's value is its
        parent in the tree. The root has a value of `None`.

    Raises
    ------
    ValueError
        If both `initial_source` and `initial_source_distribution` are
        given, or if the sources do not all have the same CRS.
    """

    if initial_source and initial_source_distribution:
        raise ValueError(
            "Cannot specify an initial source and initial source distribution at the same time."
        )
    # Distance is symmetric, so solve for the closest points once per pair.
    distance_graph: DistanceGraph = {source_name: {} for source_name in sources_map}
    for (source_a_name, source_a), (source_b_name, source_b) in itertools.combinations(
        sources_map.items(), 2
    ):
        distance = distance_between(
            source_a,
            source_b,
            *sources.closest_point_between_sources(source_a, source_b),
        )
        distance_graph[source_a_name][source_b_name] = distance
        distance_graph[source_b_name][source_a_name] = distance
    # Prune the distance graph to remove physically impossible jumps.
    distance_graph = prune_distance_graph(
        distance_graph, jump_impossibility_limit_distance
    )
    # Convert the distance graph to a probability graph.
    jump_probability_graph = probability_graph(distance_graph)
    tree_sampler = (
        sampled_spanning_tree if strategy == "random" else most_likely_spanning_tree
    )

    if not initial_source:
        initial_source_distribution = initial_source_distribution or {
            source: 1.0 / len(sources_map) for source in sources_map
        }
        initial_source = random.choices(
            list(initial_source_distribution),
            k=1,
            weights=list(initial_source_distribution.values()),
        )[0]

    return graph_to_tree(
        nx.dfs_tree(tree_sampler(jump_probability_graph), initial_source)
    )


def jump_points_from_rupture_tree(
    source_map: dict[str, sources.IsSource],
    rupture_causality_tree: Tree,
    min_depth: float | None = None,
) -> dict[str, JumpPair]:
    """
    Extract jump points between faults from a rupture causality tree.

    Jump points indicate the locations on each fault where a rupture propagates
    from the parent fault to the child fault.

    Parameters
    ----------
    source_map : dict[str, sources.IsSource]
        A mapping of fault names to their corresponding source objects.
    rupture_causality_tree : Tree
        A rupture causality tree.
    min_depth : float | None, optional
        The minimum depth to consider jumping between, in kilometres, or
        ``None`` to allow jumps at all depths.

    Returns
    -------
    dict[str, JumpPair]
        A dictionary mapping fault names to their jump points. Each jump point is
        represented as a `JumpPair` containing the source and destination points.
    """
    jump_points = {}
    for source, parent in rupture_causality_tree.items():
        if parent is None:
            continue
        elif min_depth is not None:
            source_a = source_map[source]
            source_b = source_map[parent]
            depth = min(
                min_depth,
                # HACK: factor of 0.99 is used here because the closest points
                # solver will not work if the minimum depth is precisely the
                # bottom-edge of the fault. If the closest point is the bottom
                # depth then this will still recover that, but a proper
                # treatment of the degenerate case would require specialising
                # the solver.
                0.99 * source_a.bottom_m / 1000,
                0.99 * source_b.bottom_m / 1000,
            )
            source_point, parent_point = sources.closest_points_beneath(
                source_a, source_b, depth
            )
        else:
            source_point, parent_point = sources.closest_point_between_sources(
                source_map[source],
                source_map[parent],
            )
        jump_points[source] = JumpPair(parent_point, source_point)
    return jump_points


def tree_nodes_in_order(tree: Tree) -> Generator[str, None, None]:
    """
    Generate nodes of a tree in topologically sorted order.

    Parameters
    ----------
    tree : Tree
        A rupture causality tree where keys are nodes, and values are their parent nodes.

    Yields
    ------
    str
        The next node in the topologically sorted order.
    """
    tree_child_map = defaultdict(list)
    for cur, parent in tree.items():
        if parent:
            tree_child_map[parent].append(cur)

    def in_order_traversal(
        node: str,
    ) -> Generator[str, None, None]:  # numpydoc ignore=GL08
        yield node
        for child in tree_child_map[node]:
            yield from in_order_traversal(child)

    initial_fault = next(cur for cur, parent in tree.items() if not parent)
    yield from in_order_traversal(initial_fault)
