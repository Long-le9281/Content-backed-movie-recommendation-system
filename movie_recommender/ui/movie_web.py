"""Graph state for the interactive movie web, kept free of Streamlit so it can be tested.

The web has one ``you`` node (the taste profile), the liked ``seed`` movies, the
``rec`` movies recommended from the profile, and ``neighbour`` movies added by
expanding a node. Edges are undirected and carry a cosine similarity.

On screen, link length is the squared cosine distance, (1 - cosine
similarity) ** 2, times a fixed scale, so a length means the same similarity
in every web. Labelled rings around You mark similarity 0.9, 0.8, ..., so any
movie's similarity to the profile can be read straight off the graph.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable

import pandas as pd


YOU = "you"
PIXELS_PER_UNIT = 1500.0  # screen length of transformed distance 1.0
# Link length is (1 - cosine similarity) ** power. Squaring spreads the
# recommendation ring (similarity ~0.2-0.4) about twice as much as plain
# cosine distance, while liked movies (cosine distance ~0.3-0.45 from their
# average) still keep clear of the star and each other; powers of 3 and up
# pile them on top of it. The similarity rings use the same mapping, so any
# length can still be read off as a similarity.
LAYOUT_DISTANCE_POWER = 2.0
# Faint circles around You, labelled with the similarity they mark.
RING_SIMILARITIES = (0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0)
RING_PREFIX = "ring-"
_ANGLES = [2 * math.pi * step / 72 for step in range(72)]
_ENOUGH_ROOM = 0.3  # clearance beyond this does not make a spot any better

# Higher rank wins when a movie is added again under a different role, so a
# liked movie never turns back into a plain neighbour.
KIND_RANK = {"neighbour": 0, "rec": 1, "seed": 2, "you": 3}

# IMDb lists genres alphabetically, so the first one is rarely the most telling.
# A movie is coloured by the first genre in this order that it has.
GENRE_COLOURS = {
    "Animation": "#9467bd",
    "Horror": "#d62728",
    "Sci-Fi": "#2ca02c",
    "Documentary": "#17becf",
    "Romance": "#e377c2",
    "Comedy": "#e7ba52",
    "Crime": "#8c564b",
    "Thriller": "#393b79",
    "Fantasy": "#bcbd22",
    "Action": "#e6550d",
    "Adventure": "#fd8d3c",
    "Mystery": "#6b6ecf",
    "Drama": "#3182bd",
}
OTHER_COLOUR = "#9e9e9e"


def edge_key(a: Any, b: Any) -> frozenset:
    return frozenset((a, b))


def distance(similarity: float) -> float:
    """Cosine distance for a cosine similarity, clamped to [0, 1]."""
    return 1.0 - min(max(float(similarity), 0.0), 1.0)


def layout_distance(similarity: float) -> float:
    """On-screen length, in units, for a link with this cosine similarity."""
    return distance(similarity) ** LAYOUT_DISTANCE_POWER


def colour_genre(genres: Any) -> tuple[str, str]:
    """Return the genre a movie is coloured by and its colour."""
    listed = [part.strip() for part in str(genres or "").split(",") if part.strip()]
    for genre, colour in GENRE_COLOURS.items():
        if genre in listed:
            return genre, colour
    return (listed[0] if listed else "Other"), OTHER_COLOUR


def pretty_term(term: str) -> str:
    """Make a TF-IDF term readable; crew IDs have no names in the dataset."""
    if term.startswith("director_"):
        return "same director"
    if term.startswith("writer_"):
        return "same writer"
    return term


def pretty_terms(terms: Iterable[str]) -> list[str]:
    """Readable terms in order, each shown once."""
    return list(dict.fromkeys(pretty_term(term) for term in terms))


def movie_label(movies: pd.DataFrame, movie_id: Any) -> str:
    """``Title (Year)`` for a movie in a catalog indexed by movieId."""
    row = movies.loc[movie_id]
    title = str(row["primaryTitle"])
    year = pd.to_numeric(row.get("startYear"), errors="coerce")
    return f"{title} ({int(year)})" if pd.notna(year) else title


@dataclass
class MovieWeb:
    nodes: dict[Any, str] = field(default_factory=dict)
    edges: dict[frozenset, float] = field(default_factory=dict)

    def reset(self) -> None:
        self.nodes.clear()
        self.edges.clear()

    def add_node(self, node: Any, kind: str) -> None:
        current = self.nodes.get(node)
        if current is None or KIND_RANK[kind] > KIND_RANK[current]:
            self.nodes[node] = kind

    def add_edge(self, a: Any, b: Any, score: float) -> None:
        """Link two existing nodes, keeping the higher score if already linked."""
        if a == b or a not in self.nodes or b not in self.nodes:
            return
        key = edge_key(a, b)
        self.edges[key] = max(score, self.edges.get(key, score))

    def links_of(self, node: Any) -> list[tuple[Any, float]]:
        """Neighbouring nodes and edge scores, strongest first."""
        links = [
            (next(iter(key - {node})), score)
            for key, score in self.edges.items()
            if node in key
        ]
        return sorted(links, key=lambda link: link[1], reverse=True)

    def remove_node(self, node: Any) -> None:
        """Remove a node, its edges, and any node left with no edges."""
        self.nodes.pop(node, None)
        self.edges = {key: score for key, score in self.edges.items() if node not in key}
        self._prune()

    def _prune(self) -> None:
        linked = set().union(*self.edges) if self.edges else set()
        self.nodes = {
            node: kind for node, kind in self.nodes.items() if node == YOU or node in linked
        }
        if set(self.nodes) == {YOU}:
            self.nodes.clear()

    def set_core(
        self, seeds: list[tuple[Any, float]], recs: list[tuple[Any, float]]
    ) -> None:
        """Replace the profile, liked movies, and recommendation ring.

        Both lists hold ``(movieId, cosine similarity to the profile)``. Movies
        expanded earlier stay in the web; old seeds and recommendations that
        are still linked to something become plain neighbours.
        """
        self.edges = {key: score for key, score in self.edges.items() if YOU not in key}
        for node, kind in self.nodes.items():
            if kind in ("seed", "rec"):
                self.nodes[node] = "neighbour"
        if not seeds:
            self._prune()
            return
        self.nodes[YOU] = "you"
        for seed, score in seeds:
            self.nodes[seed] = "seed"
            self.add_edge(YOU, seed, score)
        for movie_id, score in recs:
            self.add_node(movie_id, "rec")
            self.add_edge(YOU, movie_id, score)
        self._prune()

    def element_ids(self) -> dict[str, Any]:
        """Map Cytoscape node element IDs back to node IDs (links can't be clicked)."""
        return {str(node): node for node in self.nodes}

    @staticmethod
    def _edge_id(key: frozenset) -> str:
        return "~".join(sorted(str(node) for node in key))

    def layout(
        self, previous: dict[Any, tuple[float, float]] | None = None
    ) -> dict[Any, tuple[float, float]]:
        """Return node positions, in units of transformed cosine distance.

        Nodes that already have a position in ``previous`` stay where they
        are, so the web does not jump around as it grows. Each new node goes
        ``layout_distance(similarity)`` away from its most similar placed
        neighbour, taking the strongest links first (a maximum spanning tree).
        Its direction is the one that best matches its other links and keeps
        it clear of other nodes. Those other links can only be approximately
        the right length. Deterministic.
        """
        positions = {node: previous[node] for node in self.nodes if node in (previous or {})}
        while len(positions) < len(self.nodes):
            link = self._strongest_link_out(positions)
            if link is None:
                node = YOU if YOU in self.nodes and YOU not in positions else next(
                    node for node in self.nodes if node not in positions
                )
                right = max((x for x, _ in positions.values()), default=-1.0)
                positions[node] = (right + 1.0, 0.0) if positions else (0.0, 0.0)
                continue
            anchor, node, score = link
            positions[node] = self._best_spot(node, anchor, layout_distance(score), positions)
        return positions

    def _strongest_link_out(self, positions: dict) -> tuple[Any, Any, float] | None:
        """The highest-similarity edge from a placed node to an unplaced one."""
        best = None
        for key, score in self.edges.items():
            a, b = tuple(key)
            if (a in positions) == (b in positions):
                continue
            anchor, node = (a, b) if a in positions else (b, a)
            if best is None or score > best[2]:
                best = (anchor, node, score)
        return best

    def _best_spot(
        self, node: Any, anchor: Any, length: float, positions: dict
    ) -> tuple[float, float]:
        ax, ay = positions[anchor]
        if length <= 1e-9:
            return ax, ay
        others = [
            (positions[other], layout_distance(score))
            for other, score in self.links_of(node)
            if other in positions and other != anchor
        ]
        best_spot, best_value = (ax + length, ay), -math.inf
        for angle in _ANGLES:
            spot = (ax + length * math.cos(angle), ay + length * math.sin(angle))
            clearance = min(
                (math.dist(spot, position) for other, position in positions.items() if other != anchor),
                default=_ENOUGH_ROOM,
            )
            error = sum(abs(math.dist(spot, position) - target) for position, target in others)
            value = min(clearance, _ENOUGH_ROOM) - error
            if value > best_value + 1e-12:
                best_spot, best_value = spot, value
        return best_spot

    def to_cytoscape(
        self,
        movies: pd.DataFrame,
        positions: dict[Any, tuple[float, float]] | None = None,
        scale: float = PIXELS_PER_UNIT,
    ) -> list[dict]:
        """Build Cytoscape elements; ``movies`` is the catalog indexed by movieId.

        ``positions`` come from :meth:`layout`. The selection is deliberately
        not part of the elements: the component rebuilds the graph whenever
        its elements change and reports the selection baked into them, so
        including it would feed every click back in as a new one. Links are
        not selectable, so clicking one does nothing. Nodes are not
        grabbable, since moving one would break what its distances mean.
        """
        positions = positions or {}
        elements = self._rings(positions, scale)
        for node, kind in self.nodes.items():
            if node == YOU:
                data = {"id": YOU, "label": "You", "genre": "", "colour": "#222222"}
            else:
                genre, colour = colour_genre(movies.at[node, "genres_imdb"])
                data = {
                    "id": str(node),
                    "label": movie_label(movies, node),
                    "genre": genre,
                    "colour": colour,
                }
            # Positions encode transformed cosine distance, so nodes can't be dragged.
            element = {"data": data, "classes": kind, "grabbable": False}
            if node in positions:
                x, y = positions[node]
                element["position"] = {"x": round(x * scale, 1), "y": round(y * scale, 1)}
            elements.append(element)
        for key, score in self.edges.items():
            source, target = sorted(str(node) for node in key)
            other = next(iter(key - {YOU}), None) if YOU in key else None
            if other is None:
                classes = "link"
            else:
                classes = "seed-link" if self.nodes.get(other) == "seed" else "rec-link"
            elements.append(
                {
                    "data": {
                        "id": self._edge_id(key),
                        "source": source,
                        "target": target,
                        "w": round(float(score), 4),
                    },
                    "classes": classes,
                    "selectable": False,
                }
            )
        return elements

    def _rings(self, positions: dict[Any, tuple[float, float]], scale: float) -> list[dict]:
        """Similarity rings centred on You, out to just past the farthest movie.

        Each ring is a node drawn as an empty circle whose radius is the link
        length for its similarity. Rings can't be selected or dragged, and the
        stylesheet passes clicks through them.
        """
        if YOU not in positions:
            return []
        cx, cy = positions[YOU]
        farthest = max(
            (math.dist(positions[YOU], positions[node]) for node in self.nodes if node in positions),
            default=0.0,
        )
        rings = []
        for similarity in RING_SIMILARITIES:
            radius = layout_distance(similarity)
            rings.append(
                {
                    "data": {
                        "id": f"{RING_PREFIX}{similarity:.1f}",
                        "label": f"similarity {similarity:.1f}",
                        "colour": "#ffffff",  # the base node style maps this; rings are unfilled
                        "size": round(2 * radius * scale, 1),
                    },
                    "classes": "ring",
                    "position": {"x": round(cx * scale, 1), "y": round(cy * scale, 1)},
                    "selectable": False,
                    "grabbable": False,
                }
            )
            if radius >= farthest:
                break  # one ring beyond the farthest movie is enough
        return rings
