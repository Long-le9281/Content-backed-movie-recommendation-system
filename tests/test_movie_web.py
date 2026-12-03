"""Tests for the movie web graph state used by the Streamlit app."""

from __future__ import annotations

import math
import unittest

import pandas as pd

from movie_recommender.ui.movie_web import (
    GENRE_COLOURS,
    LAYOUT_DISTANCE_POWER,
    OTHER_COLOUR,
    PIXELS_PER_UNIT,
    YOU,
    MovieWeb,
    colour_genre,
    distance,
    layout_distance,
    movie_label,
    pretty_terms,
)


CATALOG = pd.DataFrame(
    {
        "movieId": [1, 2, 3, 4, 5],
        "primaryTitle": ["The Shining", "Alien", "Psycho", "Heat", "Ronin"],
        "startYear": [1980, 1979, None, 1995, 1998],
        "genres_imdb": ["Drama,Horror", "Horror,Sci-Fi", "Horror,Mystery", "Action,Crime", "Western"],
    }
).set_index("movieId")


def core_web() -> MovieWeb:
    """You -> seed 1, You -> rec 2, and an expanded neighbour 3 of 2."""
    web = MovieWeb()
    web.set_core([(1, 0.6)], [(2, 0.4)])
    web.add_node(3, "neighbour")
    web.add_edge(2, 3, 0.3)
    return web


class MovieWebTests(unittest.TestCase):
    def test_edges_are_undirected_and_keep_the_best_score(self) -> None:
        web = MovieWeb()
        web.add_node(1, "neighbour")
        web.add_node(2, "neighbour")

        web.add_edge(1, 2, 0.3)
        web.add_edge(2, 1, 0.5)
        web.add_edge(1, 2, 0.1)

        self.assertEqual(web.edges, {frozenset((1, 2)): 0.5})

    def test_self_loops_and_unknown_nodes_are_ignored(self) -> None:
        web = MovieWeb()
        web.add_node(1, "neighbour")

        web.add_edge(1, 1, 0.9)
        web.add_edge(1, 99, 0.9)

        self.assertEqual(web.edges, {})

    def test_add_node_never_downgrades_a_movie(self) -> None:
        web = MovieWeb()
        web.add_node(1, "seed")
        web.add_node(1, "neighbour")

        self.assertEqual(web.nodes[1], "seed")

    def test_set_core_links_profile_to_seeds_and_recommendations(self) -> None:
        web = core_web()

        self.assertEqual(web.nodes, {YOU: "you", 1: "seed", 2: "rec", 3: "neighbour"})
        self.assertEqual(web.edges[frozenset((YOU, 1))], 0.6)
        self.assertEqual(web.edges[frozenset((YOU, 2))], 0.4)
        self.assertEqual(web.links_of(2), [(YOU, 0.4), (3, 0.3)])

    def test_new_core_keeps_expanded_movies_and_drops_orphans(self) -> None:
        web = core_web()

        web.set_core([(4, 0.7)], [(5, 0.35)])

        # Old seed 1 was only linked to You, so it goes; 2 and 3 stay linked.
        self.assertEqual(web.nodes, {2: "neighbour", 3: "neighbour", YOU: "you", 4: "seed", 5: "rec"})
        self.assertNotIn(frozenset((YOU, 2)), web.edges)

    def test_empty_core_clears_a_web_with_only_profile_links(self) -> None:
        web = MovieWeb()
        web.set_core([(1, 0.6)], [(2, 0.4)])

        web.set_core([], [])

        self.assertEqual(web.nodes, {})
        self.assertEqual(web.edges, {})

    def test_remove_node_drops_its_edges_and_orphans(self) -> None:
        web = core_web()

        web.remove_node(2)

        self.assertEqual(set(web.nodes), {YOU, 1})
        self.assertEqual(set(web.edges), {frozenset((YOU, 1))})

    def test_layout_uses_transformed_cosine_distance(self) -> None:
        web = core_web()

        positions = web.layout()

        self.assertEqual(positions[YOU], (0.0, 0.0))
        self.assertAlmostEqual(
            math.dist(positions[YOU], positions[1]), 0.4**LAYOUT_DISTANCE_POWER
        )
        self.assertAlmostEqual(
            math.dist(positions[YOU], positions[2]), 0.6**LAYOUT_DISTANCE_POWER
        )
        self.assertAlmostEqual(
            math.dist(positions[2], positions[3]), 0.7**LAYOUT_DISTANCE_POWER
        )

    def test_single_liked_movie_sits_on_top_of_you(self) -> None:
        web = MovieWeb()
        # One liked movie: the profile is its own vector, so similarity is 1.
        web.set_core([(1, 1.0)], [(2, 0.45), (3, 0.4)])

        positions = web.layout()

        self.assertEqual(positions[1], positions[YOU])
        self.assertAlmostEqual(
            math.dist(positions[YOU], positions[2]), 0.55**LAYOUT_DISTANCE_POWER
        )
        self.assertLess(
            math.dist(positions[YOU], positions[2]),
            math.dist(positions[YOU], positions[3]),
        )
        self.assertNotEqual(positions[2], positions[3])

    def test_layout_keeps_existing_positions_and_is_deterministic(self) -> None:
        web = core_web()
        first = web.layout()
        web.add_node(4, "neighbour")
        web.add_edge(3, 4, 0.2)

        second = web.layout(first)

        self.assertEqual(set(second), set(web.nodes))
        for node, position in first.items():
            self.assertEqual(second[node], position)
        self.assertAlmostEqual(
            math.dist(second[3], second[4]), 0.8**LAYOUT_DISTANCE_POWER
        )
        self.assertEqual(web.layout(), web.layout())

    def test_layout_places_a_disconnected_group_beside_the_web(self) -> None:
        web = MovieWeb()
        for node in (1, 2, 3, 4):
            web.add_node(node, "neighbour")
        web.add_edge(1, 2, 0.5)
        web.add_edge(3, 4, 0.3)

        positions = web.layout()

        self.assertAlmostEqual(
            math.dist(positions[1], positions[2]), 0.5**LAYOUT_DISTANCE_POWER
        )
        self.assertAlmostEqual(
            math.dist(positions[3], positions[4]), 0.7**LAYOUT_DISTANCE_POWER
        )
        self.assertEqual(len(set(positions.values())), 4)

    def test_distance_is_clamped_cosine_distance(self) -> None:
        self.assertAlmostEqual(distance(0.25), 0.75)
        self.assertEqual(distance(1.2), 0.0)
        self.assertEqual(distance(-0.1), 1.0)

    def test_layout_distance_is_squared_cosine_distance(self) -> None:
        self.assertEqual(LAYOUT_DISTANCE_POWER, 2.0)
        self.assertAlmostEqual(layout_distance(0.2), 0.8**2)
        self.assertAlmostEqual(layout_distance(1.0), 0.0)
        self.assertGreater(layout_distance(0.2), layout_distance(0.3))

    def test_rings_mark_similarity_around_you(self) -> None:
        web = MovieWeb()
        web.set_core([(1, 0.6), (2, 0.55)], [(3, 0.25), (4, 0.3)])
        positions = web.layout()

        rings = [e for e in web.to_cytoscape(CATALOG, positions) if e.get("classes") == "ring"]

        # Inner to outer, stopping at the first ring beyond the farthest movie
        # (similarity 0.25 -> length 0.75**2, so the 0.2 ring is the last).
        self.assertEqual(
            [ring["data"]["label"] for ring in rings],
            [f"similarity {s}" for s in ("0.9", "0.8", "0.7", "0.6", "0.5", "0.4", "0.3", "0.2")],
        )
        for ring in rings:
            similarity = float(ring["data"]["label"].split()[-1])
            self.assertEqual(ring["position"], {"x": 0.0, "y": 0.0})
            self.assertAlmostEqual(
                ring["data"]["size"], 2 * (1 - similarity) ** 2 * PIXELS_PER_UNIT, places=0
            )
            self.assertFalse(ring["selectable"])
            self.assertFalse(ring["grabbable"])
        # Rings are decoration: clicking can never select one.
        self.assertTrue(all(ring["data"]["id"] not in web.element_ids() for ring in rings))

    def test_no_rings_without_a_profile(self) -> None:
        web = MovieWeb()
        web.add_node(1, "neighbour")
        web.add_node(2, "neighbour")
        web.add_edge(1, 2, 0.5)

        elements = web.to_cytoscape(CATALOG, web.layout())

        self.assertFalse(any(e.get("classes") == "ring" for e in elements))

    def test_to_cytoscape_builds_nodes_edges_and_selection(self) -> None:
        web = core_web()
        positions = web.layout()

        elements = [
            e for e in web.to_cytoscape(CATALOG, positions) if e.get("classes") != "ring"
        ]

        nodes = {e["data"]["id"]: e for e in elements if "source" not in e["data"]}
        edges = {e["data"]["id"]: e for e in elements if "source" in e["data"]}
        self.assertEqual(set(nodes), {"you", "1", "2", "3"})
        self.assertEqual(nodes["1"]["classes"], "seed")
        self.assertEqual(nodes["1"]["data"]["label"], "The Shining (1980)")
        self.assertEqual(nodes["3"]["data"]["label"], "Psycho")
        self.assertEqual(nodes["2"]["data"]["colour"], GENRE_COLOURS["Horror"])
        # Selection is never baked in (it would loop through the component).
        self.assertTrue(all("selected" not in element for element in elements))
        self.assertTrue(all(edge["selectable"] is False for edge in edges.values()))
        self.assertTrue(all(node["grabbable"] is False for node in nodes.values()))
        self.assertEqual(nodes["you"]["position"], {"x": 0.0, "y": 0.0})
        seed_position = nodes["1"]["position"]
        self.assertAlmostEqual(
            math.hypot(seed_position["x"], seed_position["y"]),
            0.4**LAYOUT_DISTANCE_POWER * PIXELS_PER_UNIT,
            places=0,
        )
        self.assertEqual(edges["1~you"]["classes"], "seed-link")
        self.assertEqual(edges["2~you"]["classes"], "rec-link")
        self.assertEqual(edges["2~3"]["classes"], "link")
        self.assertEqual(web.element_ids(), {"you": YOU, "1": 1, "2": 2, "3": 3})


class HelperTests(unittest.TestCase):
    def test_pretty_terms_hide_crew_ids_and_dedupe(self) -> None:
        terms = ["director_nm1", "horror", "director_nm2", "writer_nm3"]

        self.assertEqual(pretty_terms(terms), ["same director", "horror", "same writer"])

    def test_colour_genre_prefers_distinctive_genres(self) -> None:
        self.assertEqual(colour_genre("Drama,Horror"), ("Horror", GENRE_COLOURS["Horror"]))
        self.assertEqual(colour_genre("Western"), ("Western", OTHER_COLOUR))
        self.assertEqual(colour_genre(None), ("Other", OTHER_COLOUR))

    def test_movie_label_adds_year_when_known(self) -> None:
        self.assertEqual(movie_label(CATALOG, 2), "Alien (1979)")
        self.assertEqual(movie_label(CATALOG, 3), "Psycho")


if __name__ == "__main__":
    unittest.main()
