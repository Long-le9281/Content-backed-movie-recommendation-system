"""Focused tests for interaction building and content-based recommendations."""

from __future__ import annotations

import gzip
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

from movie_recommender.model.content_recommender import ContentRecommender
from movie_recommender.data.data_display import build_interaction_dataframe
from movie_recommender.cli.recommender_cli import load_user_ratings, main as recommender_cli_main


class ContentRecommenderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.data = pd.DataFrame(
            [
                (1, 7, 5.0, "The Shining", "Horror,Drama", "hotel,psychological", 10000, "nm_director_a", "nm_writer_a", "1980"),
                (2, 7, 5.0, "The Lighthouse", "Drama,Horror", "lighthouse,psychological", 300000, "nm_director_b", "nm_writer_b", "2019"),
                (3, 7, 5.0, "The Lighthouse", "Drama", "silent,comedy", 150, "nm_director_c", "nm_writer_c", "1937"),
                (4, 7, 5.0, "American Psycho", "Horror,Crime", "identity,psychological", 90000, "nm_director_a", "nm_writer_d", "2000"),
                (5, 8, 0.0, "Candidate", "Horror,Drama", "psychological", 500, "nm_director_a", "nm_writer_a", "2020"),
                (6, 8, 0.0, "Low Vote Candidate", "Horror,Drama", "psychological", 20, "nm_director_a", "nm_writer_a", "2021"),
                (7, 8, 0.0, "Other Candidate", "Drama,Crime", "identity", 200, "nm_director_d", "nm_writer_d", "2022"),
            ],
            columns=[
                "movieId",
                "userId",
                "rating",
                "primaryTitle",
                "genres_imdb",
                "grouped_tags",
                "numVotes",
                "directors",
                "writers",
                "startYear",
            ],
        )

    def test_features_include_directors_and_writers(self) -> None:
        recommender = ContentRecommender(data=self.data)
        recommender.build_item_embeddings()

        assert recommender.vectorizer is not None
        self.assertIn("director_nm_director_a", recommender.vectorizer.vocabulary_)
        self.assertIn("writer_nm_writer_d", recommender.vectorizer.vocabulary_)

    def test_filters_low_vote_items_and_returns_requested_unseen_count(self) -> None:
        recommender = ContentRecommender(data=self.data, min_votes=100)

        recommendations = recommender.get_top_n_recommendations(7, n=2)

        self.assertEqual(len(recommendations), 2)
        self.assertNotIn("Low Vote Candidate", recommendations["primaryTitle"].tolist())
        self.assertNotIn("The Shining", recommendations["primaryTitle"].tolist())

    def test_imdb_rating_breaks_similarity_ties_without_changing_columns(self) -> None:
        data = pd.DataFrame(
            [
                (1, "The Shining", "Horror,Drama", "haunted hotel", 10000, 7.8),
                (2, "Low Rated Match", "Horror,Drama", "haunted hotel", 1000, 3.0),
                (3, "High Rated Match", "Horror,Drama", "haunted hotel", 1000, 9.0),
            ],
            columns=[
                "movieId",
                "primaryTitle",
                "genres_imdb",
                "grouped_tags",
                "numVotes",
                "averageRating",
            ],
        )
        recommender = ContentRecommender(data=data)

        recommendations = recommender.get_top_n_recommendations_for_titles(
            ["The Shining"], n=2
        )

        self.assertEqual(recommendations.iloc[0]["primaryTitle"], "High Rated Match")
        self.assertEqual(
            recommendations.columns.tolist(),
            ["primaryTitle", "genres_imdb", "Similarity_Score"],
        )

    def test_title_profile_uses_two_liked_titles_and_excludes_them(self) -> None:
        recommender = ContentRecommender(data=self.data, min_votes=100)

        recommendations = recommender.get_top_n_recommendations_for_titles(
            ["The Shining", "American Psycho"], n=2
        )

        self.assertEqual(len(recommendations), 2)
        self.assertIn("Candidate", recommendations["primaryTitle"].tolist())
        self.assertNotIn("Low Vote Candidate", recommendations["primaryTitle"].tolist())
        self.assertTrue(
            {"The Shining", "American Psycho"}.isdisjoint(
                recommendations["primaryTitle"].tolist()
            )
        )

    def test_title_recommendations_exclude_movies_without_titles(self) -> None:
        data = pd.concat([self.data, self.data.iloc[[4, 4]].copy()], ignore_index=True)
        data.loc[7, ["movieId", "primaryTitle"]] = [8, np.nan]
        data.loc[8, ["movieId", "primaryTitle"]] = [9, ""]
        recommender = ContentRecommender(data=data, min_votes=100)

        recommendations = recommender.get_top_n_recommendations_for_titles(
            ["The Shining"], n=10
        )

        self.assertTrue(recommendations["primaryTitle"].notna().all())
        self.assertTrue(recommendations["primaryTitle"].str.strip().ne("").all())

    def test_duplicate_title_defaults_to_highest_vote_match(self) -> None:
        recommender = ContentRecommender(data=self.data, min_votes=100)
        recommender.build_item_embeddings()

        selected_movie = recommender.movie_data.iloc[
            recommender._find_title_position("The Lighthouse")
        ]

        self.assertEqual(selected_movie["movieId"], 2)

    def test_year_qualifies_duplicate_title(self) -> None:
        recommender = ContentRecommender(data=self.data, min_votes=100)
        recommender.build_item_embeddings()

        self.assertEqual(recommender._find_title_position("The Lighthouse (1937)"), 2)

    def test_missing_vote_counts_are_not_recommended(self) -> None:
        data = self.data.copy()
        data["numVotes"] = pd.array(data["numVotes"], dtype="Int64")
        data.loc[data["movieId"] == 7, "numVotes"] = pd.NA
        recommender = ContentRecommender(data=data, min_votes=100)

        recommendations = recommender.get_top_n_recommendations(7, n=5)

        self.assertNotIn("Other Candidate", recommendations["primaryTitle"].tolist())

    def test_empty_seed_features_are_reported(self) -> None:
        data = self.data.copy()
        data.loc[data["movieId"] == 1, ["genres_imdb", "grouped_tags", "directors", "writers"]] = ""
        recommender = ContentRecommender(data=data)

        with self.assertRaisesRegex(ValueError, "no usable content features"):
            recommender.get_top_n_recommendations_for_titles(["The Shining"])

    def _vector(self, recommender: ContentRecommender, movie_id: int) -> np.ndarray:
        position = recommender.movie_data.index[
            recommender.movie_data["movieId"] == movie_id
        ][0]
        return recommender.movie_feature_matrix[position].toarray().ravel()

    def test_title_profile_is_mean_of_liked_vectors(self) -> None:
        recommender = ContentRecommender(data=self.data)

        profile = recommender.build_profile_from_titles(["The Shining", "American Psycho"])

        expected = (self._vector(recommender, 1) + self._vector(recommender, 4)) / 2
        np.testing.assert_allclose(profile.toarray().ravel(), expected)

    def test_repeated_title_is_counted_once(self) -> None:
        recommender = ContentRecommender(data=self.data)

        repeated = recommender.build_profile_from_titles(
            ["The Shining", "The Shining", "American Psycho"]
        )
        single = recommender.build_profile_from_titles(["The Shining", "American Psycho"])

        np.testing.assert_allclose(repeated.toarray(), single.toarray())

    def test_single_movie_profile_is_its_own_vector(self) -> None:
        recommender = ContentRecommender(data=self.data)

        profile = recommender.build_profile_from_titles(["The Shining"])

        np.testing.assert_allclose(profile.toarray().ravel(), self._vector(recommender, 1))

    def test_movie_id_profile_without_ratings_matches_title_profile(self) -> None:
        recommender = ContentRecommender(data=self.data)

        by_id = recommender.build_profile_from_movie_ids([1, 4])
        by_title = recommender.build_profile_from_titles(["The Shining", "American Psycho"])

        np.testing.assert_allclose(by_id.toarray(), by_title.toarray())

    def test_movie_id_profile_uses_rating_weights(self) -> None:
        recommender = ContentRecommender(data=self.data)

        profile = recommender.build_profile_from_movie_ids([1, 4, 7], [5.0, 4.0, 3.0])

        expected = (2 * self._vector(recommender, 1) + 1 * self._vector(recommender, 4)) / 3
        np.testing.assert_allclose(profile.toarray().ravel(), expected)

    def test_unknown_movie_id_is_reported(self) -> None:
        recommender = ContentRecommender(data=self.data)

        with self.assertRaisesRegex(ValueError, "not found in the dataset: 999"):
            recommender.build_profile_from_movie_ids([1, 999])

    def test_movie_id_recommendations_exclude_every_listed_movie(self) -> None:
        recommender = ContentRecommender(data=self.data, min_votes=100)

        recommendations = recommender.get_top_n_recommendations_for_movie_ids(
            [1, 4, 5], [5.0, 4.5, 2.0], n=5
        )

        titles = recommendations["primaryTitle"].tolist()
        self.assertTrue({"The Shining", "American Psycho", "Candidate"}.isdisjoint(titles))
        self.assertIn("Other Candidate", titles)

    def test_top_profile_terms_are_sorted_and_positive(self) -> None:
        recommender = ContentRecommender(data=self.data)
        profile = recommender.build_profile_from_titles(["The Shining", "American Psycho"])

        terms = recommender.top_profile_terms(profile, k=3)

        self.assertEqual(len(terms), 3)
        self.assertTrue(terms["weight"].is_monotonic_decreasing)
        self.assertTrue((terms["weight"] > 0).all())
        self.assertIn("director_nm_director_a", recommender.top_profile_terms(profile, k=50)["term"].tolist())

    def test_neighbours_exclude_self_and_low_votes_and_include_ids(self) -> None:
        recommender = ContentRecommender(data=self.data, min_votes=100)

        neighbours = recommender.neighbours(1, k=10)

        self.assertEqual(
            neighbours.columns.tolist(),
            ["movieId", "primaryTitle", "genres_imdb", "Similarity_Score", "Cosine_Similarity"],
        )
        self.assertNotIn(1, neighbours["movieId"].tolist())
        self.assertNotIn(6, neighbours["movieId"].tolist())
        # Candidate shares genres, tag, director, and writer with The Shining.
        self.assertEqual(neighbours.iloc[0]["movieId"], 5)
        self.assertTrue(neighbours["Similarity_Score"].is_monotonic_decreasing)

    def test_similarities_are_plain_cosine(self) -> None:
        recommender = ContentRecommender(data=self.data)
        shining = recommender.movie_vector(1)

        similarities = recommender.similarities(shining, [1, 5, 3])

        self.assertAlmostEqual(similarities[0], 1.0)
        self.assertGreater(similarities[1], similarities[2])
        self.assertEqual(len(recommender.similarities(shining, [])), 0)

    def test_neighbours_report_cosine_similarity_without_rating_blend(self) -> None:
        data = self.data.assign(averageRating=[9.0, 2.0, 5.0, 8.0, 3.0, 6.0, 7.0])
        recommender = ContentRecommender(data=data, min_votes=100)

        neighbours = recommender.neighbours(1, k=3)

        expected = recommender.similarities(
            recommender.movie_vector(1), neighbours["movieId"].tolist()
        )
        np.testing.assert_allclose(neighbours["Cosine_Similarity"], expected)
        self.assertTrue(neighbours["Cosine_Similarity"].between(0, 1).all())
        # The ranking score includes the IMDb-rating blend, so it is lower.
        self.assertTrue((neighbours["Similarity_Score"] < neighbours["Cosine_Similarity"]).all())

    def test_neighbours_reject_unknown_movie_id(self) -> None:
        recommender = ContentRecommender(data=self.data)

        with self.assertRaisesRegex(ValueError, "Movie ID 999 was not found"):
            recommender.neighbours(999)

    def test_explain_pair_lists_shared_terms_only(self) -> None:
        recommender = ContentRecommender(data=self.data)

        shared = recommender.explain_pair(1, 5)

        self.assertIn("psychological", shared)
        self.assertIn("director_nm_director_a", shared)
        self.assertEqual(recommender.explain_pair(3, 4), [])

    def test_explanations_skip_stop_words_and_numbers(self) -> None:
        data = self.data.copy()
        data.loc[data["movieId"].isin([1, 5]), "grouped_tags"] = "reference to the hotel, afi 100"
        recommender = ContentRecommender(data=data)

        shared = recommender.explain_pair(1, 5, k=20)

        self.assertIn("hotel", shared)
        self.assertIn("afi", shared)
        for noise in ("reference", "to", "the", "100"):
            self.assertNotIn(noise, shared)

    def test_explain_match_uses_profile_terms(self) -> None:
        recommender = ContentRecommender(data=self.data)
        profile = recommender.build_profile_from_movie_ids([1, 4])

        shared = recommender.explain_match(profile, 7, k=10)

        self.assertIn("identity", shared)
        self.assertIn("writer_nm_writer_d", shared)
        self.assertNotIn("lighthouse", shared)

    def test_movie_ids_for_titles_resolves_duplicates_and_years(self) -> None:
        recommender = ContentRecommender(data=self.data)

        movie_ids = recommender.movie_ids_for_titles(
            ["The Lighthouse", "The Shining", "The Lighthouse (1937)", "The Shining"]
        )

        self.assertEqual(movie_ids, [2, 1, 3])

    def test_cli_ratings_file_shows_profile_and_recommendations(self) -> None:
        catalog = self.data.drop(columns=["userId", "rating"])
        with tempfile.TemporaryDirectory() as temporary_directory:
            catalog_path = Path(temporary_directory) / "movie_features.csv"
            ratings_path = Path(temporary_directory) / "ratings.csv"
            catalog.to_csv(catalog_path, index=False)
            pd.DataFrame(
                {"userId": [99, 99], "movieId": [1, 4], "rating": [5.0, 4.0]}
            ).to_csv(ratings_path, index=False)
            output = io.StringIO()

            with redirect_stdout(output):
                result = recommender_cli_main(
                    [str(catalog_path), "--ratings-file", str(ratings_path), "--show-profile", "-n", "2"]
                )

        self.assertEqual(result, 0)
        self.assertIn("Top profile features:", output.getvalue())
        self.assertIn("Recommended Movie", output.getvalue())

    def test_cli_rejects_multiple_sources(self) -> None:
        output = io.StringIO()
        with redirect_stdout(output):
            result = recommender_cli_main(
                ["--like", "The Shining", "--ratings-file", "ratings.csv"]
            )

        self.assertEqual(result, 2)

    def test_ignore_missing_skips_unknown_movie_ids(self) -> None:
        recommender = ContentRecommender(data=self.data)

        lenient = recommender.build_profile_from_movie_ids(
            [1, 999, 4], [5.0, 5.0, 4.0], ignore_missing=True
        )
        known_only = recommender.build_profile_from_movie_ids([1, 4], [5.0, 4.0])

        np.testing.assert_allclose(lenient.toarray(), known_only.toarray())

    def test_load_user_ratings_reads_one_user_across_chunks(self) -> None:
        ratings = pd.DataFrame(
            {
                "userId": [1, 1, 2, 2, 2, 3, 3],
                "movieId": [10, 11, 1, 4, 5, 10, 11],
                "rating": [3.0, 4.0, 5.0, 4.5, 2.0, 1.0, 1.0],
                "timestamp": [0] * 7,
            }
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "ratings.csv"
            ratings.to_csv(path, index=False)
            sorted_result = load_user_ratings(path, "2", chunk_size=2)
            ratings.iloc[::-1].to_csv(path, index=False)
            unsorted_result = load_user_ratings(
                path, "2", chunk_size=2, assume_sorted=False
            )

            with self.assertRaisesRegex(ValueError, "User 42 was not found"):
                load_user_ratings(path, "42", chunk_size=2, assume_sorted=False)

        self.assertEqual(sorted_result, ([1, 4, 5], [5.0, 4.5, 2.0]))
        self.assertEqual(sorted(zip(*unsorted_result)), [(1, 5.0), (4, 4.5), (5, 2.0)])

    def test_cli_user_id_joins_movielens_ratings_with_catalog(self) -> None:
        catalog = self.data.drop(columns=["userId", "rating"])
        with tempfile.TemporaryDirectory() as temporary_directory:
            catalog_path = Path(temporary_directory) / "movie_features.csv"
            ratings_path = Path(temporary_directory) / "ratings.csv"
            catalog.to_csv(catalog_path, index=False)
            pd.DataFrame(
                {
                    "userId": [7, 7, 7, 8],
                    "movieId": [1, 4, 999, 2],
                    "rating": [5.0, 4.5, 5.0, 5.0],
                    "timestamp": [0, 0, 0, 0],
                }
            ).to_csv(ratings_path, index=False)
            output = io.StringIO()

            with redirect_stdout(output):
                result = recommender_cli_main(
                    [
                        str(catalog_path),
                        "--user-id",
                        "7",
                        "--movielens-ratings",
                        str(ratings_path),
                        "-n",
                        "3",
                    ]
                )

        self.assertEqual(result, 0)
        printed = output.getvalue()
        self.assertIn("Candidate", printed)
        self.assertNotIn("The Shining", printed)
        self.assertNotIn("American Psycho", printed)

    def test_cli_accepts_catalog_without_ratings_for_title_queries(self) -> None:
        catalog = self.data.drop(columns=["userId", "rating"]).rename(
            columns={"genres_imdb": "imdbGenres", "grouped_tags": "userTags"}
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "movie_features.csv"
            catalog.to_csv(path, index=False)
            output = io.StringIO()

            with redirect_stdout(output):
                result = recommender_cli_main(
                    [
                        str(path),
                        "--like",
                        "The Shining",
                        "--like",
                        "American Psycho",
                        "-n",
                        "2",
                    ]
                )

        self.assertEqual(result, 0)
        self.assertIn("Recommended Movie", output.getvalue())
        self.assertIn("Candidate", output.getvalue())


class InteractionBuilderTests(unittest.TestCase):
    def test_joins_creator_vote_and_normalized_tag_columns(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            data_dir = Path(temporary_directory)
            movielens_dir = data_dir / "movielens" / "ml-32m"
            imdb_dir = data_dir / "imdb"
            movielens_dir.mkdir(parents=True)
            imdb_dir.mkdir()
            pd.DataFrame(
                [(10, "Sample Movie (2020)", "Drama|Thriller")],
                columns=["movieId", "title", "genres"],
            ).to_csv(movielens_dir / "movies.csv", index=False)
            pd.DataFrame(
                [(10, "1", 100)],
                columns=["movieId", "imdbId", "tmdbId"],
            ).to_csv(movielens_dir / "links.csv", index=False)
            pd.DataFrame(
                [(7, 10, 4.5, 123)],
                columns=["userId", "movieId", "rating", "timestamp"],
            ).to_csv(movielens_dir / "ratings.csv", index=False)
            pd.DataFrame(
                [(7, 10, "mystery", 123)],
                columns=["userId", "movieId", "tag", "timestamp"],
            ).to_csv(movielens_dir / "tags.csv", index=False)

            self._write_tsv_gzip(
                imdb_dir / "title.basics.tsv.gz",
                "tconst\ttitleType\tprimaryTitle\tstartYear\truntimeMinutes\tgenres\n"
                "tt0000001\tmovie\tSample Movie\t2020\t100\tDrama,Thriller\n",
            )
            self._write_tsv_gzip(
                imdb_dir / "title.crew.tsv.gz",
                "tconst\tdirectors\twriters\n"
                "tt0000001\tnm0000001\tnm0000002\n",
            )
            self._write_tsv_gzip(
                imdb_dir / "title.ratings.tsv.gz",
                "tconst\taverageRating\tnumVotes\n"
                "tt0000001\t7.5\t2500\n",
            )

            interactions = build_interaction_dataframe(data_dir)

        row = interactions.iloc[0]
        self.assertEqual(row["genres_imdb"], "Drama,Thriller")
        self.assertEqual(row["grouped_tags"], "mystery")
        self.assertEqual(row["directors"], "nm0000001")
        self.assertEqual(row["writers"], "nm0000002")
        self.assertEqual(row["numVotes"], 2500)

    @staticmethod
    def _write_tsv_gzip(path: Path, contents: str) -> None:
        with gzip.open(path, "wt", encoding="utf-8") as output_file:
            output_file.write(contents)


if __name__ == "__main__":
    unittest.main()
