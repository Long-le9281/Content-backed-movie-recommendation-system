"""Project paths shared by every module.

All paths are anchored at the project root, so they are the same no matter
which folder a command is run from.
"""

from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "recommender_data"
MOVIE_FEATURES_PATH = DATA_DIR / "movie_features.csv"
MOVIELENS_DIR = DATA_DIR / "movielens" / "ml-32m"
RATINGS_PATH = MOVIELENS_DIR / "ratings.csv"
TAGS_PATH = MOVIELENS_DIR / "tags.csv"
IMDB_DIR = DATA_DIR / "imdb"

RESULTS_DIR = PROJECT_ROOT / "evaluation_results"
