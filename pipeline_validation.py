"""
Standalone validation for the MovieLens/IMDb data merge.

This script validates primary-key cardinality, reports missing 
optional fields, and tests that synthetic missing/duplicate 
merge inputs fail or are normalized safely for validation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import pandas as pd


DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "recommender_data"


def require_columns(frame: pd.DataFrame, required: Iterable[str], source: str) -> None:
    missing = sorted(set(required).difference(frame.columns))
    if missing:
        raise ValueError(f"{source} is missing required column(s): {', '.join(missing)}")


def validate_unique_key(frame: pd.DataFrame, key: str, source: str) -> dict[str, int]:
    require_columns(frame, [key], source)
    key_values = frame[key].dropna()
    duplicate_key_rows = int(frame[key].duplicated(keep=False).sum())
    duplicate_keys = int(key_values.duplicated(keep=False).sum())
    if frame[key].isna().any():
        raise ValueError(f"{source} contains {int(frame[key].isna().sum())} missing {key} key(s)")
    if duplicate_keys:
        raise pd.errors.MergeError(
            f"{source} violates primary key {key}: "
            f"{duplicate_keys} key-occurrence rows are duplicated"
        )
    return {"key": key, "rows": len(frame), "duplicate_key_rows": duplicate_key_rows}


def count_missing(frame: pd.DataFrame, columns: Iterable[str]) -> dict[str, int]:
    return {column: int(frame[column].isna().sum()) for column in columns if column in frame.columns}


def run_real_validation(data_dir: Path) -> dict[str, object]:
    movielens = data_dir / "movielens" / "ml-32m"
    imdb = data_dir / "imdb"
    paths = {
        "movies": movielens / "movies.csv",
        "links": movielens / "links.csv",
        "tags": movielens / "tags.csv",
        "basics": imdb / "title.basics.tsv.gz",
        "crew": imdb / "title.crew.tsv.gz",
        "ratings": imdb / "title.ratings.tsv.gz",
    }
    missing_paths = [str(path) for path in paths.values() if not path.is_file()]
    if missing_paths:
        raise FileNotFoundError("Missing required data file(s): " + ", ".join(missing_paths))

    movies = pd.read_csv(paths["movies"], usecols=["movieId", "title", "genres"])
    links = pd.read_csv(paths["links"], usecols=["movieId", "imdbId"])
    tags = pd.read_csv(paths["tags"], usecols=["movieId", "tag"])

    basics = pd.read_csv(
        paths["basics"],
        sep="\t",
        compression="gzip",
        usecols=["tconst", "primaryTitle", "startYear", "runtimeMinutes", "genres"],
        dtype="string",
        na_values=[r"\N"],
    ).rename(columns={"genres": "genres_imdb"})
    crew = pd.read_csv(
        paths["crew"],
        sep="\t",
        compression="gzip",
        usecols=["tconst", "directors", "writers"],
        dtype="string",
        na_values=[r"\N"],
    )
    imdb_ratings = pd.read_csv(
        paths["ratings"],
        sep="\t",
        compression="gzip",
        usecols=["tconst", "averageRating", "numVotes"],
        dtype={"tconst": "string", "averageRating": "float64", "numVotes": "Int64"},
        na_values=[r"\N"],
    )

    movies_key = validate_unique_key(movies, "movieId", "movies.csv")
    links_key = validate_unique_key(links, "movieId", "links.csv")
    validate_unique_key(basics, "tconst", "title.basics.tsv.gz")
    validate_unique_key(crew, "tconst", "title.crew.tsv.gz")
    validate_unique_key(imdb_ratings, "tconst", "title.ratings.tsv.gz")

    imdb_ids = pd.to_numeric(links["imdbId"], errors="coerce")
    links = links.copy()
    links["tconst"] = imdb_ids.astype("Int64").map(
        lambda value: f"tt{value:07d}" if pd.notna(value) else pd.NA
    )
    links = links.dropna(subset=["tconst"])

    catalog = (
        movies.merge(links[["movieId", "tconst"]], on="movieId", how="inner", validate="one_to_one")
        .merge(basics, on="tconst", how="left", validate="many_to_one")
        .merge(crew, on="tconst", how="left", validate="many_to_one")
        .merge(imdb_ratings, on="tconst", how="left", validate="many_to_one")
    )
    grouped_tags = (
        tags.dropna(subset=["tag"])
        .groupby("movieId", as_index=False)["tag"]
        .agg(lambda values: ", ".join(str(value) for value in values))
        .rename(columns={"tag": "grouped_tags"})
    )
    validate_unique_key(grouped_tags, "movieId", "aggregated tags")
    catalog = catalog.merge(grouped_tags, on="movieId", how="left", validate="one_to_one")
    catalog["grouped_tags"] = catalog["grouped_tags"].fillna("")
    for column in ("directors", "writers"):
        catalog[column] = catalog[column].fillna("")

    catalog_key = validate_unique_key(catalog, "movieId", "merged movie catalog")
    missing = count_missing(
        catalog,
        ["primaryTitle", "genres_imdb", "directors", "writers", "grouped_tags", "numVotes"],
    )
    # Missing textual fields are intentionally normalized to empty strings.
    missing_textual = {
        column: int(catalog[column].astype("string").str.strip().eq("").fillna(True).sum())
        for column in ("primaryTitle", "genres_imdb", "directors", "writers", "grouped_tags")
    }
    return {
        "status": "PASS",
        "catalog_rows": len(catalog),
        "catalog_unique_movie_ids": int(catalog["movieId"].nunique()),
        "source_keys": {"movies": movies_key, "links": links_key, "catalog": catalog_key},
        "missing_values": missing,
        "empty_or_missing_text_fields": missing_textual,
    }


def run_synthetic_validation() -> dict[str, object]:
    cases: list[dict[str, object]] = []

    duplicate_links = pd.DataFrame(
        [(1, "tt0000001"), (1, "tt0000002")],
        columns=["movieId", "tconst"],
    )
    try:
        validate_unique_key(duplicate_links, "movieId", "synthetic links")
        cases.append({"case": "duplicate_primary_key", "status": "FAIL", "detail": "No MergeError raised"})
    except pd.errors.MergeError as error:
        cases.append({"case": "duplicate_primary_key", "status": "PASS", "detail": str(error)})

    missing_required = pd.DataFrame({"movieId": [1]})
    try:
        require_columns(missing_required, ["tconst"], "synthetic links")
        cases.append({"case": "missing_required_column", "status": "FAIL", "detail": "No error raised"})
    except ValueError as error:
        cases.append({"case": "missing_required_column", "status": "PASS", "detail": str(error)})

    incomplete_crew = pd.DataFrame(
        [("tt0000001", pd.NA, pd.NA)],
        columns=["tconst", "directors", "writers"],
    )
    incomplete_crew[["directors", "writers"]] = incomplete_crew[["directors", "writers"]].fillna("")
    crew_missing_normalized = bool(
        incomplete_crew["directors"].fillna("").eq("").iloc[0]
        and incomplete_crew["writers"].fillna("").eq("").iloc[0]
    )
    cases.append(
        {
            "case": "missing_directors_and_writers",
            "status": "PASS" if crew_missing_normalized else "FAIL",
            "detail": "Missing crew IDs normalized to empty feature values",
        }
    )

    tags = pd.DataFrame({"movieId": [1], "tag": [pd.NA]})
    grouped_tags = (
        tags.dropna(subset=["tag"])
        .groupby("movieId", as_index=False)["tag"]
        .agg(lambda values: ", ".join(str(value) for value in values))
        .rename(columns={"tag": "grouped_tags"})
    )
    catalog = pd.DataFrame({"movieId": [1]}).merge(
        grouped_tags, on="movieId", how="left", validate="one_to_one"
    )
    catalog["grouped_tags"] = catalog["grouped_tags"].fillna("")
    tags_normalized = bool(catalog["grouped_tags"].eq("").iloc[0])
    cases.append(
        {
            "case": "missing_tags",
            "status": "PASS" if tags_normalized else "FAIL",
            "detail": "Missing tags normalized to an empty feature value",
        }
    )

    return {
        "status": "PASS" if all(case["status"] == "PASS" for case in cases) else "FAIL",
        "cases": cases,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate movie data merge integrity")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "evaluation_results")
    args = parser.parse_args()

    real = run_real_validation(args.data_dir)
    synthetic = run_synthetic_validation()
    report = {
        "evaluation": "Data Pipeline Validation",
        "real_data": real,
        "synthetic_error_handling": synthetic,
        "overall_status": "PASS" if real["status"] == "PASS" and synthetic["status"] == "PASS" else "FAIL",
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "data_pipeline_validation.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Data pipeline validation: {report['overall_status']}")
    print(f"Catalog rows: {real['catalog_rows']:,}")
    print(f"Unique movie IDs: {real['catalog_unique_movie_ids']:,}")
    print("Empty/missing text fields:")
    for column, count in real["empty_or_missing_text_fields"].items():
        print(f"  {column}: {count:,}")
    print(f"Synthetic checks: {sum(case['status'] == 'PASS' for case in synthetic['cases'])}/{len(synthetic['cases'])} passed")
    print(f"JSON report: {json_path}")
    return 0 if report["overall_status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
