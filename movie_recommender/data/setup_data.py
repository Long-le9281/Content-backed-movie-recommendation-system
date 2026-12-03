"""Download the MovieLens 32M and IMDb datasets and build the movie catalog.

This is the one setup step needed before running the recommender. It downloads
the data from the official sources, verifies it, extracts it under
``recommender_data/``, and builds ``recommender_data/movie_features.csv`` with
the same merge as ``notebooks/merge_movielens_imdb.ipynb``.

Usage (from the project root):
    python -m pip install -r requirements.txt
    python -m movie_recommender.data.setup_data    # download, verify, extract, build
    python -m streamlit run app.py

Options:
    python -m movie_recommender.data.setup_data --only imdb      # one source only
    python -m movie_recommender.data.setup_data --force          # download again
    python -m movie_recommender.data.setup_data --skip-build     # no movie_features.csv
    python -m movie_recommender.data.setup_data --data-dir PATH  # another data folder

The script is safe to rerun: files that are already present and verified are
skipped, and an interrupted download resumes where it stopped.

Data licences: MovieLens is provided by GroupLens Research under its own usage
licence (see movielens/ml-32m/README.txt). IMDb data is for personal and
non-commercial use only (https://developer.imdb.com/non-commercial-datasets/).
That is why the data is downloaded here instead of being committed to the repo.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import logging
import os
import shutil
import ssl
import sys
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable, Sequence

from movie_recommender.paths import DATA_DIR


LOG = logging.getLogger("setup_data")

DEFAULT_DATA_DIR = DATA_DIR
USER_AGENT = "content-recommender-setup/1.0 (Python urllib)"
CHUNK_SIZE = 1024 * 1024
MAX_ATTEMPTS = 3
TIMEOUT_SECONDS = 60
REQUIRED_FREE_BYTES = int(2.5 * 1024**3)

MOVIELENS_URL = "https://files.grouplens.org/datasets/movielens/ml-32m.zip"
MOVIELENS_MD5_URL = MOVIELENS_URL + ".md5"
MOVIELENS_DIR = Path("movielens") / "ml-32m"
MOVIELENS_FILES = ("links.csv", "movies.csv", "ratings.csv", "tags.csv")

IMDB_BASE_URL = "https://datasets.imdbws.com/"
IMDB_DIR = Path("imdb")


@dataclass(frozen=True)
class ImdbFile:
    """One IMDb file and the columns the project reads from it."""

    name: str
    columns: tuple[str, ...]

    @property
    def url(self) -> str:
        return IMDB_BASE_URL + self.name


IMDB_FILES = (
    ImdbFile(
        "title.basics.tsv.gz",
        ("tconst", "titleType", "primaryTitle", "startYear", "runtimeMinutes", "genres"),
    ),
    ImdbFile("title.ratings.tsv.gz", ("tconst", "averageRating", "numVotes")),
    ImdbFile("title.crew.tsv.gz", ("tconst", "directors", "writers")),
)


class SetupError(Exception):
    """A download, verification or build step failed."""


# --------------------------------------------------------------------------
# Downloading
# --------------------------------------------------------------------------


@lru_cache(maxsize=1)
def ssl_context() -> ssl.SSLContext:
    """Trust the system's certificates plus the Mozilla CA bundle from certifi.

    Python on Windows only sees root certificates that are already installed in
    the Windows store, and Windows installs some roots only on demand (including
    the emSign root that files.grouplens.org chains to). Without them a download
    fails with "unable to get local issuer certificate". Adding certifi's bundle
    fixes that while keeping certificate verification fully on.
    """
    context = ssl.create_default_context()
    try:
        import certifi
    except ImportError:
        LOG.debug("certifi is not installed; using the system certificates only.")
        return context
    context.load_verify_locations(cafile=certifi.where())
    return context


def _open(url: str, start: int = 0):
    headers = {"User-Agent": USER_AGENT}
    if start:
        headers["Range"] = f"bytes={start}-"
    request = urllib.request.Request(url, headers=headers)
    return urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS, context=ssl_context())


def _certificate_error(error: Exception) -> SetupError | None:
    """A clear SetupError for a TLS certificate failure, which retrying won't fix."""
    reason = getattr(error, "reason", error)
    if not isinstance(reason, ssl.SSLCertVerificationError):
        return None
    return SetupError(
        f"Could not verify the server's security certificate ({reason.verify_message}). "
        "Run `python -m pip install --upgrade certifi` and try again. On a school or "
        "work network that inspects HTTPS traffic, ask IT for its root certificate and "
        "point the SSL_CERT_FILE environment variable at it."
    )


def _format_mb(n_bytes: int) -> str:
    return f"{n_bytes / 1024**2:,.1f} MB"


def _report_progress(name: str, done: int, total: int | None) -> None:
    if not sys.stderr.isatty() or LOG.getEffectiveLevel() > logging.INFO:
        return
    if total:
        line = f"  {name}: {_format_mb(done)} / {_format_mb(total)} ({done / total:.0%})"
    else:
        line = f"  {name}: {_format_mb(done)}"
    sys.stderr.write("\r" + line.ljust(72))
    sys.stderr.flush()


def download(url: str, dest: Path, sleep: Callable[[float], None] = time.sleep) -> Path:
    """Download ``url`` to ``dest``, resuming a partial ``.part`` file if present.

    The data is written to ``dest + ".part"`` and only renamed to ``dest`` once
    complete, so an interrupted run never leaves a file that looks finished.
    Network errors are retried with exponential backoff.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    last_error: Exception | None = None

    for attempt in range(1, MAX_ATTEMPTS + 1):
        start = part.stat().st_size if part.exists() else 0
        try:
            with _open(url, start) as response:
                status = getattr(response, "status", 200)
                resumed = start > 0 and status == 206
                if start and not resumed:
                    LOG.debug("Server ignored the resume request; starting %s again.", dest.name)
                    start = 0
                length = response.headers.get("Content-Length")
                total = start + int(length) if length else None
                if resumed:
                    LOG.info("Resuming %s from %s.", dest.name, _format_mb(start))
                done = start
                with open(part, "ab" if resumed else "wb") as handle:
                    while chunk := response.read(CHUNK_SIZE):
                        handle.write(chunk)
                        done += len(chunk)
                        _report_progress(dest.name, done, total)
            if sys.stderr.isatty() and LOG.getEffectiveLevel() <= logging.INFO:
                sys.stderr.write("\n")
            if total is not None and done != total:
                raise SetupError(f"{dest.name}: received {done} of {total} bytes.")
            os.replace(part, dest)
            LOG.info("Downloaded %s (%s).", dest.name, _format_mb(dest.stat().st_size))
            return dest
        except urllib.error.HTTPError as error:
            if error.code == 416 and part.exists():
                # The requested range is past the end: the partial file is stale.
                part.unlink()
            elif 400 <= error.code < 500:
                raise SetupError(f"Could not download {url}: HTTP {error.code}.") from error
            last_error = error
        except (urllib.error.URLError, TimeoutError, ConnectionError, SetupError) as error:
            certificate_error = _certificate_error(error)
            if certificate_error is not None:
                raise certificate_error from error
            last_error = error
        if attempt < MAX_ATTEMPTS:
            wait = 2 ** attempt
            LOG.warning("Download of %s failed (%s); retrying in %ss.", dest.name, last_error, wait)
            sleep(wait)

    raise SetupError(f"Could not download {url} after {MAX_ATTEMPTS} attempts: {last_error}")


def fetch_text(url: str) -> str | None:
    """Return a small text resource, or None if it can't be fetched."""
    try:
        with _open(url) as response:
            return response.read().decode("utf-8", errors="replace")
    except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
        LOG.debug("Could not fetch %s: %s", url, error)
        return None


# --------------------------------------------------------------------------
# Verification and extraction
# --------------------------------------------------------------------------


def md5sum(path: Path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_checksums(text: str) -> dict[str, str]:
    """Parse ``md5sum`` output (``<hash>  <file>``) into {file name: hash}."""
    checksums = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 2 and len(parts[0]) == 32:
            checksums[Path(parts[-1].lstrip("*")).name] = parts[0].lower()
    return checksums


def verify_md5(path: Path, expected: str) -> None:
    actual = md5sum(path)
    if actual != expected.lower():
        raise SetupError(f"{path.name}: checksum mismatch (expected {expected}, got {actual}).")


def movielens_is_complete(movielens_dir: Path) -> bool:
    """True if every MovieLens CSV exists and matches the bundled checksums.txt."""
    checksum_file = movielens_dir / "checksums.txt"
    if not checksum_file.is_file():
        return False
    checksums = parse_checksums(checksum_file.read_text(encoding="utf-8"))
    for name in MOVIELENS_FILES:
        path = movielens_dir / name
        if not path.is_file() or name not in checksums:
            return False
        try:
            verify_md5(path, checksums[name])
        except SetupError as error:
            LOG.warning("%s", error)
            return False
    return True


def extract_zip(zip_path: Path, dest: Path) -> None:
    """Extract ``zip_path`` into ``dest``, refusing paths that escape ``dest``."""
    dest = dest.resolve()
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            target = (dest / member.filename).resolve()
            if target != dest and dest not in target.parents:
                raise SetupError(f"{zip_path.name}: unsafe path in archive: {member.filename!r}")
        archive.extractall(dest)


def verify_imdb_file(path: Path, columns: Sequence[str]) -> None:
    """Check that a ``.tsv.gz`` decompresses fully and has the expected columns."""
    try:
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            header = handle.readline().rstrip("\n").split("\t")
            missing = [column for column in columns if column not in header]
            if missing:
                raise SetupError(f"{path.name}: missing column(s) {', '.join(missing)}.")
            while handle.read(CHUNK_SIZE):
                pass
    except (OSError, EOFError, UnicodeDecodeError) as error:
        raise SetupError(f"{path.name}: file is damaged or incomplete ({error}).") from error


# --------------------------------------------------------------------------
# Dataset steps
# --------------------------------------------------------------------------


def setup_movielens(data_dir: Path, force: bool = False) -> None:
    movielens_dir = data_dir / MOVIELENS_DIR
    if not force and movielens_is_complete(movielens_dir):
        LOG.info("MovieLens 32M is already up to date.")
        return

    LOG.info("Downloading MovieLens 32M (about 240 MB)...")
    zip_path = data_dir / "ml-32m.zip"
    if force:
        zip_path.unlink(missing_ok=True)
    download(MOVIELENS_URL, zip_path)

    md5_text = fetch_text(MOVIELENS_MD5_URL)
    expected = next(iter(md5_text.split()), None) if md5_text else None
    if expected and len(expected) == 32:
        try:
            verify_md5(zip_path, expected)
        except SetupError:
            zip_path.unlink(missing_ok=True)
            raise
        LOG.info("ml-32m.zip checksum verified.")
    else:
        LOG.warning("Could not get the published checksum for ml-32m.zip; "
                    "relying on the checksums inside the archive.")

    LOG.info("Extracting ml-32m.zip...")
    extract_zip(zip_path, movielens_dir.parent)
    if not movielens_is_complete(movielens_dir):
        raise SetupError("The extracted MovieLens files do not match checksums.txt.")
    zip_path.unlink()
    LOG.info("MovieLens 32M is ready in %s.", movielens_dir)


def setup_imdb(data_dir: Path, force: bool = False) -> None:
    imdb_dir = data_dir / IMDB_DIR
    for imdb_file in IMDB_FILES:
        path = imdb_dir / imdb_file.name
        if path.is_file() and not force:
            try:
                verify_imdb_file(path, imdb_file.columns)
            except SetupError as error:
                LOG.warning("%s Downloading it again.", error)
            else:
                LOG.info("%s is already up to date.", imdb_file.name)
                continue
        if force:
            path.with_name(path.name + ".part").unlink(missing_ok=True)
        LOG.info("Downloading %s...", imdb_file.name)
        download(imdb_file.url, path)
        try:
            verify_imdb_file(path, imdb_file.columns)
        except SetupError:
            path.unlink(missing_ok=True)
            raise
    LOG.info("IMDb datasets are ready in %s.", imdb_dir)


# --------------------------------------------------------------------------
# Building movie_features.csv (same merge as notebooks/merge_movielens_imdb.ipynb)
# --------------------------------------------------------------------------


def _read_imdb(path: Path, columns: Sequence[str]):
    import pandas as pd

    return pd.read_csv(path, sep="\t", compression="gzip", usecols=list(columns),
                       dtype="string", na_values=[r"\N"], quoting=3)


def build_movie_features(data_dir: Path) -> Path:
    """Join MovieLens and IMDb into one row per movie and save movie_features.csv.

    Mirrors sections 1-4 and 8 of notebooks/merge_movielens_imdb.ipynb. The merges are
    validated, so a duplicate key raises instead of multiplying rows.
    """
    import pandas as pd

    movielens_dir = data_dir / MOVIELENS_DIR
    imdb_dir = data_dir / IMDB_DIR
    LOG.info("Building movie_features.csv (reads 32M ratings; takes a minute)...")

    movies = pd.read_csv(movielens_dir / "movies.csv").rename(columns={"genres": "movieLensGenres"})
    links = pd.read_csv(movielens_dir / "links.csv", dtype={"imdbId": "string"})
    tags = pd.read_csv(movielens_dir / "tags.csv")
    ratings = pd.read_csv(
        movielens_dir / "ratings.csv", usecols=["userId", "movieId", "rating"],
        dtype={"userId": "int32", "movieId": "int32", "rating": "float32"},
    )

    basics = _read_imdb(imdb_dir / "title.basics.tsv.gz", IMDB_FILES[0].columns)
    basics = basics[basics["titleType"].isin(["movie", "tvMovie"])].rename(columns={"genres": "imdbGenres"})
    imdb_ratings = _read_imdb(imdb_dir / "title.ratings.tsv.gz", IMDB_FILES[1].columns)
    crew = _read_imdb(imdb_dir / "title.crew.tsv.gz", IMDB_FILES[2].columns)

    links["tconst"] = "tt" + links["imdbId"].str.zfill(7)
    items = (
        movies
        .merge(links[["movieId", "tconst", "tmdbId"]], on="movieId", how="left", validate="one_to_one")
        .merge(basics.drop(columns="titleType"), on="tconst", how="left", validate="many_to_one")
        .merge(imdb_ratings, on="tconst", how="left", validate="many_to_one")
        .merge(crew, on="tconst", how="left", validate="many_to_one")
    )
    for column in ["startYear", "runtimeMinutes", "numVotes"]:
        items[column] = pd.to_numeric(items[column], errors="coerce")
    items["averageRating"] = pd.to_numeric(items["averageRating"], errors="coerce")

    tag_text = (
        tags.dropna(subset=["tag"]).assign(tag=lambda d: d["tag"].str.lower())
        .groupby("movieId")["tag"].agg(lambda s: ", ".join(sorted(set(s)))).rename("userTags")
    )
    rating_stats = ratings.groupby("movieId")["rating"].agg(mlAvgRating="mean", mlNumRatings="count")
    items = items.merge(tag_text, on="movieId", how="left").merge(rating_stats, on="movieId", how="left")
    items["userTags"] = items["userTags"].fillna("")

    matched = int(items["primaryTitle"].notna().sum())
    LOG.info("Matched %s of %s MovieLens movies to IMDb (%.1f%%).",
             f"{matched:,}", f"{len(items):,}", 100 * matched / len(items))

    output = data_dir / "movie_features.csv"
    temp = output.with_name(output.name + ".tmp")
    items.to_csv(temp, index=False)
    os.replace(temp, output)
    LOG.info("Saved %s (%s rows).", output, f"{len(items):,}")
    return output


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download MovieLens 32M and IMDb data and build movie_features.csv.",
        epilog="Example: python -m movie_recommender.data.setup_data --only imdb --force",
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                        help=f"where to put the data (default: {DEFAULT_DATA_DIR})")
    parser.add_argument("--only", choices=["movielens", "imdb"],
                        help="download one source only")
    parser.add_argument("--force", action="store_true",
                        help="download again even if the files are up to date")
    parser.add_argument("--skip-build", action="store_true",
                        help="don't build movie_features.csv after downloading")
    verbosity = parser.add_mutually_exclusive_group()
    verbosity.add_argument("-v", "--verbose", action="store_true", help="show debug output")
    verbosity.add_argument("-q", "--quiet", action="store_true", help="only show warnings and errors")
    return parser.parse_args(argv)


def check_free_space(data_dir: Path) -> None:
    existing = data_dir if data_dir.exists() else data_dir.parent
    while not existing.exists():
        existing = existing.parent
    free = shutil.disk_usage(existing).free
    if free < REQUIRED_FREE_BYTES:
        LOG.warning("Only %s free on this drive; the data needs about %s.",
                    _format_mb(free), _format_mb(REQUIRED_FREE_BYTES))


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    level = logging.DEBUG if args.verbose else logging.WARNING if args.quiet else logging.INFO
    logging.basicConfig(level=level, format="%(levelname)s: %(message)s")

    data_dir = args.data_dir.resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    check_free_space(data_dir)

    try:
        if args.only in (None, "movielens"):
            setup_movielens(data_dir, force=args.force)
        if args.only in (None, "imdb"):
            setup_imdb(data_dir, force=args.force)
        if not args.skip_build:
            if not movielens_is_complete(data_dir / MOVIELENS_DIR) or not all(
                (data_dir / IMDB_DIR / f.name).is_file() for f in IMDB_FILES
            ):
                raise SetupError("Both MovieLens and IMDb data are needed to build "
                                 "movie_features.csv; run without --only first.")
            build_movie_features(data_dir)
    except SetupError as error:
        LOG.error("%s", error)
        return 1
    except KeyboardInterrupt:
        LOG.error("Interrupted. Run the script again to resume.")
        return 130

    LOG.info("Setup complete. Next: python -m streamlit run app.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
