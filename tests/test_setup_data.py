"""Tests for setup_data.py. No network access: downloads use a fake server."""

from __future__ import annotations

import gzip
import hashlib
import io
import ssl
import tempfile
import unittest
import urllib.error
import zipfile
from pathlib import Path
from unittest import mock

import pandas as pd

from movie_recommender.data import setup_data


class FakeResponse(io.BytesIO):
    """Minimal stand-in for the object urllib.request.urlopen returns."""

    def __init__(self, body: bytes, status: int = 200):
        super().__init__(body)
        self.status = status
        self.headers = {"Content-Length": str(len(body))}


def fake_server(content: bytes, honour_range: bool = True):
    """Return an urlopen replacement serving ``content`` (with Range support)."""
    calls = []

    def urlopen(request, timeout=None, context=None):
        range_header = request.get_header("Range")
        calls.append(range_header)
        if range_header and honour_range:
            start = int(range_header.split("=")[1].rstrip("-"))
            return FakeResponse(content[start:], status=206)
        return FakeResponse(content)

    return urlopen, calls


def write_tsv_gz(path: Path, rows: list[list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        for row in rows:
            handle.write("\t".join(row) + "\n")


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp, ignore_errors=True))

    def test_download_writes_file_and_removes_part(self):
        urlopen, _ = fake_server(b"hello world")
        with mock.patch("urllib.request.urlopen", urlopen):
            path = setup_data.download("https://example.test/f", self.tmp / "f.bin")
        self.assertEqual(path.read_bytes(), b"hello world")
        self.assertFalse((self.tmp / "f.bin.part").exists())

    def test_download_resumes_partial_file(self):
        (self.tmp / "f.bin.part").write_bytes(b"hello ")
        urlopen, calls = fake_server(b"hello world")
        with mock.patch("urllib.request.urlopen", urlopen):
            setup_data.download("https://example.test/f", self.tmp / "f.bin")
        self.assertEqual(calls, ["bytes=6-"])
        self.assertEqual((self.tmp / "f.bin").read_bytes(), b"hello world")

    def test_download_restarts_when_server_ignores_range(self):
        (self.tmp / "f.bin.part").write_bytes(b"stale")
        urlopen, _ = fake_server(b"hello world", honour_range=False)
        with mock.patch("urllib.request.urlopen", urlopen):
            setup_data.download("https://example.test/f", self.tmp / "f.bin")
        self.assertEqual((self.tmp / "f.bin").read_bytes(), b"hello world")

    def test_download_retries_then_fails(self):
        error = urllib.error.URLError("offline")
        sleeps = []
        with mock.patch("urllib.request.urlopen", side_effect=error):
            with self.assertRaises(setup_data.SetupError):
                setup_data.download("https://example.test/f", self.tmp / "f.bin", sleep=sleeps.append)
        self.assertEqual(sleeps, [2, 4])

    def test_certificate_error_fails_fast_with_advice(self):
        cert_error = ssl.SSLCertVerificationError(1, "certificate verify failed")
        cert_error.verify_message = "unable to get local issuer certificate"
        error = urllib.error.URLError(cert_error)
        with mock.patch("urllib.request.urlopen", side_effect=error) as urlopen:
            with self.assertRaises(setup_data.SetupError) as raised:
                setup_data.download("https://example.test/f", self.tmp / "f.bin", sleep=lambda s: None)
        self.assertEqual(urlopen.call_count, 1)
        self.assertIn("certifi", str(raised.exception))

    def test_downloads_verify_certificates_with_certifi_bundle(self):
        context = setup_data.ssl_context()
        self.assertEqual(context.verify_mode, ssl.CERT_REQUIRED)
        self.assertTrue(context.check_hostname)
        urlopen, _ = fake_server(b"x")
        with mock.patch("urllib.request.urlopen", side_effect=urlopen) as patched:
            setup_data.download("https://example.test/f", self.tmp / "f.bin")
        self.assertIs(patched.call_args.kwargs["context"], context)

    def test_client_error_is_not_retried(self):
        error = urllib.error.HTTPError("https://example.test/f", 404, "Not Found", {}, None)
        with mock.patch("urllib.request.urlopen", side_effect=error) as urlopen:
            with self.assertRaises(setup_data.SetupError):
                setup_data.download("https://example.test/f", self.tmp / "f.bin", sleep=lambda s: None)
        self.assertEqual(urlopen.call_count, 1)


class VerificationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp, ignore_errors=True))

    def test_md5_mismatch_raises(self):
        path = self.tmp / "a.txt"
        path.write_bytes(b"abc")
        setup_data.verify_md5(path, hashlib.md5(b"abc").hexdigest())
        with self.assertRaises(setup_data.SetupError):
            setup_data.verify_md5(path, "0" * 32)

    def test_parse_checksums(self):
        text = "8f033867bcb4e6be8792b21468b4fa6e  links.csv\n0df90835c19151f9d819d0822e190797 *movies.csv\n"
        self.assertEqual(
            setup_data.parse_checksums(text),
            {"links.csv": "8f033867bcb4e6be8792b21468b4fa6e", "movies.csv": "0df90835c19151f9d819d0822e190797"},
        )

    def test_zip_slip_is_rejected(self):
        zip_path = self.tmp / "evil.zip"
        with zipfile.ZipFile(zip_path, "w") as archive:
            archive.writestr("../evil.txt", "x")
        with self.assertRaises(setup_data.SetupError):
            setup_data.extract_zip(zip_path, self.tmp / "out")
        self.assertFalse((self.tmp / "evil.txt").exists())

    def test_imdb_missing_column_is_reported(self):
        path = self.tmp / "title.ratings.tsv.gz"
        write_tsv_gz(path, [["tconst", "averageRating"], ["tt0000001", "5.0"]])
        with self.assertRaises(setup_data.SetupError):
            setup_data.verify_imdb_file(path, ("tconst", "averageRating", "numVotes"))

    def test_imdb_truncated_file_is_reported(self):
        path = self.tmp / "title.ratings.tsv.gz"
        write_tsv_gz(path, [["tconst", "averageRating", "numVotes"]] + [["tt1", "5.0", "10"]] * 5000)
        path.write_bytes(path.read_bytes()[:-40])
        with self.assertRaises(setup_data.SetupError):
            setup_data.verify_imdb_file(path, ("tconst",))


def make_dataset(data_dir: Path, duplicate_link: bool = False) -> None:
    """Write a tiny MovieLens + IMDb dataset with three movies."""
    ml = data_dir / setup_data.MOVIELENS_DIR
    ml.mkdir(parents=True)
    pd.DataFrame({"movieId": [1, 2, 3], "title": ["A (2000)", "B (2001)", "C (2002)"],
                  "genres": ["Drama", "Comedy", "Horror"]}).to_csv(ml / "movies.csv", index=False)
    links = pd.DataFrame({"movieId": [1, 2, 3], "imdbId": ["0000001", "0000002", "0000099"],
                          "tmdbId": [10, 20, 30]})
    if duplicate_link:
        links = pd.concat([links, links.iloc[[0]]])
    links.to_csv(ml / "links.csv", index=False)
    pd.DataFrame({"userId": [1, 2, 1], "movieId": [1, 1, 2], "tag": ["Scary", "scary", "Funny"],
                  "timestamp": [0, 0, 0]}).to_csv(ml / "tags.csv", index=False)
    pd.DataFrame({"userId": [1, 2, 1], "movieId": [1, 1, 2], "rating": [4.0, 5.0, 3.0],
                  "timestamp": [0, 0, 0]}).to_csv(ml / "ratings.csv", index=False)

    imdb = data_dir / setup_data.IMDB_DIR
    write_tsv_gz(imdb / "title.basics.tsv.gz", [
        ["tconst", "titleType", "primaryTitle", "originalTitle", "isAdult", "startYear", "endYear",
         "runtimeMinutes", "genres"],
        ["tt0000001", "movie", "A", "A", "0", "2000", r"\N", "100", "Drama,Horror"],
        ["tt0000002", "tvSeries", "B", "B", "0", "2001", r"\N", "30", "Comedy"],
    ])
    write_tsv_gz(imdb / "title.ratings.tsv.gz", [
        ["tconst", "averageRating", "numVotes"], ["tt0000001", "7.5", "1200"]])
    write_tsv_gz(imdb / "title.crew.tsv.gz", [
        ["tconst", "directors", "writers"], ["tt0000001", "nm1", "nm2,nm3"]])


class BuildTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp, ignore_errors=True))

    def test_build_matches_notebook_columns_and_values(self):
        make_dataset(self.tmp)
        output = setup_data.build_movie_features(self.tmp)
        catalog = pd.read_csv(output).set_index("movieId")
        self.assertEqual(len(catalog), 3)
        for column in ["tconst", "primaryTitle", "imdbGenres", "averageRating", "numVotes",
                       "directors", "writers", "userTags", "mlAvgRating", "mlNumRatings"]:
            self.assertIn(column, catalog.columns)
        self.assertEqual(catalog.loc[1, "imdbGenres"], "Drama,Horror")
        self.assertEqual(catalog.loc[1, "userTags"], "scary")
        self.assertEqual(catalog.loc[1, "mlAvgRating"], 4.5)
        self.assertEqual(catalog.loc[1, "writers"], "nm2,nm3")
        self.assertTrue(pd.isna(catalog.loc[2, "primaryTitle"]))  # TV series are dropped
        self.assertTrue(pd.isna(catalog.loc[3, "primaryTitle"]))  # no IMDb match
        self.assertFalse((self.tmp / "movie_features.csv.tmp").exists())

    def test_duplicate_key_is_caught(self):
        make_dataset(self.tmp, duplicate_link=True)
        with self.assertRaises(pd.errors.MergeError):
            setup_data.build_movie_features(self.tmp)


class MainTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp, ignore_errors=True))

    def test_up_to_date_data_is_not_downloaded(self):
        make_dataset(self.tmp)
        ml = self.tmp / setup_data.MOVIELENS_DIR
        (ml / "checksums.txt").write_text("".join(
            f"{setup_data.md5sum(ml / name)}  {name}\n" for name in setup_data.MOVIELENS_FILES))
        with mock.patch.object(setup_data, "download") as download:
            code = setup_data.main(["--data-dir", str(self.tmp), "-q"])
        self.assertEqual(code, 0)
        download.assert_not_called()
        self.assertTrue((self.tmp / "movie_features.csv").is_file())

    def test_failure_returns_exit_code_1(self):
        error = setup_data.SetupError("offline")
        with mock.patch.object(setup_data, "download", side_effect=error), \
                mock.patch.object(setup_data, "fetch_text", return_value=None):
            code = setup_data.main(["--data-dir", str(self.tmp), "--only", "imdb", "-q"])
        self.assertEqual(code, 1)

    def test_force_downloads_again(self):
        make_dataset(self.tmp)
        imdb_dir = self.tmp / setup_data.IMDB_DIR
        contents = {f.name: (imdb_dir / f.name).read_bytes() for f in setup_data.IMDB_FILES}

        def fake_download(url, dest, sleep=None):
            dest.write_bytes(contents[dest.name])
            return dest

        with mock.patch.object(setup_data, "download", side_effect=fake_download) as download:
            code = setup_data.main(["--data-dir", str(self.tmp), "--only", "imdb", "--force",
                                    "--skip-build", "-q"])
        self.assertEqual(code, 0)
        self.assertEqual(download.call_count, len(setup_data.IMDB_FILES))


if __name__ == "__main__":
    unittest.main()
