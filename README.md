# Content-Backed Movie Recommendation System

A content-based movie recommender built for IMCS 3010. Every movie is represented
as a TF-IDF vector of its IMDb genres, MovieLens user tags, directors and writers.
Movies are recommended by their cosine similarity to the films a user likes,
using K-nearest neighbours, rather than by how popular they are.

The project includes:

- a **command-line recommender** for liked titles, MovieLens users or a ratings file
- an **interactive Movie Web** (Streamlit) that draws recommendations as a graph and
  explains why movies are linked
- a **held-out evaluation** against popularity and random baselines
- **data pipeline validation** for the merged MovieLens and IMDb catalog
- a **one-command data setup** that downloads and prepares all the datasets

---

## Contents

- [Requirements](#requirements)
- [Setup](#setup)
- [Usage](#usage)
- [How the model works](#how-the-model-works)
- [Evaluation](#evaluation)
- [Project structure](#project-structure)
- [Running the tests](#running-the-tests)
- [Troubleshooting](#troubleshooting)
- [Data sources and licences](#data-sources-and-licences)

---

## Requirements

- **Python 3.10 or newer** (developed and tested on Python 3.12)
- About **2.5 GB of free disk space** for the datasets

All commands below are run from the **project root**, the folder that contains
this README.

---

## Setup

### 1. Get the code

```bash
git clone https://github.com/Long-le9281/Content-backed-movie-recommendation-system.git
cd Content-backed-movie-recommendation-system
```

### 2. Create a virtual environment

A virtual environment keeps this project's libraries separate from the rest of
your system.

```bash
python -m venv .venv
```

### 3. Activate the virtual environment

**Windows (PowerShell)**

```powershell
.venv\Scripts\Activate.ps1
```

> If PowerShell says running scripts is disabled, allow it for your user once,
> then activate again:
> `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`

**Windows (Command Prompt)**

```bat
.venv\Scripts\activate.bat
```

**macOS / Linux**

```bash
source .venv/bin/activate
```

Your prompt now starts with `(.venv)`. Activate the environment again each
time you open a new terminal.

### 4. Install the required libraries

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Run the install again after pulling changes to `requirements.txt`. Starting the
app does not install packages automatically. The app supports Streamlit 1.32.0
and newer. `matplotlib` is optional; install it if you want the evaluation plots
(`python -m pip install matplotlib`).

### 5. Download the datasets and build the movie catalog

```bash
python -m movie_recommender.data.setup_data
```

This single command:

1. downloads **MovieLens 32M** from GroupLens and checks it against the
   published checksums
2. downloads the IMDb `title.basics`, `title.ratings` and `title.crew` files and
   checks they are complete
3. extracts everything into `recommender_data/`
4. builds the movie catalog `recommender_data/movie_features.csv` by joining
   MovieLens and IMDb (the same merge as `notebooks/merge_movielens_imdb.ipynb`)

The download is about 550 MB and the whole step takes a few minutes. It is safe
to run again: files that are already present and verified are skipped, and an
interrupted download resumes where it stopped.

| Option | What it does |
|---|---|
| `--only movielens` / `--only imdb` | Download one source only |
| `--force` | Download again even if the files are up to date |
| `--skip-build` | Download only; don't build `movie_features.csv` |
| `--data-dir PATH` | Put the data somewhere other than `recommender_data/` |
| `-v` / `-q` | More / less output |

After setup the data folder looks like this:

```text
recommender_data/
├── movie_features.csv          # one row per movie: the recommender's catalog
├── movielens/ml-32m/           # ratings.csv, tags.csv, movies.csv, links.csv, ...
└── imdb/                       # title.basics/ratings/crew .tsv.gz
```

### 6. Check that everything works

```bash
python -m unittest
python -m movie_recommender.evaluation.pipeline_validation
```

All tests should pass, and the validation should report `PASS` with 87,585
catalog rows.

### 7. Run it

```bash
python -m streamlit run app.py
```

Or get recommendations in the terminal:

```bash
python -m movie_recommender.cli.recommender_cli --like "The Shining" -n 10
```

---

## Usage

### Command-line recommender

The recommender reads the catalog `recommender_data/movie_features.csv` and, only
for `--user-id`, MovieLens `recommender_data/movielens/ml-32m/ratings.csv`. Give
it exactly one source of liked movies.

**From liked titles.** These are treated as equally preferred, so you don't need
to enter ratings. No ratings file is read.

```bash
python -m movie_recommender.cli.recommender_cli --like "The Shining" --like "American Psycho" -n 10
```

For duplicate titles, the release with the most IMDb votes is chosen. Add the
year in parentheses to pick a specific release, for example `--like "Dune (1984)"`.

**From a MovieLens user's rating history.**

```bash
python -m movie_recommender.cli.recommender_cli --user-id 123 -n 10
```

`--user-id` reads only that user's rows from `ratings.csv`. It reads in chunks
and stops once past the user, since the file is ordered by `userId`. It then joins
them to the catalog on `movieId`. Rated movies that are not in the catalog are
skipped. Use `--movielens-ratings PATH` to point at a different ratings file.

**From a ratings file (a new user who is not in MovieLens).** Pass a CSV with a
`movieId` column and an optional `rating` column, for example:

```csv
movieId,rating
1,5.0
260,4.5
2571,4.0
```

```bash
python -m movie_recommender.cli.recommender_cli --ratings-file my_ratings.csv --show-profile
```

The profile is the plain average of the listed movies. Every listed movie is excluded
from the results.

| Option | What it does |
|---|---|
| `-n`, `--top-n` | Number of recommendations (default 10) |
| `--min-votes` | Skip movies with fewer IMDb votes (default 100) |
| `--show-profile` | Print the highest-weighted features of the profile vector |

### Demo presets

`demo.py` runs ready-made taste profiles such as `horror_fan`, `nolan_fan` and
`ghibli`. It loads the model once, which is much faster than calling the CLI
repeatedly.

```bash
python -m movie_recommender.cli.demo --list                # show the presets
python -m movie_recommender.cli.demo                       # every preset, then a summary table
python -m movie_recommender.cli.demo horror_fan ghibli     # just these presets
python -m movie_recommender.cli.demo horror_fan --compare  # same profile at min_votes 100 / 10k / 100k
python -m movie_recommender.cli.demo --user-id 1           # also a MovieLens user's history
```

### Interactive Movie Web

```bash
python -m streamlit run app.py
```

The Streamlit app shows recommendations as a web of movies instead of a table.
It reads only `recommender_data/movie_features.csv`.

- **Search** for a title in the sidebar and choose **Add to liked movies**. Add
  as many as you like: the star in the middle is your taste profile, the mean
  TF-IDF vector of the liked movies, linked to them (dashed) and to the movies
  recommended from it. **Start over with only this movie** replaces them.
- **Load a preset** (horror fan, Nolan fan, rom-com, Ghibli, ...) to start from
  a ready-made set of liked movies.
- **Click a movie** to see its details, its similarity to your profile, and the
  TF-IDF terms it shares with each linked movie.
- **Expand** adds that movie's nearest neighbours, **Like** adds it to your
  profile, **Set as center** starts a new web with it as the only liked movie,
  and **Remove** prunes it. **Reset** clears the web.
- Sliders set how many recommendations to show (up to 200), the neighbours added
  per expansion, the minimum similarity for a link, and the IMDb vote threshold.
- The **Top 5 recommendations** chart and the **Why these movies?** panel
  summarise the ranking and the profile's strongest features.

Nodes are coloured by genre and keep their place as the web grows. They can't be
dragged, because their positions encode distance. Labels hide when zoomed out,
so zoom in to read them.

**How distances are drawn.** Link length is the cosine distance
`1 - cosine similarity`, the same distance the KNN uses, at a fixed 600 px per
unit. It is deliberately not rescaled to the movies on screen, so a given length
means the same similarity in every web. Each movie is placed exactly at its
distance from its most similar linked node. When a movie has several links, the
others are only approximately to scale. Lengths, line thickness and the minimum-score
slider use plain cosine similarity. Which movies are recommended still uses the
ranking that blends in the IMDb rating (see below).

IMDb gives crew members only as IDs, so shared directors and writers show as
"same director" / "same writer". Stop words and numbers are left out of the
explanations, but the model features are unchanged.

---

## How the model works

1. **Movie vectors.** Each movie's text is its IMDb genres, its MovieLens user tags
   and its director and writer IDs (prefixed, e.g. `director_nm0000229`, so each
   person is a unique token). `TfidfVectorizer` turns these into one L2-normalised
   TF-IDF vector `x_i` per movie, so rare shared features (a director, a specific
   tag) count more than common ones (a genre like Drama).
2. **User profile.** The liked movies' vectors are averaged into one profile
   vector `p`. For liked titles every movie counts equally:

   ```text
   user profile = average of the liked movies' vectors
   ```

3. **Nearest neighbours.** `sklearn.neighbors.NearestNeighbors(metric="cosine")`
   finds the movies closest to `p`. Similarity is `1 - distance`.
4. **Filtering.** Movies the user has already seen or entered, movies with fewer
   than 100 IMDb votes (`--min-votes`), and movies without a title are removed.
5. **Re-ranking.** Among similar movies, better-received ones rank higher:

   ```text
   score = cosine similarity × (0.70 + 0.30 × IMDb rating / 10)
   ```

   The multiplier only ranges from 0.73 to 1.00, so the content match stays
   dominant.

The recommender uses only the per-movie catalog. An earlier version joined the
features onto every one of the ~32M ratings (`interactions.csv`, still available
via `python -m movie_recommender.data.data_display --build-interactions`). That
file repeats every movie's features on each rating and grows to hundreds of GB,
so it isn't needed.

---

## Evaluation

### Held-out test

`evaluate.py` measures how well the recommender predicts movies a user actually
liked:

1. sample MovieLens users (default 1,000, each with at least 20 ratings and 10
   ratings of 4.0 or higher)
2. hide a random 20% of each user's ratings
3. build the profile from the other 80%
4. check whether the hidden movies rated 4.0 or higher appear in the top-K list

The split is seeded per user (`--seed`), so runs are reproducible.

```bash
python -m movie_recommender.evaluation.evaluate                 # content model + popularity and random baselines
python -m movie_recommender.evaluation.evaluate --reuse-split   # same split, skips re-reading ratings.csv
python -m movie_recommender.evaluation.evaluate --n-users 200   # quicker run
```

**Metrics**, at K = 10, 20 and 50, with 95% bootstrap confidence intervals over
users:

- hit rate, precision, recall, NDCG, MRR
- genre diversity (mean pairwise Jaccard distance)
- catalog coverage

The content model and both baselines are scored against the same hidden movies.

**Avoiding leakage:** the popularity baseline counts ratings without the hidden
rows, and item tags are rebuilt from `tags.csv` without the sampled users' tags.

**Output** goes to `evaluation_results/`: `summary.csv`, `per_user.csv`,
`split.csv`, `run_info.json`, and `metrics_vs_k.png` if matplotlib is installed.

### Data pipeline validation

```bash
python -m movie_recommender.evaluation.pipeline_validation
```

This checks the merged catalog for unique keys, row multiplication across merges,
and missing fields. It also runs synthetic tests for duplicate or missing keys,
and writes a JSON report to `evaluation_results/`.

---

## Project structure

```text
.
├── app.py                          # Streamlit entry point (runs movie_recommender/ui/app.py)
├── movie_recommender/
│   ├── paths.py                    # shared paths to the data and results folders
│   ├── model/
│   │   └── content_recommender.py  # TF-IDF features, profiles, cosine KNN, ranking
│   ├── cli/
│   │   ├── recommender_cli.py      # command-line recommender
│   │   └── demo.py                 # preset taste profiles
│   ├── ui/
│   │   ├── app.py                  # Streamlit Movie Web page
│   │   └── movie_web.py            # graph and layout logic (testable without Streamlit)
│   ├── evaluation/
│   │   ├── evaluate.py             # held-out evaluation with baselines
│   │   └── pipeline_validation.py  # data merge validation
│   └── data/
│       ├── setup_data.py           # download, verify and build the datasets
│       └── data_display.py         # print samples of the raw datasets
├── tests/                          # unit tests (unittest)
├── notebooks/
│   └── merge_movielens_imdb.ipynb  # exploratory version of the MovieLens + IMDb merge
├── recommender_data/               # datasets (created by setup; not in git)
├── evaluation_results/             # evaluation output (not in git)
└── requirements.txt
```

---

## Running the tests

```bash
python -m unittest -v                         # all tests
python -m unittest tests.test_evaluate -v     # one test file
```

The tests use small synthetic catalogs, so they need neither the datasets nor an
internet connection. They report pass/fail; they don't print recommendation
tables.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `No module named movie_recommender` | Run commands from the project root, using `python -m ...` |
| `streamlit` or `pip` not found | Activate the virtual environment and use `python -m streamlit` / `python -m pip` |
| PowerShell won't run `Activate.ps1` | `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` |
| The app says the movie catalog is missing | Run `python -m movie_recommender.data.setup_data` (without `--skip-build`) |
| A download failed or was interrupted | Run the setup command again: it resumes and re-verifies |
| A title isn't found | Check the spelling, or add the year: `--like "Dune (1984)"` |

---

## Data sources and licences

- **MovieLens 32M**, GroupLens Research, University of Minnesota:
  <https://grouplens.org/datasets/movielens/32m/>. It may be redistributed only
  under its usage licence (see `recommender_data/movielens/ml-32m/README.txt`).
- **IMDb non-commercial datasets**: <https://developer.imdb.com/non-commercial-datasets/>.
  They are for personal and non-commercial use only.

For these reasons the data is downloaded by `setup_data` rather than committed to
this repository. If you need to download it by hand, the files are:

- `https://files.grouplens.org/datasets/movielens/ml-32m.zip`, extracted into `recommender_data/movielens/`
- `https://datasets.imdbws.com/title.basics.tsv.gz`, `title.ratings.tsv.gz` and
  `title.crew.tsv.gz`, saved into `recommender_data/imdb/`

Then run `python -m movie_recommender.data.setup_data`, which skips the files you
already have and builds the catalog.
