# Content-backed-movie-recommendation-system

Install the Python dependencies with `python -m pip install -r requirements.txt`.
The MovieLens and IMDb files should be under `recommender_data/`. The recommender
reads two files: the per-movie catalog
`recommender_data/movie_features.csv` (built by `python -m movie_recommender.data.setup_data`, or by hand with `notebooks/merge_movielens_imdb.ipynb`)
and, for `--user-id`, MovieLens `recommender_data/movielens/ml-32m/ratings.csv`.
## Setup

From the project root, install the Python dependencies:

```text
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Run the install command once in each Python environment after cloning (and
again after pulling dependency changes). Starting Streamlit does not install
Python packages automatically. The app supports Streamlit 1.32.0 and newer.

The MovieLens and IMDb files should be under `recommender_data/`. The build
command later in this README joins them into `recommender_data/interactions.csv`.

### Linux setup

```bash
python -m pip install -r requirements.txt
mkdir -p recommender_data/movielens recommender_data/imdb

curl -L -o ml-32m.zip https://files.grouplens.org/datasets/movielens/ml-32m.zip
unzip ml-32m.zip -d recommender_data/movielens
rm ml-32m.zip

curl -L -o recommender_data/imdb/title.basics.tsv.gz https://datasets.imdbws.com/title.basics.tsv.gz
curl -L -o recommender_data/imdb/title.ratings.tsv.gz https://datasets.imdbws.com/title.ratings.tsv.gz
curl -L -o recommender_data/imdb/title.crew.tsv.gz https://datasets.imdbws.com/title.crew.tsv.gz
```

### Windows setup

Run these commands in PowerShell from the project root:

```powershell
python -m pip install -r requirements.txt
New-Item -ItemType Directory -Force recommender_data\movielens, recommender_data\imdb

Invoke-WebRequest "https://files.grouplens.org/datasets/movielens/ml-32m.zip" `
  -OutFile ml-32m.zip
Expand-Archive ml-32m.zip -DestinationPath recommender_data\movielens -Force
Remove-Item ml-32m.zip

$imdb = "recommender_data\imdb"
Invoke-WebRequest "https://datasets.imdbws.com/title.basics.tsv.gz" `
  -OutFile "$imdb\title.basics.tsv.gz"
Invoke-WebRequest "https://datasets.imdbws.com/title.ratings.tsv.gz" `
  -OutFile "$imdb\title.ratings.tsv.gz"
Invoke-WebRequest "https://datasets.imdbws.com/title.crew.tsv.gz" `
  -OutFile "$imdb\title.crew.tsv.gz"
```

In Windows PowerShell, `curl` is an alias for `Invoke-WebRequest`, so commands
using Unix options such as `curl -O` are not valid. Use `curl.exe -O` or the
PowerShell commands above.

Meeting 2 (23-Sep-2026)
How do you validate accuracy?
no real users so there's a difficulty in testing
the recommendation system can be wrong,
there is no ground truth
-- look into how to validate a recommendation system

Meeting 3 (30-Sep-2026)
Start with K-NN, vary K, re-run, check how the set of movies are classified....
check other classification approach
visualize 

What are the mathematical tools?

## Content-based recommender

`data_display.py --build-interactions` joins MovieLens ratings and tags with
IMDb title, genre, director, writer, and rating/vote-count metadata.
`content_recommender.py` builds a TF-IDF vector `x_i` for each movie from its
genres, user tags, directors, and writers. By default, movies with fewer than
100 IMDb votes are not recommended. For a user with highly rated movies
(`rating >= 4.0`), the model combines each movie's TF-IDF feature vector into
one user profile:

```text
weight = rating - 3
user profile = weighted average of liked movies' feature vectors
```

Only movies rated 4.0 or higher are included. This gives a 4-star movie weight
1 and a 5-star movie weight 2.

The recommender fits `sklearn.neighbors.NearestNeighbors` with
`metric="cosine"`. Its similarity score is `1 - distance`, and movies already
seen by the user are removed before selecting the top results.

Recommend from a MovieLens user's rating history:

```text
python -m movie_recommender.cli.recommender_cli --user-id 123 -n 10
```

`--user-id` reads only that user's rows from MovieLens `ratings.csv` (in
chunks, stopping once past the user, since the file is ordered by userId) and
joins them to `movie_features.csv` on `movieId`. Rated movies that are not in
the catalog are skipped. Use `--movielens-ratings PATH` to point at a different
ratings file. The merged `interactions.csv` from `--build-interactions` is not
needed: it repeats every movie's features on each of its ~32M ratings and
grows to hundreds of GB.

For a quick title-based test, use the existing movie-feature catalog directly;
this does not read any ratings file. The
recommendation table is printed in the terminal:

```text
python -m movie_recommender.cli.recommender_cli --like "The Shining" --like "American Psycho" -n 10
```

The `--like` titles are treated as equally preferred. This matches the
title-input use case and does not ask the user to enter ratings. The
rating-weighted profile formula above applies only to `--user-id`: it reads
existing ratings for that MovieLens user from `ratings.csv`. It does not
represent ratings provided by the person currently running the recommender.
Use `--user-id` only when you have a user ID with rating history.

For a new user who is not in MovieLens, pass a CSV with a `movieId` column and
an optional `rating` column. Without ratings, the profile is the plain average
of the listed movies' vectors. With ratings, the `rating - 3` weighting above
is used. Every listed movie is excluded from the results. Add `--show-profile`
to print the highest-weighted features of the profile vector:

```text
python -m movie_recommender.cli.recommender_cli --ratings-file test_user_profile.csv --show-profile
```

`python -m unittest -v` runs assertions and reports pass/fail; it does not
print the recommendations table.

For duplicate titles, the highest-vote IMDb match is selected by default; add
the release year in parentheses to choose a specific release. Use `--min-votes`
to change the vote-count cutoff.
The merged CSV includes `movieId`, `userId`, `rating`, `primaryTitle`,
`genres_imdb`, `grouped_tags`, and `numVotes`; `directors` and `writers` are
joined as additional text features.

## Interactive movie web

`app.py` is a Streamlit UI that shows recommendations as a web of movies
instead of a table. It reads only `recommender_data/movie_features.csv`
(plus `ratings.csv` if you load a MovieLens user).

```text
python -m streamlit run app.py
```

Pick liked movies in the sidebar (title search, a preset from `demo.py`, or a
MovieLens user ID). The star in the middle is your profile vector: dashed links
go to the movies you liked, solid links to the movies recommended from it.
Click a movie to see its details and the TF-IDF terms it shares with each
linked movie, then **Expand** to add its nearest neighbours (`neighbours()`),
**Like** to add it to the profile, or **Remove** to prune it. Nodes are
coloured by genre, and existing nodes keep their place as the web grows.
Nodes can't be dragged, since their
positions encode distance. The recommendation ring holds up to 200 movies;
labels hide when zoomed out, so zoom in to read them.

Link length is the cosine distance `1 - cosine similarity`, the same distance
the KNN uses, at a fixed 600 px per unit. It is deliberately not min-max or
z-score rescaled to the movies on screen, because then a length would mean
something different in every web. With one liked movie the profile is that
movie's vector (similarity 1, distance 0), so it sits on top of the star. Each
movie is placed exactly at its distance from its most similar linked node;
when a movie has several links, the others are only approximately to scale.
Lengths, thickness, the minimum-score slider and the "Similarity to you" stat
all use plain cosine similarity. Which movies are recommended still uses the
usual ranking, which blends in the IMDb rating.
Crew IDs have no names in the dataset, so shared directors and writers show as
"same director" / "same writer". Stop words and numbers are left out of the
explanations, but the model features are unchanged. The graph logic lives in
`movie_web.py`, which `test_movie_web.py` tests without Streamlit.

## Held-out evaluation

`evaluate.py` measures how well the recommender predicts movies a user
actually liked. It samples MovieLens users (default 1000, each with at least
20 ratings and 10 ratings >= 4.0), hides a random 20% of each user's ratings,
builds the profile from the other 80%, and checks whether the hidden movies
rated 4.0 or higher appear in the top-K list. The split is seeded per user
(`--seed`), so runs are reproducible.

```text
python -m movie_recommender.evaluation.evaluate                         # content model + popularity and random baselines
python -m movie_recommender.evaluation.evaluate --reuse-split           # same split, skips re-reading ratings.csv
python -m unittest tests.test_evaluate -v
```

Metrics at K = 10, 20, 50: hit rate, precision, recall, NDCG, MRR, genre
diversity (mean pairwise Jaccard distance) and catalog coverage, with 95%
bootstrap confidence intervals over users. The content model and both
baselines are scored against the same hidden movies.

To avoid leakage, the popularity baseline counts ratings without the hidden
rows, and the item tags are rebuilt from `tags.csv` without the sampled
users' tags. Results go to `evaluation_results/` (`summary.csv`,
`per_user.csv`, `split.csv`, and a plot if matplotlib is installed).
