"""Explore the content-based recommender as an interactive web of movies.

Run from the project root:
    streamlit run app.py

The star in the middle is your taste profile (the mean TF-IDF vector of the
movies you like). It links to those movies (dashed) and to the movies
recommended from it. Click any movie to see why it is linked, expand its
nearest neighbours, add it to your liked movies, or remove it.
"""

from __future__ import annotations

from typing import Any

import altair as alt
import pandas as pd
import streamlit as st
from st_cytoscape import cytoscape

from content_recommender import ContentRecommender, is_informative_term
from demo import PRESETS
from movie_web import (
    GENRE_COLOURS,
    LAYOUT_DISTANCE_POWER,
    OTHER_COLOUR,
    YOU,
    MovieWeb,
    movie_label,
    pretty_term,
    pretty_terms,
)
from recommender_cli import (
    DEFAULT_DATA_PATH,
    DEFAULT_RATINGS_PATH,
    load_recommender,
    load_user_ratings,
)


MAX_USER_SEEDS = 8
CROWDED_NODES = 250
KIND_TEXT = {
    "seed": "One of your liked movies",
    "rec": "Recommended from your profile",
    "neighbour": "Found by expanding the web",
}
LAYOUT = {"name": "preset", "fit": True, "padding": 30}
STYLESHEET = [
    {
        "selector": "node",
        "style": {
            "label": "data(label)",
            "background-color": "data(colour)",
            "width": 16,
            "height": 16,
            "font-size": 9,
            "text-valign": "bottom",
            "text-margin-y": 3,
            "text-wrap": "wrap",
            "text-max-width": 110,
            # Hide labels that would render tiny when zoomed out; zoom in to read them.
            "min-zoomed-font-size": 8,
            "z-index": 10,
        },
    },
    {"selector": "node.rec", "style": {"width": 26, "height": 26, "font-size": 11}},
    {
        "selector": "node.seed",
        "style": {
            "width": 34,
            "height": 34,
            "font-size": 12,
            "font-weight": "bold",
            "border-width": 3,
            "border-color": "#ffb000",
        },
    },
    {
        "selector": "node.you",
        "style": {
            "shape": "star",
            "width": 54,
            "height": 54,
            "background-color": "#ffb000",
            "font-size": 14,
            "font-weight": "bold",
            # Below the movies, so a movie at distance 0 sits on top of the star,
            # with the label above so it does not collide with the movie's label.
            "z-index": 1,
            "text-valign": "top",
            "text-margin-y": -3,
        },
    },
    {
        "selector": "edge",
        "style": {
            "width": "mapData(w, 0.1, 0.7, 1, 7)",
            "line-color": "#9aa5b1",
            "opacity": 0.55,
            "curve-style": "straight",
        },
    },
    {
        "selector": "edge.seed-link",
        "style": {"width": 2, "line-style": "dashed", "line-color": "#ffb000", "opacity": 0.9},
    },
    {"selector": "edge.rec-link", "style": {"line-color": "#c8a24a"}},
    {"selector": "node:selected", "style": {"border-width": 4, "border-color": "#ff4b4b"}},
]

st.set_page_config(page_title="Movie Web", layout="wide")
state = st.session_state


@st.cache_resource(show_spinner="Building TF-IDF vectors and the KNN index…")
def get_model() -> ContentRecommender:
    model = load_recommender(DEFAULT_DATA_PATH, min_votes=100)
    model.fit_knn()
    return model


@st.cache_resource
def get_catalog(_model: ContentRecommender) -> pd.DataFrame:
    """Display columns of the catalog, one row per movie, indexed by movieId."""
    assert _model.data is not None
    wanted = ["movieId", "primaryTitle", "startYear", "genres_imdb", "averageRating", "numVotes", "tconst"]
    columns = [column for column in wanted if column in _model.data.columns]
    return _model.data[columns].drop_duplicates("movieId").set_index("movieId")


def init_state() -> None:
    defaults = {
        "movie_web": MovieWeb(),
        "seeds": [],  # liked movie IDs shown in the web
        "history": None,  # {movieId: rating} when a MovieLens user is loaded
        "user_id": None,
        "positions": {},
        "selected": None,  # Cytoscape element ID
        "last_value": None,  # last selection the graph component reported
        "core_key": None,
        "top_recs": [],  # (movieId, ranking score, cosine), best first
    }
    for name, value in defaults.items():
        if name not in state:
            state[name] = value


# --- profile and web updates ------------------------------------------------


def profile_inputs() -> tuple[list[Any], list[float] | None]:
    """Movie IDs (and ratings, for a MovieLens user) that make up the profile."""
    if state.history is None:
        return list(state.seeds), None
    ids = list(dict.fromkeys([*state.history, *state.seeds]))
    return ids, [state.history.get(movie_id, 5.0) for movie_id in ids]


def build_profile(model: ContentRecommender):
    ids, ratings = profile_inputs()
    if not ids:
        return None
    try:
        return model.build_profile_from_movie_ids(ids, ratings, ignore_missing=True)
    except ValueError:
        return None


def sync_core(model: ContentRecommender, ring: int, min_score: float) -> None:
    """Rebuild the profile's recommendation ring when its inputs change."""
    ids, ratings = profile_inputs()
    key = (
        tuple(ids),
        tuple(ratings or ()),
        ring,
        model.min_votes,
        min_score,
        LAYOUT_DISTANCE_POWER,
    )
    if key == state.core_key:
        return
    layout_changed = (
        state.core_key is None
        or len(state.core_key) != len(key)
        or state.core_key[-1] != LAYOUT_DISTANCE_POWER
    )
    if state.core_key is None or key[:2] != state.core_key[:2] or layout_changed:
        # A new profile or layout mapping invalidates the existing positions.
        state.positions = {}
    state.core_key = key
    seeds: list[tuple[Any, float]] = [(movie_id, 0.0) for movie_id in state.seeds]
    recs: list[tuple[Any, float]] = []
    top_recs: list[tuple[Any, float, float]] = []  # (movieId, ranking score, cosine), best first
    if ids:
        try:
            # Which movies to recommend uses the usual (IMDb-blended) ranking;
            # how far they sit from you is plain cosine similarity.
            result = model.get_top_n_recommendations_for_movie_ids(
                ids, ratings, n=ring, ignore_missing=True
            )
            profile = model.build_profile_from_movie_ids(ids, ratings, ignore_missing=True)
        except ValueError as error:
            st.warning(f"Could not recommend from these movies: {error}")
        else:
            assert model.movie_data is not None
            rec_ids = [int(movie_id) for movie_id in model.movie_data.loc[result.index, "movieId"]]
            ranked = [
                (movie_id, float(rank_score), float(cosine))
                for movie_id, rank_score, cosine in zip(
                    rec_ids, result["Similarity_Score"], model.similarities(profile, rec_ids)
                )
                if cosine >= min_score
            ]
            recs = [(movie_id, cosine) for movie_id, _, cosine in ranked]
            top_recs = ranked
            seeds = list(zip(state.seeds, map(float, model.similarities(profile, state.seeds))))
    state.top_recs = top_recs
    state.movie_web.set_core(seeds, recs)


def start_over(seeds: list[Any], history: dict | None = None, user_id: str | None = None) -> None:
    state.movie_web.reset()
    state.seeds = list(seeds)
    state.history = history
    state.user_id = user_id
    state.positions = {}
    state.selected = None
    state.core_key = None
    state.top_recs = []


# --- button callbacks (run before the script, so the page shows the result) ---


def add_seed(movie_id: Any) -> None:
    movie_id = int(movie_id)
    if movie_id not in state.seeds:
        state.seeds.append(movie_id)
    if state.history is not None:
        state.history.setdefault(movie_id, 5.0)
    state.selected = str(movie_id)


def remove_movie(movie_id: Any) -> None:
    if movie_id in state.seeds:
        state.seeds.remove(movie_id)
        if state.history is not None:
            state.history.pop(movie_id, None)
    state.movie_web.remove_node(movie_id)
    state.selected = None


def expand(model: ContentRecommender, movie_id: Any, k: int, min_score: float) -> None:
    try:
        result = model.neighbours(movie_id, k=k)
    except ValueError as error:
        st.toast(str(error))
        return
    added = 0
    for other, score in zip(result["movieId"], result["Cosine_Similarity"]):
        if score < min_score:
            continue
        added += int(other) not in state.movie_web.nodes
        state.movie_web.add_node(int(other), "neighbour")
        state.movie_web.add_edge(movie_id, int(other), float(score))
    if not added:
        st.toast("No new neighbours above the minimum score.")


def load_preset(model: ContentRecommender, name: str | None) -> None:
    if name is None:
        return
    try:
        seeds = model.movie_ids_for_titles(PRESETS[name]["titles"])
    except ValueError as error:
        st.toast(str(error))
        return
    start_over([int(movie_id) for movie_id in seeds])


def load_user(catalog: pd.DataFrame, user_id: str) -> None:
    try:
        with st.spinner(f"Reading user {user_id}'s ratings…"):
            ids, ratings = load_user_ratings(DEFAULT_RATINGS_PATH, user_id.strip())
    except (OSError, ValueError) as error:
        st.toast(str(error))
        return
    history = {
        int(movie_id): float(rating)
        for movie_id, rating in zip(ids, ratings)
        if movie_id in catalog.index
    }
    votes = catalog["numVotes"].fillna(0)
    liked = sorted(
        (movie_id for movie_id, rating in history.items() if rating >= 4.0),
        key=lambda movie_id: (history[movie_id], votes.at[movie_id]),
        reverse=True,
    )
    if not liked:
        st.toast(f"User {user_id} has no ratings of 4.0 or higher in the catalog.")
        return
    start_over(liked[:MAX_USER_SEEDS], history, user_id.strip())


# --- page sections ------------------------------------------------------------


def sidebar(model: ContentRecommender, catalog: pd.DataFrame) -> tuple[int, int, float]:
    with st.sidebar:
        st.header("Movie Web")
        st.caption("A web of similar movies from the TF-IDF / KNN recommender.")

        st.subheader("Movies you like")
        query = st.text_input("Search titles", placeholder="e.g. Alien").strip()
        if query:
            titles = catalog["primaryTitle"].astype(str)
            hits = catalog[titles.str.contains(query, case=False, regex=False)]
            hits = hits.sort_values("numVotes", ascending=False, na_position="last").head(15)
            if hits.empty:
                st.caption("No matching titles.")
            else:
                pick = st.selectbox(
                    "Matches", hits.index.tolist(), format_func=lambda m: movie_label(catalog, m)
                )
                st.button(
                    "Add to liked movies",
                    on_click=add_seed,
                    args=(pick,),
                    type="primary",
                    use_container_width=True,
                )

        preset = st.selectbox(
            "…or start from a preset",
            list(PRESETS),
            index=None,
            placeholder="Choose a preset",
            format_func=lambda name: name.replace("_", " "),
        )
        st.button(
            "Load preset",
            on_click=load_preset,
            args=(model, preset),
            disabled=preset is None,
            use_container_width=True,
        )
        with st.expander("…or a MovieLens user"):
            user_id = st.text_input("User ID", placeholder="e.g. 1").strip()
            st.button(
                "Load user",
                on_click=load_user,
                args=(catalog, user_id),
                disabled=not user_id,
                use_container_width=True,
            )
            st.caption(
                f"Seeds the web with the user's {MAX_USER_SEEDS} top-rated movies; "
                "recommendations use their whole rating history."
            )

        st.subheader("Web settings")
        ring = st.slider(
            "Recommendations around you",
            3,
            200,
            8,
            help="More than ~50 gets dense; zoom in to read the labels.",
        )
        k = st.slider("Neighbours per expansion", 2, 12, 6)
        min_score = st.slider(
            "Minimum score",
            0.0,
            0.6,
            0.1,
            0.05,
            help="Cosine similarity a link needs to be drawn.",
        )
        # min_votes is only read at query time, so the cached model needs no rebuild.
        model.min_votes = st.select_slider(
            "Minimum IMDb votes", [0, 100, 1_000, 10_000, 100_000], value=100
        )
        st.button("Reset", on_click=start_over, args=([],), use_container_width=True)
    return ring, k, min_score


def link_line(name: str, score: float | None, terms: list[str]) -> str:
    score_text = f" · {score:.2f}" if score is not None else ""
    reasons = " · ".join(pretty_terms(terms)) or "_no shared features_"
    return f"**{name}**{score_text}  \n{reasons}"


def show_movie(model, catalog, profile, movie_id, k, min_score) -> None:
    web = state.movie_web
    kind = web.nodes[movie_id]
    row = catalog.loc[movie_id]
    st.subheader(movie_label(catalog, movie_id))
    st.caption(f"{row['genres_imdb']} · {KIND_TEXT[kind]}")
    rating = row.get("averageRating")
    similarity = (
        float(model.similarities(profile, [movie_id])[0]) if profile is not None else None
    )
    left, right = st.columns(2)
    left.metric("IMDb rating", f"{rating:.1f}" if pd.notna(rating) else "–")
    right.metric(
        "Similarity to you",
        f"{similarity:.2f}" if similarity is not None else "–",
        help="Cosine similarity between your taste profile and this movie (1 = identical).",
    )
    tconst = row.get("tconst")
    if isinstance(tconst, str) and tconst:
        st.markdown(f"[Open on IMDb ↗](https://www.imdb.com/title/{tconst}/)")

    expand_col, like_col, remove_col = st.columns(3)
    expand_col.button(
        "Expand",
        on_click=expand,
        args=(model, movie_id, k, min_score),
        type="primary",
        use_container_width=True,
        help=f"Add this movie's {k} nearest neighbours to the web.",
    )
    like_col.button(
        "Like",
        on_click=add_seed,
        args=(movie_id,),
        disabled=kind == "seed",
        use_container_width=True,
    )
    remove_col.button("Remove", on_click=remove_movie, args=(movie_id,), use_container_width=True)

    st.markdown("**Linked to**")
    for other, score in web.links_of(movie_id)[:12]:
        if other == YOU:
            if kind == "seed":
                st.markdown(f"**Your taste profile** · {score:.2f} · you liked this")
            elif profile is not None:
                st.markdown(
                    link_line("Your taste profile", score, model.explain_match(profile, movie_id))
                )
        else:
            st.markdown(
                link_line(movie_label(catalog, other), score, model.explain_pair(movie_id, other))
            )


def show_profile(catalog: pd.DataFrame) -> None:
    st.subheader("Your taste profile")
    if state.user_id is not None:
        st.caption(f"MovieLens user {state.user_id} · {len(state.history)} ratings in the catalog")
    st.write("The mean TF-IDF vector of these movies:")
    for movie_id in state.seeds:
        st.markdown(f"- {movie_label(catalog, movie_id)}")


def details(model, catalog, profile, k, min_score) -> None:
    target = state.movie_web.element_ids().get(state.selected)
    if target is None:
        st.caption("Click a movie to see why it's in your web.")
    elif target == YOU:
        show_profile(catalog)
    else:
        show_movie(model, catalog, profile, target, k, min_score)


def horizontal_bar_chart(
    data: pd.DataFrame,
    category: str,
    value: str,
    height: int | None = None,
) -> None:
    chart = alt.Chart(data).mark_bar().encode(
        x=alt.X(f"{value}:Q", title=None),
        y=alt.Y(f"{category}:N", sort="-x", title=None),
        tooltip=[
            alt.Tooltip(f"{category}:N"),
            alt.Tooltip(f"{value}:Q", format=".3f"),
        ],
    )
    if height is not None:
        chart = chart.properties(height=height)
    st.altair_chart(chart, use_container_width=True)


def top_recommendations(catalog: pd.DataFrame) -> None:
    with st.expander("Top 5 recommendations", expanded=True):
        top = state.top_recs[:5]
        if not top:
            st.caption("Add liked movies to get recommendations.")
            return
        chart = pd.DataFrame(
            {
                "movie": [movie_label(catalog, movie_id) for movie_id, _, _ in top],
                "score": [round(score, 3) for _, score, _ in top],
            }
        )
        horizontal_bar_chart(chart, "movie", "score", height=220)
        cosines = " · ".join(
            f"{movie_label(catalog, movie_id)}: {cosine:.2f}" for movie_id, _, cosine in top
        )
        st.caption(
            "Score = cosine similarity × (0.7 + 0.3 × IMDb rating / 10), the recommender's "
            f"ranking. Cosine similarity to you (sets visual link length): {cosines}"
        )


def why_these(model: ContentRecommender, profile) -> None:
    with st.expander("Why these movies? Top features in your profile"):
        if profile is None:
            st.caption("Add some liked movies first.")
        else:
            terms = model.top_profile_terms(profile, k=60)
            terms = terms[terms["term"].map(is_informative_term)].copy()
            terms["feature"] = terms["term"].map(pretty_term)
            chart = terms.groupby("feature", as_index=False, sort=False)["weight"].sum().head(12)
            horizontal_bar_chart(chart, "feature", "weight")
        chips = "".join(
            f"<span style='white-space:nowrap;margin-right:12px'>"
            f"<span style='display:inline-block;width:10px;height:10px;border-radius:50%;"
            f"background:{colour};margin-right:4px'></span>{genre}</span>"
            for genre, colour in [*GENRE_COLOURS.items(), ("Other", OTHER_COLOUR)]
        )
        st.markdown(f"**Node colours** &nbsp; {chips}", unsafe_allow_html=True)


def main() -> None:
    init_state()
    try:
        model = get_model()
    except (OSError, ValueError) as error:
        st.error(f"Could not load the movie catalog from `{DEFAULT_DATA_PATH}`: {error}")
        st.stop()
    catalog = get_catalog(model)

    ring, k, min_score = sidebar(model, catalog)
    sync_core(model, ring, min_score)
    web: MovieWeb = state.movie_web
    if not web.nodes:
        st.title("Movie Web")
        st.info(
            "Search for a movie you like in the sidebar (or load a preset) to start your web. "
            "Then click movies to see why they're linked and expand their neighbours."
        )
        return

    state.positions = web.layout(state.positions)
    if state.selected not in web.element_ids():
        state.selected = None
    profile = build_profile(model)

    graph_col, detail_col = st.columns([3, 2], gap="medium")
    with graph_col:
        value = cytoscape(
            web.to_cytoscape(catalog, state.positions),
            STYLESHEET,
            height="650px",
            layout=LAYOUT,
            selection_type="single",
            min_zoom=0.2,
            max_zoom=5,
            key="movie_graph",
        )
        # Only a new click counts. An unchanged value may be stale (e.g. a movie
        # that was just removed), and an empty one (background click, or the
        # graph redrawn after Expand) keeps the last clicked movie in the panel.
        if value != state.last_value:
            state.last_value = value
            clicked = [node for node in (value or {}).get("nodes", []) if node in web.element_ids()]
            if clicked:
                state.selected = clicked[0]
        movie_count = len(web.nodes) - (YOU in web.nodes)
        st.caption(
            f"{movie_count} movies · {len(web.edges)} links · "
            "link length = (1 − cosine similarity)⁸ (shorter and thicker = more similar)"
            + (" · getting crowded: try Remove or Reset" if movie_count > CROWDED_NODES else "")
        )
    with detail_col:
        top_recommendations(catalog)
        details(model, catalog, profile, k, min_score)
    why_these(model, profile)


main()
