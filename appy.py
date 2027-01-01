"""
Global Movie Industry Explorer (TMDB)
Multi-page Streamlit application backed by MySQL (`tmdb_movies`).

Pages:
  1. Filters        — Shared filter controls persisted via st.session_state + live count
  2. Dashboard      — KPI cards, Top 10 revenue, genre mix, budget vs revenue, dynamic insight
  3. Query Explorer — All 10 SQL questions from 02_sql_analysis.ipynb with table, chart & insight

Run locally:
    streamlit run app.py
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL, Engine

# Load environment variables from a local .env file if python-dotenv is installed
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

ASSET_DIR = Path(__file__).parent / "asset"

ICONS = {
    "page": str(ASSET_DIR / "film_clapperboard.png"),
    "brand": str(ASSET_DIR / "landing-page.png"),
    "login": "🔐",
    "filters": str(ASSET_DIR / "filter.png"),
    "dashboard": str(ASSET_DIR / "dashboard.png"),
    "query_explorer": str(ASSET_DIR / "explore.png"),
}

st.set_page_config(
    page_title="TMDB Movie Analytics",
    page_icon=ICONS["page"],
    layout="wide",
    initial_sidebar_state="expanded",
)
st.logo(ICONS["brand"])

# ---------------------------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------------------------


PRIMARY_COLOR = "#1F6F8B"
ACCENT_COLOR = "#E06D53"
HIGHLIGHT_COLOR = "#2A9D8F"
MUTED_COLOR = "#9AA5B1"
DATA_DIR = Path("data")

st.markdown(
    """
    <style>
        /* All tiles: sidebar, Filters page and Dashboard */
        div[data-testid="stMetric"] {
            background-color: #CF4250;
            border: 1px solid #CF4250;
            border-radius: 10px;
            padding: 12px 16px;
        }
        div[data-testid="stMetric"] * {
            color: #FFFFFF !important;
            fill: #FFFFFF !important;
        }
        .small-note {
            color: #64748B;
            font-size: 0.85rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Formatting Helpers
# ---------------------------------------------------------------------------
def format_usd(value: float | int | None) -> str:
    """Format a USD figure compactly for KPI cards and insight boxes."""
    if value is None or pd.isna(value):
        return "N/A"
    sign = "-" if value < 0 else ""
    abs_val = abs(float(value))
    if abs_val >= 1e9:
        return f"{sign}${abs_val / 1e9:.2f}B"
    if abs_val >= 1e6:
        return f"{sign}${abs_val / 1e6:.1f}M"
    if abs_val >= 1e3:
        return f"{sign}${abs_val / 1e3:.0f}K"
    return f"{sign}${abs_val:,.0f}"


def fmt_rating(value: Any, decimals: int = 2) -> str:
    """Safely format nullable rating floats."""
    return f"{float(value):.{decimals}f}" if pd.notna(value) else "N/A"

def with_icon(icon: str, label: str) -> str:
    """Prefix a heading label with an icon without leaving extra spaces when empty."""
    return f"{icon} {label}".strip() if icon else label

def page_heading(icon: str, label: str) -> None:
    col1, col2 = st.columns([1, 14], vertical_alignment="center")
    col1.image(icon, width=50)
    col2.title(label)

def format_table_headers(df: pd.DataFrame) -> pd.DataFrame:
    """Return a display copy with '_' removed and every word's first letter capitalised."""
    display_df = df.copy()
    display_df.columns = [
        " ".join(word.capitalize() for word in str(col).replace("_", " ").split())
        for col in display_df.columns
    ]
    return display_df

def format_money(value) -> str:
    """Show billions, millions or the actual value, depending on size."""
    if pd.isna(value):
        return "N/A"
    sign = "-" if value < 0 else ""
    amount = abs(float(value))
    if amount >= 1_000_000_000:
        return f"{sign}${amount / 1_000_000_000:,.2f}B"
    if amount >= 1_000_000:
        return f"{sign}${amount / 1_000_000:,.1f}M"
    return f"{sign}${amount:,.0f}"


def show_table(df: pd.DataFrame) -> None:
    """Display a table with readable money values."""
    money_cols = [
        "budget", "revenue", "profit_usd",
        "avg_budget", "avg_revenue", "avg_profit", "avg_known_revenue",
    ]
    out = df.copy()
    present = [col for col in money_cols if col in out.columns]

    for col in present:
        out[col] = pd.to_numeric(out[col], errors="coerce")
        if "profit" not in col:
            out[col] = out[col].where(out[col] > 0)   # 0 means unknown

    # Stop years showing as 2016.00
    if "release_year" in out.columns and pd.api.types.is_numeric_dtype(out["release_year"]):
        out["release_year"] = out["release_year"].astype("Int64")

    money_headers = list(format_table_headers(out[present]).columns)
    styled = (
        format_table_headers(out)
        .style
        .format(precision=2)                      # other decimal columns
        .format(format_money, subset=money_headers)
    )

    st.dataframe(styled, use_container_width=True, hide_index=True)

def safe_str_year(series: pd.Series) -> pd.Series:
    """Convert nullable year values into Plotly-safe strings."""
    return series.apply(lambda x: str(int(x)) if pd.notna(x) else "Unknown")


# ---------------------------------------------------------------------------
# Database Connection Helpers (MySQL via SQLAlchemy + PyMySQL)
# ---------------------------------------------------------------------------
def get_secret_or_env(key: str, default: str = "") -> str:
    """Read a config value from env vars first, then Streamlit secrets, then default."""
    env_val = os.getenv(key)
    if env_val:
        return env_val
    try:
        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return default


def resolve_db_config() -> Optional[dict[str, Any]]:
    """Return MySQL connection settings or None if password has not been provided yet."""
    host = st.session_state.get("db_host") or get_secret_or_env("MYSQL_HOST", "localhost")
    port_raw = st.session_state.get("db_port") or get_secret_or_env("MYSQL_PORT", "3306")
    user = st.session_state.get("db_user") or get_secret_or_env("MYSQL_USER", "root")
    password = st.session_state.get("db_password") or get_secret_or_env("MYSQL_PASSWORD", "")
    database = st.session_state.get("db_name") or get_secret_or_env("MYSQL_DB", "tmdb_movies")

    if not password:
        return None
    try:
        port = int(port_raw)
    except ValueError:
        port = 3306

    return {
        "host": host,
        "port": port,
        "user": user,
        "password": password,
        "database": database,
    }


@st.cache_resource(show_spinner=False)
def get_engine(host: str, port: int, user: str, password: str, database: str) -> Engine:
    """Create and cache a SQLAlchemy MySQL engine safely using URL.create."""
    conn_url = URL.create(
        drivername="mysql+pymysql",
        username=user,
        password=password,
        host=host,
        port=port,
        database=database,
        query={"charset": "utf8mb4"},
    )
    return create_engine(
        conn_url,
        pool_pre_ping=True,
        connect_args={"init_command": "SET SESSION group_concat_max_len = 8192"},
        future=True,
    )


def test_connection(engine: Engine) -> tuple[bool, str]:
    """Verify the MySQL connection and confirm required tables exist."""
    try:
        with engine.connect() as conn:
            tables_df = pd.read_sql_query(text("SHOW TABLES;"), con=conn)
        present = {str(v).lower() for v in tables_df.iloc[:, 0].tolist()} if not tables_df.empty else set()
        required = {"movies", "genres", "movie_genres", "cast", "crew", "movie_keywords"}
        missing = sorted(required - present)
        if missing:
            return (
                False,
                f"Connected to MySQL, but missing table(s): {', '.join(missing)}. Run 01_data_cleaning.ipynb first.",
            )
        return True, ""
    except Exception as exc:
        return False, str(exc)


@st.cache_data(ttl=600, show_spinner="Loading data from MySQL...")
def load_base_data(host: str, port: int, user: str, password: str, database: str) -> dict[str, Any]:
    """Load base relational tables from MySQL once and cache for snappy filtering."""
    engine = get_engine(host, port, user, password, database)
    with engine.connect() as conn:
        movies = pd.read_sql_query(text("SELECT * FROM movies;"), con=conn)
        genres = pd.read_sql_query(text("SELECT * FROM genres ORDER BY genre_name;"), con=conn)
        movie_genres = pd.read_sql_query(text("SELECT movie_id, genre_id FROM movie_genres;"), con=conn)
        cast_links = pd.read_sql_query(text("SELECT DISTINCT movie_id, person_id FROM `cast`;"), con=conn)
        directors = pd.read_sql_query(
            text(
                """
                SELECT
                    cr.person_id,
                    cr.person_name AS director_name,
                    COUNT(DISTINCT cr.movie_id) AS movie_count
                FROM crew cr
                WHERE cr.job = 'Director'
                  AND cr.person_name IS NOT NULL
                GROUP BY cr.person_id, cr.person_name
                ORDER BY movie_count DESC, cr.person_name ASC;
                """
            ),
            con=conn,
        )

    # Clean numeric & date types
    movies["release_date"] = pd.to_datetime(movies["release_date"], errors="coerce")
    movies["release_year"] = movies["release_date"].dt.year
    for col in ["movie_id", "runtime", "budget", "revenue", "popularity", "vote_average", "vote_count"]:
        movies[col] = pd.to_numeric(movies[col], errors="coerce")
    movies["original_language"] = movies["original_language"].fillna("unknown").astype(str)

    movie_genres["movie_id"] = pd.to_numeric(movie_genres["movie_id"], errors="coerce").astype(int)
    movie_genres["genre_id"] = pd.to_numeric(movie_genres["genre_id"], errors="coerce").astype(int)
    genres["genre_id"] = pd.to_numeric(genres["genre_id"], errors="coerce").astype(int)
    cast_links["movie_id"] = pd.to_numeric(cast_links["movie_id"], errors="coerce").astype(int)
    cast_links["person_id"] = pd.to_numeric(cast_links["person_id"], errors="coerce").astype(int)

    # Preserve original CSV row order for primary_genre (InnoDB sorts PK by genre_id ascending)
    mg_csv_path = DATA_DIR / "movie_genres.csv"
    if mg_csv_path.exists():
        mg_raw = pd.read_csv(mg_csv_path)
        mg_raw.columns = (
            mg_raw.columns.astype(str)
            .str.strip()
            .str.lower()
            .str.replace(r"[\s\-]+", "_", regex=True)
        )
        mg_raw["movie_id"] = pd.to_numeric(mg_raw["movie_id"], errors="coerce")
        mg_raw["genre_id"] = pd.to_numeric(mg_raw["genre_id"], errors="coerce")
        mg_raw = mg_raw.dropna(subset=["movie_id", "genre_id"]).copy()
        mg_raw["movie_id"] = mg_raw["movie_id"].astype(int)
        mg_raw["genre_id"] = mg_raw["genre_id"].astype(int)
        valid_pairs = set(zip(movie_genres["movie_id"], movie_genres["genre_id"]))
        mg_ordered = mg_raw[
            [pair in valid_pairs for pair in zip(mg_raw["movie_id"], mg_raw["genre_id"])]
        ].drop_duplicates(subset=["movie_id", "genre_id"], keep="first")
        pg_source = "original CSV order"
    else:
        mg_ordered = movie_genres.sort_values(["movie_id", "genre_id"])
        pg_source = "MySQL genre_id order"

    primary_genre_df = (
        mg_ordered.drop_duplicates(subset=["movie_id"], keep="first")
        .merge(genres[["genre_id", "genre_name"]], on="genre_id", how="left")[["movie_id", "genre_name"]]
        .rename(columns={"genre_name": "primary_genre"})
    )

    movies = movies.merge(primary_genre_df, on="movie_id", how="left")
    movies["primary_genre"] = movies["primary_genre"].fillna("Unclassified")

    # Pre-joined movie-genre names for fast Dashboard aggregations
    mg_named = movie_genres.merge(genres[["genre_id", "genre_name"]], on="genre_id", how="inner")

    return {
        "movies": movies,
        "genres": genres,
        "movie_genres": mg_named,
        "cast_links": cast_links,
        "directors": directors,
        "primary_genre_source": pg_source,
    }


@st.cache_data(ttl=600, show_spinner="Running SQL query...")
def run_sql_query(
    host: str,
    port: int,
    user: str,
    password: str,
    database: str,
    sql: str,
    params: Optional[dict[str, Any]] = None,
) -> pd.DataFrame:
    """Execute a parameterised SQL query directly against MySQL and cache the result."""
    engine = get_engine(host, port, user, password, database)
    with engine.connect() as conn:
        return pd.read_sql_query(text(sql), con=conn, params=params)


def render_login_screen(error_msg: str = "") -> None:
    """Display a clean MySQL credential form when .env / env vars are absent."""
    st.title(with_icon(ICONS["login"], "Insights — Connect to MySQL"))
    st.write(
        "Enter your local MySQL credentials for the cleaned `tmdb_movies` database, "
        "or create a `.env` file in your project root (`MYSQL_HOST`, `MYSQL_PORT`, "
        "`MYSQL_USER`, `MYSQL_PASSWORD`, `MYSQL_DB`) to auto-connect."
    )
    if error_msg:
        st.error(f"Connection issue: {error_msg}")

    with st.form("mysql_login_form", clear_on_submit=False):
        col1, col2 = st.columns([3, 1])
        with col1:
            host = st.text_input(
                "MySQL Host",
                value=st.session_state.get("db_host", get_secret_or_env("MYSQL_HOST", "localhost")),
            )
        with col2:
            port = st.text_input(
                "Port",
                value=str(st.session_state.get("db_port", get_secret_or_env("MYSQL_PORT", "3306"))),
            )

        col3, col4 = st.columns(2)
        with col3:
            user = st.text_input(
                "Username",
                value=st.session_state.get("db_user", get_secret_or_env("MYSQL_USER", "root")),
            )
        with col4:
            database = st.text_input(
                "Database Name",
                value=st.session_state.get("db_name", get_secret_or_env("MYSQL_DB", "tmdb_movies")),
            )

        password = st.text_input("MySQL Password", type="password", placeholder="Enter password (kept in session only)")
        submitted = st.form_submit_button("Connect to Database", type="primary")

    if submitted:
        if not password:
            st.warning("Please enter your MySQL password to connect.")
            return
        st.session_state["db_host"] = host.strip()
        st.session_state["db_port"] = port.strip()
        st.session_state["db_user"] = user.strip()
        st.session_state["db_name"] = database.strip()
        st.session_state["db_password"] = password
        st.rerun()


# ---------------------------------------------------------------------------
# Filter State Management (persists reliably across page switches)
# ---------------------------------------------------------------------------
def get_filter_defaults(movies: pd.DataFrame) -> dict[str, Any]:
    """Compute default filter bounds directly from the loaded catalogue."""
    valid_years = movies["release_year"].dropna()
    min_year = int(valid_years.min()) if not valid_years.empty else 1900
    max_year = int(valid_years.max()) if not valid_years.empty else 2026
    return {
        "sel_genres": [],  # Empty list means ALL genres
        "sel_year_range": (min_year, max_year),
        "sel_min_rating": 0.0,
        "sel_language": "All Languages",
        "sel_include_undated": True,
        "sel_include_unrated": True,
        "min_year_bound": min_year,
        "max_year_bound": max_year,
    }


def init_filter_state(movies: pd.DataFrame) -> dict[str, Any]:
    """Initialise st.session_state filter keys once per session."""
    defaults = get_filter_defaults(movies)
    for key in [
        "sel_genres",
        "sel_year_range",
        "sel_min_rating",
        "sel_language",
        "sel_include_undated",
        "sel_include_unrated",
    ]:
        if key not in st.session_state:
            st.session_state[key] = defaults[key]
    if "filter_reset_nonce" not in st.session_state:
        st.session_state["filter_reset_nonce"] = 0
    return defaults


def reset_filters(defaults: dict[str, Any]) -> None:
    """Reset all persistent filter values and bump widget keys cleanly."""
    st.session_state["sel_genres"] = defaults["sel_genres"]
    st.session_state["sel_year_range"] = defaults["sel_year_range"]
    st.session_state["sel_min_rating"] = defaults["sel_min_rating"]
    st.session_state["sel_language"] = defaults["sel_language"]
    st.session_state["sel_include_undated"] = defaults["sel_include_undated"]
    st.session_state["sel_include_unrated"] = defaults["sel_include_unrated"]
    st.session_state["filter_reset_nonce"] += 1


def apply_filters(movies: pd.DataFrame, mg_named: pd.DataFrame) -> pd.DataFrame:
    """Filter movies using the values stored in st.session_state."""
    df = movies.copy()

    # Genre filter (OR match: movie carries at least one selected genre)
    sel_genres = st.session_state.get("sel_genres", [])
    if sel_genres:
        matching_ids = mg_named.loc[mg_named["genre_name"].isin(sel_genres), "movie_id"].unique()
        df = df.loc[df["movie_id"].isin(matching_ids)]

    # Release-year range filter
    yr_low, yr_high = st.session_state["sel_year_range"]
    include_undated = st.session_state.get("sel_include_undated", True)
    in_year = df["release_year"].between(yr_low, yr_high)
    if include_undated:
        df = df.loc[in_year | df["release_year"].isna()]
    else:
        df = df.loc[in_year]

    # Minimum rating filter (optionally keeps unvoted movies when slider is 0.0)
    min_rating = float(st.session_state.get("sel_min_rating", 0.0))
    include_unrated = st.session_state.get("sel_include_unrated", True)
    if min_rating > 0.0:
        df = df.loc[(df["vote_count"] > 0) & (df["vote_average"] >= min_rating)]
    elif not include_unrated:
        df = df.loc[df["vote_count"] > 0]

    # Original language filter
    sel_lang = st.session_state.get("sel_language", "All Languages")
    if sel_lang != "All Languages":
        df = df.loc[df["original_language"] == sel_lang]

    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Saved SQL Queries (All 10 questions from 02_sql_analysis.ipynb)
# ---------------------------------------------------------------------------
SAVED_QUERIES: dict[str, dict[str, str]] = {
    "Q1 — Action movies released after 2015": {
        "id": "Q1",
        "description": "JOIN across movies, movie_genres, and genres filtered to Action titles from 2016 onward.",
        "sql": """
SELECT
    m.title,
    m.release_date,
    YEAR(m.release_date) AS release_year
FROM movies m
INNER JOIN movie_genres mg ON m.movie_id = mg.movie_id
INNER JOIN genres g ON mg.genre_id = g.genre_id
WHERE g.genre_name = 'Action'
  AND m.release_date >= '2016-01-01'
ORDER BY m.release_date DESC, m.title ASC;
""",
    },
    "Q2 — Top 10 highest-grossing movies with genres": {
        "id": "Q2",
        "description": "Multi-table LEFT JOIN with GROUP_CONCAT to avoid duplicate rows while listing all genres.",
        "sql": """
SELECT
    m.movie_id,
    m.title,
    YEAR(m.release_date) AS release_year,
    COALESCE(
        GROUP_CONCAT(DISTINCT g.genre_name ORDER BY g.genre_name SEPARATOR ', '),
        'Unclassified'
    ) AS genres,
    m.budget,
    m.revenue
FROM movies m
LEFT JOIN movie_genres mg ON m.movie_id = mg.movie_id
LEFT JOIN genres g ON mg.genre_id = g.genre_id
WHERE m.revenue > 0
GROUP BY m.movie_id, m.title, m.release_date, m.budget, m.revenue
ORDER BY m.revenue DESC
LIMIT 10;
""",
    },
    "Q3 — Average budget and revenue by genre": {
        "id": "Q3",
        "description": "GROUP BY genre sorted by average revenue descending (strictly budget > 0 AND revenue > 0).",
        "sql": """
SELECT
    g.genre_name,
    COUNT(DISTINCT m.movie_id) AS movie_count,
    ROUND(AVG(m.budget), 0) AS avg_budget,
    ROUND(AVG(m.revenue), 0) AS avg_revenue,
    ROUND(AVG(m.revenue - m.budget), 0) AS avg_profit,
    ROUND(AVG(m.revenue) / NULLIF(AVG(m.budget), 0), 2) AS avg_rev_to_budget_ratio
FROM genres g
INNER JOIN movie_genres mg ON g.genre_id = mg.genre_id
INNER JOIN movies m ON mg.movie_id = m.movie_id
WHERE m.budget > 0
  AND m.revenue > 0
GROUP BY g.genre_id, g.genre_name
ORDER BY avg_revenue DESC;
""",
    },
    "Q4 — Top 10 most prolific actors": {
        "id": "Q4",
        "description": "Top 10 actors grouped by (person_id, actor_name) using COUNT(DISTINCT movie_id).",
        "sql": """
SELECT
    c.person_id,
    c.actor_name,
    COUNT(DISTINCT c.movie_id) AS movie_count,
    COUNT(*) AS total_credits,
    ROUND(AVG(CASE WHEN m.vote_count > 0 THEN m.vote_average END), 2) AS avg_movie_rating
FROM `cast` c
INNER JOIN movies m ON c.movie_id = m.movie_id
WHERE c.actor_name IS NOT NULL
GROUP BY c.person_id, c.actor_name
ORDER BY movie_count DESC, c.actor_name ASC
LIMIT 10;
""",
    },
    "Q5 — Directors with more than 3 movies": {
        "id": "Q5",
        "description": "GROUP BY + HAVING COUNT(DISTINCT movie_id) > 3 on crew rows where job = 'Director'.",
        "sql": """
SELECT
    cr.person_id,
    cr.person_name AS director_name,
    COUNT(DISTINCT cr.movie_id) AS movie_count,
    ROUND(AVG(CASE WHEN m.revenue > 0 THEN m.revenue END), 0) AS avg_known_revenue,
    ROUND(AVG(CASE WHEN m.vote_count > 0 THEN m.vote_average END), 2) AS avg_rating
FROM crew cr
INNER JOIN movies m ON cr.movie_id = m.movie_id
WHERE cr.job = 'Director'
  AND cr.person_name IS NOT NULL
GROUP BY cr.person_id, cr.person_name
HAVING COUNT(DISTINCT cr.movie_id) > 3
ORDER BY movie_count DESC, cr.person_name ASC;
""",
    },
    "Q6 — Top 10 most frequently used keywords": {
        "id": "Q6",
        "description": "Most common thematic tags across movies grouped by (keyword_id, keyword_name).",
        "sql": """
SELECT
    mk.keyword_id,
    mk.keyword_name,
    COUNT(DISTINCT mk.movie_id) AS movie_count
FROM movie_keywords mk
WHERE mk.keyword_name IS NOT NULL
GROUP BY mk.keyword_id, mk.keyword_name
ORDER BY movie_count DESC, mk.keyword_name ASC
LIMIT 10;
""",
    },
    "Q7 — Above-average budget, below-average revenue": {
        "id": "Q7",
        "description": "Scalar subqueries comparing each film against dataset AVG() on verified positive financials.",
        "sql": """
SELECT
    m.movie_id,
    m.title,
    YEAR(m.release_date) AS release_year,
    m.budget,
    m.revenue,
    (m.revenue - m.budget) AS profit_usd,
    ROUND((m.revenue - m.budget) / m.budget * 100, 1) AS roi_pct,
    m.vote_average
FROM movies m
WHERE m.budget > 0
  AND m.revenue > 0
  AND m.budget > (
      SELECT AVG(budget)
      FROM movies
      WHERE budget > 0 AND revenue > 0
  )
  AND m.revenue < (
      SELECT AVG(revenue)
      FROM movies
      WHERE budget > 0 AND revenue > 0
  )
ORDER BY (m.revenue - m.budget) ASC, m.budget DESC;
""",
    },
    "Q8 — Actors in a specific director's movies": {
        "id": "Q8",
        "description": "Parameterised multi-table JOIN across `cast`, crew, and movies (ONLY_FULL_GROUP_BY safe).",
        "sql": """
SELECT
    t.actor_id,
    t.actor_name,
    COUNT(*) AS collaborations,
    GROUP_CONCAT(
        CONCAT(t.title, ' (', COALESCE(CAST(t.release_year AS CHAR), 'N/A'), ')')
        ORDER BY t.release_date ASC, t.title ASC
        SEPARATOR '; '
    ) AS movies_together
FROM (
    SELECT DISTINCT
        c.person_id AS actor_id,
        c.actor_name,
        m.movie_id,
        m.title,
        m.release_date,
        YEAR(m.release_date) AS release_year
    FROM `cast` c
    INNER JOIN crew cr
        ON c.movie_id = cr.movie_id
       AND cr.job = 'Director'
    INNER JOIN movies m
        ON c.movie_id = m.movie_id
    WHERE cr.person_id = :director_id
      AND c.actor_name IS NOT NULL
) AS t
GROUP BY t.actor_id, t.actor_name
ORDER BY collaborations DESC, t.actor_name ASC;
""",
    },
    "Q9 — Highest-rated genres (min. 20 rated movies)": {
        "id": "Q9",
        "description": "GROUP BY + HAVING COUNT(DISTINCT movie_id) >= 20, excluding unvoted movies (vote_count = 0).",
        "sql": """
SELECT
    g.genre_name,
    COUNT(DISTINCT m.movie_id) AS rated_movie_count,
    ROUND(AVG(m.vote_average), 3) AS avg_rating,
    ROUND(AVG(m.vote_count), 0) AS avg_vote_count
FROM genres g
INNER JOIN movie_genres mg ON g.genre_id = mg.genre_id
INNER JOIN movies m ON mg.movie_id = m.movie_id
WHERE m.vote_count > 0
GROUP BY g.genre_id, g.genre_name
HAVING COUNT(DISTINCT m.movie_id) >= 20
ORDER BY avg_rating DESC;
""",
    },
    "Q10 — Top 10 movies by keyword count": {
        "id": "Q10",
        "description": "Movies with the richest thematic metadata tagged in movie_keywords.",
        "sql": """
SELECT
    m.movie_id,
    m.title,
    YEAR(m.release_date) AS release_year,
    COUNT(DISTINCT mk.keyword_id) AS keyword_count,
    m.vote_count,
    m.popularity,
    LEFT(
        GROUP_CONCAT(DISTINCT mk.keyword_name ORDER BY mk.keyword_name SEPARATOR ', '),
        140
    ) AS sample_keywords
FROM movies m
INNER JOIN movie_keywords mk ON m.movie_id = mk.movie_id
GROUP BY m.movie_id, m.title, m.release_date, m.vote_count, m.popularity
ORDER BY keyword_count DESC, m.vote_count DESC, m.title ASC
LIMIT 10;
""",
    },
}


# ---------------------------------------------------------------------------
# Query Explorer Chart & Dynamic Insight Builders
# ---------------------------------------------------------------------------
def build_query_chart_and_insight(
    qid: str,
    df: pd.DataFrame,
    selected_director_label: str = "",
) -> tuple[Optional[go.Figure], str]:
    """Build a tailored Plotly chart and a live data-backed insight for Q1–Q10."""
    if df.empty:
        return None, "No rows were returned for this query under the current parameters."

    if qid == "Q1":
        yr_counts = (
            df.dropna(subset=["release_year"])
            .groupby("release_year", as_index=False)["title"]
            .count()
            .rename(columns={"title": "movie_count"})
            .sort_values("release_year")
        )
        yr_counts["release_year"] = yr_counts["release_year"].astype(int).astype(str)
        fig = px.bar(
            yr_counts,
            x="release_year",
            y="movie_count",
            text="movie_count",
            color_discrete_sequence=[PRIMARY_COLOR],
            title="Action Movies Released After 2015 — Count by Year",
            labels={"release_year": "Release Year", "movie_count": "Number of Movies"},
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(template="plotly_white", height=420)
        peak_row = yr_counts.loc[yr_counts["movie_count"].idxmax()]
        insight = (
            f"Found **{len(df):,} Action movies** released after 2015 "
            f"(latest release date: **{df['release_date'].max()}**). "
            f"Peak output within this window occurred in **{peak_row['release_year']}** "
            f"with **{int(peak_row['movie_count']):,} titles**. "
            
        )
        return fig, insight

    if qid == "Q2":
        plot_df = df.copy()
        plot_df["revenue_m"] = pd.to_numeric(plot_df["revenue"], errors="coerce") / 1e6
        plot_df["budget_m"] = pd.to_numeric(plot_df["budget"], errors="coerce") / 1e6
        fig = px.bar(
            plot_df,
            x="revenue_m",
            y="title",
            orientation="h",
            hover_data={"genres": True, "release_year": True, "budget_m": ":$,.1f", "revenue_m": ":$,.1f"},
            color_discrete_sequence=[HIGHLIGHT_COLOR],
            title="Top 10 Highest-Grossing Movies (Nominal USD Millions)",
            labels={"revenue_m": "Box-Office Revenue ($M)", "title": ""},
        )
        fig.update_layout(template="plotly_white", yaxis={"categoryorder": "total ascending"}, height=460)
        top_row = df.iloc[0]
        multi_genre_cnt = int(df["genres"].astype(str).str.contains(",").sum())
        insight = (
            f"**{top_row['title']}** leads the dataset at **{format_usd(top_row['revenue'])}**, "
            f"while the #{len(df)} film earns **{format_usd(df.iloc[-1]['revenue'])}**. "
            f"**{multi_genre_cnt} of the top {len(df)}** carry multiple genre tags, which suggests that big movies mixing several genres do very well worldwide."
        )
        return fig, insight

    if qid == "Q3":
        melted = df.melt(
            id_vars=["genre_name", "movie_count", "avg_rev_to_budget_ratio"],
            value_vars=["avg_budget", "avg_revenue"],
            var_name="metric",
            value_name="amount",
        )
        melted["metric"] = melted["metric"].map({"avg_budget": "Avg Budget ($M)", "avg_revenue": "Avg Revenue ($M)"})
        melted["amount_m"] = pd.to_numeric(melted["amount"], errors="coerce") / 1e6
        fig = px.bar(
            melted,
            x="genre_name",
            y="amount_m",
            color="metric",
            barmode="group",
            color_discrete_map={"Avg Budget ($M)": MUTED_COLOR, "Avg Revenue ($M)": PRIMARY_COLOR},
            hover_data={"movie_count": True, "avg_rev_to_budget_ratio": ":.2f"},
            title="Average Budget vs Average Revenue by Genre (Verified Financials Only)",
            labels={"genre_name": "Genre", "amount_m": "Average Amount ($M)", "metric": ""},
        )
        fig.update_layout(template="plotly_white", xaxis_tickangle=-35, height=460)
        top_rev = df.iloc[0]
        best_eff = df.loc[df["movie_count"] >= 10].sort_values("avg_rev_to_budget_ratio", ascending=False)
        eff_text = ""
        if not best_eff.empty:
            r = best_eff.iloc[0]
            eff_text = (
                f" Among genres with ≥ 10 movies, **{r['genre_name']}** shows the highest revenue-to-budget ratio "
                f"(**{r['avg_rev_to_budget_ratio']:.2f}x**)."
            )
        insight = (
            f"**{top_rev['genre_name']}** leads average box-office scale at **{format_usd(top_rev['avg_revenue'])}** "
            f"(avg budget **{format_usd(top_rev['avg_budget'])}**, with movie count {int(top_rev['movie_count']):,})."
            f"{eff_text} When choosing which movies to make, don't just look at how much money they can earn; also consider how much they earn compared with what they cost."
        )
        return fig, insight

    if qid == "Q4":
        plot_df = df.copy()
        fig = px.bar(
            plot_df,
            x="movie_count",
            y="actor_name",
            orientation="h",
            color="avg_movie_rating",
            color_continuous_scale="Tealgrn",
            hover_data={"person_id": True, "total_credits": True, "avg_movie_rating": ":.2f"},
            title="Top 10 Actors by Unique Movie Appearances (Coloured by Avg Rating)",
            labels={"movie_count": "Unique Movies", "actor_name": "", "avg_movie_rating": "Avg Rating"},
        )
        fig.update_layout(template="plotly_white", yaxis={"categoryorder": "total ascending"}, height=460)
        top_actor = df.iloc[0]
        rated_actors = df.dropna(subset=["avg_movie_rating"])
        best_note = ""
        if not rated_actors.empty:
            best_rated = rated_actors.sort_values("avg_movie_rating", ascending=False).iloc[0]
            best_note = (
                f" Within the top {len(df)}, **{best_rated['actor_name']}** holds the highest average movie rating "
                f"(**{fmt_rating(best_rated['avg_movie_rating'])}** across {int(best_rated['movie_count'])} films)."
            )
        insight = (
            f"**{top_actor['actor_name']}** tops the dataset with **{int(top_actor['movie_count'])} unique movies** "
            f"(avg rating **{fmt_rating(top_actor['avg_movie_rating'])}**).{best_note}"
        )
        return fig, insight

    if qid == "Q5":
        plot_df = df.head(20).copy()
        fig = px.bar(
            plot_df,
            x="movie_count",
            y="director_name",
            orientation="h",
            color="avg_rating",
            color_continuous_scale="Blues",
            hover_data={"avg_rating": ":.2f", "avg_known_revenue": ":$,.0f"},
            title=f"Top {len(plot_df)} Directors With > 3 Movies (Total Qualifying: {len(df):,})",
            labels={"movie_count": "Directed Movies", "director_name": "", "avg_rating": "Avg Rating"},
        )
        fig.update_layout(template="plotly_white", yaxis={"categoryorder": "total ascending"}, height=520)
        top_dir = df.iloc[0]
        rated_dirs = df.dropna(subset=["avg_rating"])
        best_note = ""
        if not rated_dirs.empty:
            best_dir = rated_dirs.sort_values("avg_rating", ascending=False).iloc[0]
            best_note = (
                f" Among qualifying directors, **{best_dir['director_name']}** achieves the highest average rating "
                f"(**{fmt_rating(best_dir['avg_rating'])}** across {int(best_dir['movie_count'])} films)."
            )
        insight = (
            f"**{len(df):,} directors** have directed more than 3 movies in this dataset, led by "
            f"**{top_dir['director_name']}** (**{int(top_dir['movie_count'])} films**).{best_note}"
        )
        return fig, insight

    if qid == "Q6":
        fig = px.bar(
            df,
            x="movie_count",
            y="keyword_name",
            orientation="h",
            text="movie_count",
            color_discrete_sequence=[ACCENT_COLOR],
            title="Top 10 Most Frequently Used TMDB Keywords",
            labels={"movie_count": "Number of Movies Tagged", "keyword_name": ""},
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(template="plotly_white", yaxis={"categoryorder": "total ascending"}, height=450)
        top_kw = df.iloc[0]
        runners = df["keyword_name"].iloc[1:3].tolist()
        runner_text = f", followed by {', '.join(f'**{k!r}**' for k in runners)}" if runners else ""
        insight = (
            f"**'{top_kw['keyword_name']}'** is the most common tag (**{int(top_kw['movie_count']):,} movies**)"
            f"{runner_text}. Keywords that appear often help suggest similar movies and show which themes studios use again and again, including stories adapted from books, comics or other sources."
        )
        return fig, insight

    if qid == "Q7":
        plot_df = df.head(15).copy()
        plot_df["shortfall_m"] = pd.to_numeric(plot_df["profit_usd"], errors="coerce") / 1e6
        fig = px.bar(
            plot_df,
            x="shortfall_m",
            y="title",
            orientation="h",
            color_discrete_sequence=[ACCENT_COLOR],
            hover_data={"release_year": True, "budget": ":$,.0f", "revenue": ":$,.0f", "roi_pct": ":.1f"},
            title=f"Top {len(plot_df)} Steepest Theatrical Shortfalls (High Budget, Below-Avg Revenue)",
            labels={"shortfall_m": "Revenue − Budget ($M)", "title": ""},
        )
        fig.update_layout(template="plotly_white", yaxis={"categoryorder": "total descending"}, height=480)
        worst = df.iloc[0]
        total_gap = df["profit_usd"].sum()
        roi_str = f"{float(worst['roi_pct']):.1f}%" if pd.notna(worst["roi_pct"]) else "N/A"
        insight = (
            f"**{len(df):,} movies** spent above the dataset average budget yet earned below the average revenue, "
            f"totalling a combined raw theatrical gap of **{format_usd(total_gap)}** (excluding P&A marketing costs). "
            f"The steepest shortfall is **{worst['title']}** (**{format_usd(worst['profit_usd'])}**, ROI **{roi_str}**)."
        )
        return fig, insight

    if qid == "Q8":
        plot_df = df.head(20).copy()
        fig = px.bar(
            plot_df,
            x="collaborations",
            y="actor_name",
            orientation="h",
            text="collaborations",
            hover_data={"movies_together": True},
            color_discrete_sequence=[HIGHLIGHT_COLOR],
            title=f"Top {len(plot_df)} Collaborators — {selected_director_label}",
            labels={"collaborations": "Movies Together", "actor_name": ""},
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(template="plotly_white", yaxis={"categoryorder": "total ascending"}, height=500)
        repeat_cnt = int((df["collaborations"] > 1).sum())
        top_actor = df.iloc[0]
        insight = (
            f"**{len(df):,} unique actors** appeared in films directed by **{selected_director_label}** in this dataset, "
            f"including **{repeat_cnt:,} repeat collaborators** (2+ films together). "
            f"Most frequent collaborator: **{top_actor['actor_name']}** (**{int(top_actor['collaborations'])} film(s)**: {top_actor['movies_together']})."
        )
        return fig, insight

    if qid == "Q9":
        fig = px.bar(
            df,
            x="avg_rating",
            y="genre_name",
            orientation="h",
            color="rated_movie_count",
            color_continuous_scale="Teal",
            hover_data={"rated_movie_count": True, "avg_vote_count": ":,.0f"},
            title="Average Rating by Genre (Minimum 20 Rated Movies)",
            labels={"avg_rating": "Average Rating (0–10)", "genre_name": "", "rated_movie_count": "Rated Movies"},
        )
        x_low = max(0.0, float(df["avg_rating"].min()) - 0.5)
        x_high = min(10.0, float(df["avg_rating"].max()) + 0.35)
        fig.update_layout(
            template="plotly_white",
            yaxis={"categoryorder": "total ascending"},
            xaxis={"range": [x_low, x_high]},
            height=480,
        )
        top_g = df.iloc[0]
        low_g = df.iloc[-1]
        insight = (
            f"**{top_g['genre_name']}** holds the highest average rating (**{fmt_rating(top_g['avg_rating'], 3)}** across "
            f"**{int(top_g['rated_movie_count']):,} rated movies**), compared with **{low_g['genre_name']}** at the bottom "
            f"(**{fmt_rating(low_g['avg_rating'], 3)}**)."
        )
        return fig, insight

    if qid == "Q10":
        fig = px.bar(
            df,
            x="keyword_count",
            y="title",
            orientation="h",
            text="keyword_count",
            hover_data={"release_year": True, "vote_count": ":,.0f", "sample_keywords": True},
            color_discrete_sequence=[PRIMARY_COLOR],
            title="Top 10 Movies With the Richest Keyword Tagging",
            labels={"keyword_count": "Distinct Keywords", "title": ""},
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(template="plotly_white", yaxis={"categoryorder": "total ascending"}, height=460)
        top_m = df.iloc[0]
        insight = (
            f"**{top_m['title']}** carries the richest metadata profile with **{int(top_m['keyword_count'])} unique keywords** "
            f"(**{int(top_m['vote_count']):,} votes**). Because TMDB users add these keywords themselves, popular movies may get more of them. "
            "Adding more keywords to newer movies that have only a few could help them show up in recommendations."
        )
        return fig, insight

    return None, ""


# ---------------------------------------------------------------------------
# Page 1: Filters
# ---------------------------------------------------------------------------
def render_filters_page(
    movies: pd.DataFrame,
    genres: pd.DataFrame,
    mg_named: pd.DataFrame,
    defaults: dict[str, Any],
) -> None:
    page_heading(ICONS["filters"], "Filters")
    st.caption(
        "Adjust the criteria below — selections are stored in `st.session_state` and persist automatically across the Dashboard."
    )

    nonce = st.session_state["filter_reset_nonce"]
    all_genre_names = sorted(genres["genre_name"].dropna().unique().tolist())
    lang_options = ["All Languages"] + sorted(movies["original_language"].dropna().unique().tolist())

    with st.container(border=True):
        col1, col2 = st.columns([1.4, 1.0])
        with col1:
            sel_genres = st.multiselect(
                "Genres (leave empty for all genres)",
                options=all_genre_names,
                default=[g for g in st.session_state["sel_genres"] if g in all_genre_names],
                key=f"w_genres_{nonce}",
                help="Matches movies carrying at least one selected genre.",
            )
            st.session_state["sel_genres"] = sel_genres

            if defaults["min_year_bound"] < defaults["max_year_bound"]:
                yr_range = st.slider(
                    "Release Year Range",
                    min_value=defaults["min_year_bound"],
                    max_value=defaults["max_year_bound"],
                    value=st.session_state["sel_year_range"],
                    key=f"w_year_{nonce}",
                )
                st.session_state["sel_year_range"] = yr_range
            else:
                st.info(f"Single release year available: {defaults['min_year_bound']}")

        with col2:
            curr_lang = st.session_state["sel_language"]
            lang_idx = lang_options.index(curr_lang) if curr_lang in lang_options else 0
            sel_lang = st.selectbox(
                "Original Language (ISO code)",
                options=lang_options,
                index=lang_idx,
                key=f"w_lang_{nonce}",
            )
            st.session_state["sel_language"] = sel_lang

            min_rating = st.slider(
                "Minimum Rating (vote_average)",
                min_value=0.0,
                max_value=10.0,
                value=float(st.session_state["sel_min_rating"]),
                step=0.1,
                key=f"w_rating_{nonce}",
                help="Ratings above 0 automatically exclude unvoted movies (vote_count = 0).",
            )
            st.session_state["sel_min_rating"] = min_rating

        c_opt1, c_opt2, c_btn = st.columns([1.5, 1.5, 1.0])
        with c_opt1:
            inc_undated = st.checkbox(
                "Include movies with missing release date",
                value=bool(st.session_state["sel_include_undated"]),
                key=f"w_undated_{nonce}",
            )
            st.session_state["sel_include_undated"] = inc_undated
        with c_opt2:
            inc_unrated = st.checkbox(
                "Include unvoted movies (when min rating = 0)",
                value=bool(st.session_state["sel_include_unrated"]),
                key=f"w_unrated_{nonce}",
                disabled=(min_rating > 0.0),
            )
            st.session_state["sel_include_unrated"] = inc_unrated
        with c_btn:
            st.button(
                "Reset All Filters",
                on_click=reset_filters,
                args=(defaults,),
                use_container_width=True,
            )

    filtered = apply_filters(movies, mg_named)
    total_cnt = len(movies)
    match_cnt = len(filtered)
    pct_share = (match_cnt / total_cnt * 100) if total_cnt else 0.0

    # Live matching count summary
    st.subheader("Summary")
    m1, m2, m3 = st.columns(3)
    m1.metric("Matching Movies", f"{match_cnt:,}")
    m2.metric("Catalogue Share", f"{pct_share:.1f}%")
    active_genres = mg_named.loc[mg_named["movie_id"].isin(filtered["movie_id"]), "genre_name"].nunique()
    m3.metric("Genres in Selection", f"{active_genres:,}")

    if match_cnt == 0:
        st.warning("No movies match your current filters. Widen the year range, lower the minimum rating, or clear a filter.")
        return

    st.caption("Preview of matching movies (sorted by box-office revenue descending, top 50 shown):")
    preview_cols = [
        "title", "release_year", "primary_genre", "original_language",
        "budget", "revenue", "vote_average", "vote_count", "popularity",
    ]
    preview_df = filtered.sort_values("revenue", ascending=False)[preview_cols].head(50).copy()
    preview_df["release_year"] = safe_str_year(preview_df["release_year"])
    show_table(preview_df)


# ---------------------------------------------------------------------------
# Page 2: Dashboard
# ---------------------------------------------------------------------------
def render_dashboard_page(
    movies: pd.DataFrame,
    mg_named: pd.DataFrame,
    cast_links: pd.DataFrame,
    pg_source: str,
) -> None:
    page_heading(ICONS["dashboard"], "Movie Analytics Dashboard")

    filtered = apply_filters(movies, mg_named)
    if filtered.empty:
        st.warning("No movies match your active filters. Visit the **Filters** page to widen your selection.")
        return

    filtered_ids = filtered["movie_id"].unique()
    mg_filt = mg_named.loc[mg_named["movie_id"].isin(filtered_ids)].copy()
    actor_cnt = int(cast_links.loc[cast_links["movie_id"].isin(filtered_ids), "person_id"].nunique())
    genre_cnt = int(mg_filt["genre_id"].nunique())

    rated_filt = filtered.loc[filtered["vote_count"] > 0]
    avg_rating = float(rated_filt["vote_average"].mean()) if not rated_filt.empty else None

    # Active filter badge
    sel_genres = st.session_state["sel_genres"]
    yr_lo, yr_hi = st.session_state["sel_year_range"]
    st.caption(
        f"Active slice: **Genres:** {', '.join(sel_genres) if sel_genres else 'All'} | "
        f"**Years:** {yr_lo}–{yr_hi} | "
        f"**Min Rating:** {st.session_state['sel_min_rating']:.1f} | "
        f"**Language:** {st.session_state['sel_language']}"
    )

    # 4 Required KPI Cards
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Movies", f"{len(filtered):,}")
    k2.metric("Genres Represented", f"{genre_cnt:,}")
    k3.metric("Total Actors", f"{actor_cnt:,}")
    k4.metric(
        "Average Rating",
        f"{avg_rating:.2f} / 10" if avg_rating is not None else "N/A",
    
    )

    st.markdown("---")

    # Row 1: Top 10 Revenue Bar Chart & Genre Distribution
    col_left, col_right = st.columns([1.15, 1.0])

    with col_left:
        st.subheader("Top 10 Movies by Revenue")
        rev_df = filtered.loc[filtered["revenue"] > 0].sort_values("revenue", ascending=False).head(10).copy()
        if rev_df.empty:
            st.info("No movies in the current selection have reported box-office revenue (> $0).")
        else:
            rev_df["revenue_m"] = rev_df["revenue"] / 1e6
            rev_df["budget_m"] = rev_df["budget"] / 1e6
            rev_df["year_lbl"] = safe_str_year(rev_df["release_year"])
            fig_rev = px.bar(
                rev_df,
                x="revenue_m",
                y="title",
                orientation="h",
                color_discrete_sequence=[HIGHLIGHT_COLOR],
                hover_data={"year_lbl": True, "primary_genre": True, "budget_m": ":$,.1f", "revenue_m": ":$,.1f"},
                labels={"revenue_m": "Revenue (USD Millions)", "title": "", "year_lbl": "Year"},
            )
            fig_rev.update_layout(
                template="plotly_white",
                yaxis={"categoryorder": "total ascending"},
                height=420,
                margin={"t": 20, "b": 40},
            )
            st.plotly_chart(fig_rev, use_container_width=True)

    with col_right:
        h_col, r_col = st.columns([1.3, 1.0])
        with h_col:
            st.subheader("Genre Distribution")
        with r_col:
            chart_mode = st.radio(
                "View",
                options=["Bar", "Donut"],
                horizontal=True,
                label_visibility="collapsed",
                key="dash_genre_chart_mode",
            )

        if mg_filt.empty:
            st.info("No genre links exist for the filtered selection.")
        else:
            g_counts = (
                mg_filt.groupby("genre_name")["movie_id"]
                .nunique()
                .reset_index(name="movie_count")
                .sort_values("movie_count", ascending=False)
            )
            if chart_mode == "Bar":
                fig_g = px.bar(
                    g_counts,
                    x="movie_count",
                    y="genre_name",
                    orientation="h",
                    color_discrete_sequence=[PRIMARY_COLOR],
                    labels={"movie_count": "Unique Movies", "genre_name": ""},
                )
                fig_g.update_layout(
                    template="plotly_white",
                    yaxis={"categoryorder": "total ascending"},
                    height=420,
                    margin={"t": 20, "b": 40},
                )
            else:
                # Group tail genres into 'Other' so donut slices stay legible
                if len(g_counts) > 9:
                    top_g = g_counts.head(8).copy()
                    other_sum = int(g_counts.iloc[8:]["movie_count"].sum())
                    g_donut = pd.concat(
                        [top_g, pd.DataFrame([{"genre_name": "Other Genres", "movie_count": other_sum}])],
                        ignore_index=True,
                    )
                else:
                    g_donut = g_counts
                fig_g = px.pie(
                    g_donut,
                    names="genre_name",
                    values="movie_count",
                    hole=0.45,
                    color_discrete_sequence=px.colors.qualitative.Set2,
                )
                fig_g.update_traces(textposition="inside", textinfo="percent+label")
                fig_g.update_layout(height=420, margin={"t": 20, "b": 20}, showlegend=False)

            st.plotly_chart(fig_g, use_container_width=True)

    # Row 2: Budget vs Revenue Scatter Plot
    st.subheader("Budget vs Revenue")
    fin_filt = filtered.loc[(filtered["budget"] > 0) & (filtered["revenue"] > 0)].copy()
    excluded_fin = len(filtered) - len(fin_filt)

    if fin_filt.empty:
        st.info("No movies in the current selection have both verified budget > $0 and revenue > $0.")
    else:
        fin_filt["budget_m"] = fin_filt["budget"] / 1e6
        fin_filt["revenue_m"] = fin_filt["revenue"] / 1e6
        fin_filt["roi_multiple"] = fin_filt["revenue"] / fin_filt["budget"]
        fin_filt["year_lbl"] = safe_str_year(fin_filt["release_year"])

        top6_pg = fin_filt["primary_genre"].value_counts().head(6).index.tolist()
        fin_filt["genre_group"] = np.where(fin_filt["primary_genre"].isin(top6_pg), fin_filt["primary_genre"], "Other")

        fig_scat = px.scatter(
            fin_filt,
            x="budget_m",
            y="revenue_m",
            color="genre_group",
            category_orders={"genre_group": top6_pg + ["Other"]},
            hover_name="title",
            hover_data={
                "year_lbl": True,
                "primary_genre": True,
                "budget_m": ":$,.1f",
                "revenue_m": ":$,.1f",
                "roi_multiple": ":.2f",
            },
            opacity=0.72,
            color_discrete_sequence=px.colors.qualitative.Set2,
            labels={
                "budget_m": "Production Budget ($M)",
                "revenue_m": "Box-Office Revenue ($M)",
                "genre_group": "Primary Genre",
                "year_lbl": "Year",
            },
            height=480,
        )

        # 1x break-even line + OLS trend line (guarded for small / constant subsets)
        max_b = float(fin_filt["budget_m"].max())
        min_b = float(fin_filt["budget_m"].min())
        x_line = np.linspace(min_b, max_b, 80) if max_b > min_b else np.array([min_b])
        fig_scat.add_trace(
            go.Scatter(
                x=x_line,
                y=x_line,
                mode="lines",
                name="1× Break-Even",
                line={"color": MUTED_COLOR, "width": 1.6, "dash": "dash"},
            )
        )
        if len(fin_filt) >= 2 and fin_filt["budget_m"].nunique() >= 2:
            slope, intercept = np.polyfit(fin_filt["budget_m"], fin_filt["revenue_m"], 1)
            fig_scat.add_trace(
                go.Scatter(
                    x=x_line,
                    y=slope * x_line + intercept,
                    mode="lines",
                    name=f"OLS Trend ({slope:.2f}x)",
                    line={"color": ACCENT_COLOR, "width": 2.2},
                )
            )

        fig_scat.update_layout(
            template="plotly_white",
            legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "center", "x": 0.5},
            margin={"t": 55},
        )
        st.plotly_chart(fig_scat, use_container_width=True)
        st.markdown(
            f"<p class='small-note'>Showing <b>{len(fin_filt):,}</b> movie(s) with verified budget & revenue "
            f"(<b>{excluded_fin:,}</b> unknown/zero row(s) excluded). Primary genre follows {pg_source}.</p>",
            unsafe_allow_html=True,
        )

    # Dynamic Text Insight Summarising the Filtered View
    st.subheader("Filtered View Insight")
    insight_parts: list[str] = []

    if not mg_filt.empty:
        g_rev_join = mg_filt.merge(
            filtered[["movie_id", "revenue", "budget", "vote_average", "vote_count"]],
            on="movie_id",
        )
        rev_by_genre = (
            g_rev_join.loc[g_rev_join["revenue"] > 0]
            .groupby("genre_name", as_index=False)
            .agg(total_rev=("revenue", "sum"), avg_rev=("revenue", "mean"), n=("movie_id", "nunique"))
            .sort_values("total_rev", ascending=False)
        )
        if not rev_by_genre.empty:
            top_g = rev_by_genre.iloc[0]
            insight_parts.append(
                f"The **highest-grossing genre** in this selection is **{top_g['genre_name']}** "
                f"(total **{format_usd(top_g['total_rev'])}**, avg **{format_usd(top_g['avg_rev'])}** across {int(top_g['n']):,} revenue-reporting movies)."
            )

        g_rated = g_rev_join.loc[g_rev_join["vote_count"] > 0]
        if not g_rated.empty:
            g_rate_stats = (
                g_rated.groupby("genre_name", as_index=False)
                .agg(avg_r=("vote_average", "mean"), n=("movie_id", "nunique"))
            )
            min_n = 5 if (g_rate_stats["n"] >= 5).any() else 1
            best_rated_g = g_rate_stats.loc[g_rate_stats["n"] >= min_n].sort_values("avg_r", ascending=False).iloc[0]
            insight_parts.append(
                f"The **highest-rated genre** is **{best_rated_g['genre_name']}** "
                f"(**{best_rated_g['avg_r']:.2f} / 10** across {int(best_rated_g['n']):,} rated movies)."
            )

    if not fin_filt.empty:
        profitable_pct = float((fin_filt["revenue"] > fin_filt["budget"]).mean() * 100)
        med_budget = float(fin_filt["budget"].median())
        med_rev = float(fin_filt["revenue"].median())
        top_movie = filtered.loc[filtered["revenue"].idxmax()]
        insight_parts.append(
            f"Top earner is **{top_movie['title']}** (**{format_usd(top_movie['revenue'])}**). "
            f"Among **{len(fin_filt):,}** financially verified films, **{profitable_pct:.1f}%** grossed above production budget "
            f"(median budget **{format_usd(med_budget)}**, median revenue **{format_usd(med_rev)}**)."
        )
    else:
        insight_parts.append("Financial comparisons are unavailable because no movies in this slice report both budget and revenue > $0.")

    st.info(" ".join(insight_parts))


# ---------------------------------------------------------------------------
# Page 3: Query Explorer
# ---------------------------------------------------------------------------
def render_query_explorer_page(db_cfg: dict[str, Any], directors: pd.DataFrame) -> None:
    page_heading(ICONS["query_explorer"], "SQL Query Explorer")
    st.caption(
        "Execute all 10 analytical SQL queries live against MySQL (`tmdb_movies`), inspect the result table and chart, and review the generated business insight."
    )

    query_labels = list(SAVED_QUERIES.keys())
    selected_label = st.selectbox("Select a saved SQL query", options=query_labels, key="qe_selected_query")
    meta = SAVED_QUERIES[selected_label]
    qid = meta["id"]
    st.markdown(f"**Focus:** {meta['description']}")

    params: Optional[dict[str, Any]] = None
    selected_dir_name = ""

    # Parameter picker exclusively for Q8
    if qid == "Q8":
        if directors.empty:
            st.warning("No directors found in the `crew` table.")
            return
        dir_options = [
            f"{row['director_name']} ({int(row['movie_count'])} movies)"
            for _, row in directors.iterrows()
        ]
        default_idx = 0
        for idx, row in directors.reset_index(drop=True).iterrows():
            if str(row["director_name"]).strip().lower() == "christopher nolan":
                default_idx = idx
                break
        chosen_dir_label = st.selectbox(
            "Choose a Director",
            options=dir_options,
            index=default_idx,
            key="qe_q8_director",
        )
        chosen_pos = dir_options.index(chosen_dir_label)
        chosen_row = directors.iloc[chosen_pos]
        params = {"director_id": int(chosen_row["person_id"])}
        selected_dir_name = str(chosen_row["director_name"])

    with st.expander("View SQL Query"):
        st.code(meta["sql"].strip(), language="sql")
        if qid == "Q8" and params:
            st.caption(f"Bound parameter: `:director_id = {params['director_id']}` ({selected_dir_name})")

    try:
        df = run_sql_query(
            db_cfg["host"],
            db_cfg["port"],
            db_cfg["user"],
            db_cfg["password"],
            db_cfg["database"],
            meta["sql"],
            params=params,
        )
    except Exception as exc:
        st.error(f"Query {qid} failed against MySQL: {exc}")
        return

    top_bar_l, top_bar_r = st.columns([3, 1])
    with top_bar_l:
        st.markdown(f"**Rows returned:** `{len(df):,}`")
    with top_bar_r:
        csv_bytes = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download CSV",
            data=csv_bytes,
            file_name=f"{qid.lower()}_results.csv",
            mime="text/csv",
            use_container_width=True,
        )

    # 1. Results table
    st.subheader("Query Results")
    show_table(df)

    # 2. Visual chart
    fig, insight = build_query_chart_and_insight(qid, df, selected_director_label=selected_dir_name)
    if fig is not None:
        st.subheader("Visual Breakdown")
        st.plotly_chart(fig, use_container_width=True)

    # 3. Insight box below
    st.subheader("Key Insight")
    st.info(insight)


# ---------------------------------------------------------------------------
# Main Application Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    db_cfg = resolve_db_config()
    if db_cfg is None:
        render_login_screen()
        return

    engine = get_engine(
        db_cfg["host"],
        db_cfg["port"],
        db_cfg["user"],
        db_cfg["password"],
        db_cfg["database"],
    )
    ok, err = test_connection(engine)
    if not ok:
        if "db_password" in st.session_state:
            del st.session_state["db_password"]
        render_login_screen(error_msg=err)
        return

    data = load_base_data(
        db_cfg["host"],
        db_cfg["port"],
        db_cfg["user"],
        db_cfg["password"],
        db_cfg["database"],
    )
    movies = data["movies"]
    genres = data["genres"]
    mg_named = data["movie_genres"]
    cast_links = data["cast_links"]
    directors = data["directors"]
    pg_source = data["primary_genre_source"]

    defaults = init_filter_state(movies)

    # Sidebar Navigation + Persistent Active-Slice Status
    st.sidebar.title("Insights")
    st.sidebar.caption("Global Movie Industry Analytics (TMDB)")

    page = st.sidebar.radio(
        "Navigate",
        options=["1. Filters", "2. Dashboard", "3. Query Explorer"],
        index=1,
        key="nav_page",
    )

    filtered_preview = apply_filters(movies, mg_named)
    st.sidebar.markdown("---")
    st.sidebar.metric("Active Movies", f"{len(filtered_preview):,} / {len(movies):,}")
    sel_g = st.session_state["sel_genres"]
    st.sidebar.caption(f"**Genres:** {len(sel_g)} selected" if sel_g else "**Genres:** All")
    yr_lo, yr_hi = st.session_state["sel_year_range"]
    st.sidebar.caption(f"**Years:** {yr_lo}–{yr_hi} | **Min Rating:** {st.session_state['sel_min_rating']:.1f}")
    st.sidebar.caption(f"**DB:** `{db_cfg['database']}` on `{db_cfg['host']}`")

    if st.sidebar.button("Refresh Cache", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    if page == "1. Filters":
        render_filters_page(movies, genres, mg_named, defaults)
    elif page == "2. Dashboard":
        render_dashboard_page(movies, mg_named, cast_links, pg_source)
    else:
        render_query_explorer_page(db_cfg, directors)


if __name__ == "__main__":
    main()