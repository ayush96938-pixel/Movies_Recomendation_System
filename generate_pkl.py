"""
generate_pkl.py
Fetches popular movies from TMDB API, builds a content-based similarity
matrix using sklearn, and saves movie_list.pkl + similarity.pkl.
Run once: python generate_pkl.py
"""
import pickle, requests, time, ast
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

API_KEY = "8265bd1679663a7ea12ac168da84d2e8"
BASE    = "https://api.themoviedb.org/3"
PAGES   = 25           # 20 movies/page → 500 movies total

def get_genres_map():
    r = requests.get(f"{BASE}/genre/movie/list?api_key={API_KEY}&language=en-US", timeout=10)
    return {g["id"]: g["name"] for g in r.json()["genres"]}

def fetch_popular_movies(genre_map):
    movies = []
    for page in range(1, PAGES + 1):
        url = f"{BASE}/movie/popular?api_key={API_KEY}&language=en-US&page={page}"
        r = requests.get(url, timeout=10)
        if r.status_code != 200:
            break
        for m in r.json().get("results", []):
            genres_str = " ".join(
                g.replace(" ", "") for g in
                [genre_map.get(gid, "") for gid in m.get("genre_ids", [])]
            )
            overview = (m.get("overview") or "").replace("\n", " ")
            tag = f"{m.get('title','')} {genres_str} {overview}"
            movies.append({
                "movie_id": m["id"],
                "title":    m["title"],
                "tag":      tag.lower()
            })
        print(f"  Page {page}/{PAGES} — {len(movies)} movies so far")
        time.sleep(0.05)   # be polite to TMDB API
    return movies

def build_similarity(df):
    cv = CountVectorizer(max_features=5000, stop_words="english")
    vectors = cv.fit_transform(df["tag"]).toarray()
    sim = cosine_similarity(vectors)
    return sim

def main():
    print("Fetching genre map...")
    genre_map = get_genres_map()

    print("Fetching popular movies from TMDB API...")
    movies = fetch_popular_movies(genre_map)
    df = pd.DataFrame(movies).drop_duplicates(subset="movie_id").reset_index(drop=True)
    print(f"Total movies: {len(df)}")

    # Keep only the columns app.py needs
    movie_list = df[["movie_id", "title"]].copy()

    print("Computing cosine similarity matrix...")
    similarity = build_similarity(df)
    print(f"Similarity matrix shape: {similarity.shape}")

    print("Saving movie_list.pkl ...")
    with open("movie_list.pkl", "wb") as f:
        pickle.dump(movie_list, f)

    print("Saving similarity.pkl ...")
    with open("similarity.pkl", "wb") as f:
        pickle.dump(similarity, f)

    ml_mb  = __import__("os").path.getsize("movie_list.pkl") / 1e6
    sim_mb = __import__("os").path.getsize("similarity.pkl") / 1e6
    print(f"\nDone!  movie_list.pkl={ml_mb:.2f} MB   similarity.pkl={sim_mb:.2f} MB")

if __name__ == "__main__":
    main()
