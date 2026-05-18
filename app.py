from flask import Flask, render_template, request
import pandas as pd
import random

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# Load the datasets
movies = pd.read_csv("data/movies.csv")
ratings = pd.read_csv("data/ratings.csv")
tags = pd.read_csv("data/tags.csv")

# Process tags
tags = tags.groupby("movieId")["tag"].apply(lambda x:"".join(x.astype(str))).reset_index()

# Marge data
movies_data = movies.merge(tags, on="movieId", how="left")

movies_data["tag"] = movies_data["tag"].fillna("")

#Exact year
movies_data["year"] = movies_data["title"].str.extract(r'\((\d{4})\)')
movies_data["year"] = movies_data["year"].fillna("Unknown")

# Features
movies_data["features"] = (
    movies_data["genres"] +""+
    movies_data["tag"] +""+
    movies_data["year"]
)

# Ratings
avg_ratings = ratings.groupby("movieId")["rating"].mean().reset_index()
avg_ratings.columns = ["movieId", "avg_rating"]
movies_data = movies_data.merge(avg_ratings, on="movieId", how="left")
movies_data["avg_rating"] = movies_data["avg_rating"].fillna(0)

# TF-IDF Vectorization
tfidf = TfidfVectorizer(stop_words="english")

tfidf_matrix = tfidf.fit_transform(movies_data["features"])

cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

#indices
indices = pd.Series(movies_data.index, index=movies_data["title"]).drop_duplicates()

# Recommendation function
def recommend_movies(movie_title, number_of_movies=10):

    movie_title = movie_title.lower()

    matched_movies = [
        title for title in movies_data["title"]
        if movie_title in title.lower()
    ]

    if not matched_movies:
        return []

    movie_name = matched_movies[0]

    movie_index = indices[movie_name]

    similarity_scores = list(enumerate(cosine_sim[movie_index]))

    similarity_scores = sorted(
        similarity_scores,
        key=lambda x: x[1],
        reverse=True
    )

    similarity_scores = similarity_scores[1:50]

    movie_indices = [i[0] for i in similarity_scores]

    recommended_movies = movies_data.iloc[movie_indices][
        ["title", "genres", "year", "avg_rating"]
    ]

    recommended_movies = recommended_movies.sort_values(
        by="avg_rating",
        ascending=False
    )

    movies_list = recommended_movies.head(number_of_movies).to_dict("records")
 
    sample_posters = [
    "https://images.unsplash.com/photo-1489599849927-2ee91cede3ba",
    "https://images.unsplash.com/photo-1517604931442-7e0c8ed2963c",
    "https://images.unsplash.com/photo-1524985069026-dd778a71c7b4",
    "https://images.unsplash.com/photo-1536440136628-849c177e76a1"
   ]

    for movie in movies_list:
       movie["poster"] = random.choice(sample_posters)

    return movies_list

@app.route("/", methods=["GET", "POST"])
def home():
    recommendations = []
    error = ""
    genres = sorted(set("|".join(movies_data["genres"]).split("|")))
    top_movies = movies_data.sort_values(
        by="avg_rating",
        ascending=False
    ).head(6).to_dict("records")
    if request.method == "POST":
        movie_name = request.form["movie"]
        selected_genre = request.form.get("genre")
        min_rating = float(request.form.get("min_rating", 0))

        recommendations = recommend_movies(movie_name)

        if selected_genre and selected_genre != "All":
            recommendations = [
                movie for movie in recommendations
                if selected_genre in movie["genres"]
            ]

        recommendations = [
            movie for movie in recommendations
            if movie["avg_rating"] >= min_rating
        ]

        if not recommendations:
            error = "No matching movies found. Try another movie name or filter."
    return render_template(
        "index.html",
        recommendations=recommendations,
        genres=genres,
        error=error,
        top_movies=top_movies
    )


if __name__ == "__main__":
    app.run(debug=True)