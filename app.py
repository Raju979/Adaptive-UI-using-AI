from flask import Flask, render_template, request
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

movies = pd.read_csv("movies.csv")

tfidf = TfidfVectorizer(stop_words='english')

tfidf_matrix = tfidf.fit_transform(
    movies["genre"] + " " + movies["description"]
)

similarity = cosine_similarity(tfidf_matrix)


@app.route('/')
def home():
    return render_template(
        'index.html',
        movies=movies['title'].tolist(),
        recommendations=None
    )


@app.route('/recommend', methods=['POST'])
def recommend():

    selected_movie = request.form['movie']

    idx = movies[movies['title'] == selected_movie].index[0]

    scores = list(enumerate(similarity[idx]))

    scores = sorted(
        scores,
        key=lambda x: x[1],
        reverse=True
    )

    recommendations = []

    for i in scores[1:6]:
        recommendations.append(
            movies.iloc[i[0]]['title']
        )

    return render_template(
        'index.html',
        movies=movies['title'].tolist(),
        recommendations=recommendations,
        selected=selected_movie
    )


if __name__ == '__main__':
    app.run(debug=True)