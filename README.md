# 🎬 Movie Recommender System

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://moviesrecomendationsystem-ddg9df7bgxuqriqxubsdqg.streamlit.app)

An AI-powered Movie Recommender System built with **Streamlit**, **scikit-learn**, and **Sentence Transformers**. Get 5 personalized movie recommendations instantly based on your selection!

## 🚀 Live Demo

👉 **[Open the App](https://moviesrecomendationsystem-ddg9df7bgxuqriqxubsdqg.streamlit.app)** 🎬 Live!

## ✨ Features

- 🎯 Select any movie and get **5 personalized recommendations**
- 🖼️ **Movie posters** fetched live from TMDb API
- ⚡ **Fast results** using cosine similarity & sentence embeddings
- 🎨 **Beautiful, modern UI** with responsive design
- 🔄 **Parallel poster fetching** for speed
- 💾 **Smart caching** for efficient data loading

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| [Streamlit](https://streamlit.io) | Web App Framework |
| [Pandas](https://pandas.pydata.org) | Data Processing |
| [Scikit-learn](https://scikit-learn.org) | Cosine Similarity |
| [Sentence Transformers](https://www.sbert.net) | Movie Embeddings |
| [TMDb API](https://www.themoviedb.org/documentation/api) | Movie Posters |

## 🤖 How It Works

1. Movie metadata is preprocessed and vectorized using **Sentence Transformers**
2. **Cosine similarity** is computed between movie tag vectors
3. The top **5 most similar movies** are displayed with their posters

```
User selects a movie
        ↓
Fetch movie's embedding vector
        ↓
Compute cosine similarity with all movies
        ↓
Return top 5 similar movies + posters
```

## 🏃 Run Locally

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/Movies_Recomendation_System.git
cd Movies_Recomendation_System

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
streamlit run app.py
```

> **Note:** Ensure `movie_list.pkl` and `similarity.pkl` are in the same directory as `app.py`. You can generate them by running `recomendation_system.ipynb`.

## 📁 Project Structure

```
Movies_Recomendation_System/
├── app.py                      # Main Streamlit application
├── recomendation_system.ipynb  # Data preprocessing & model notebook
├── requirements.txt            # Python dependencies
├── .streamlit/
│   └── config.toml             # Streamlit configuration
├── movie_list.pkl              # Preprocessed movie data
├── similarity.pkl              # Precomputed similarity matrix
└── README.md
```

## 🌐 Deploy on Streamlit Cloud (Free)

1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Click **New app** → select your repo → set `app.py` as main file
4. Click **Deploy!** — your app gets a free `*.streamlit.app` URL 🎉

## 🙏 Credits

- Movie data from [The Movie Database (TMDb)](https://www.themoviedb.org/)
- Original model logic inspired by content-based filtering techniques

---
<p align="center">Made with ❤️ using Streamlit</p>
