# 📚 Personalized Book Recommendations with K-Nearest Neighbors

A comprehensive Python project demonstrating how to build a personalized book recommendation system using the Surprise Library and KNN algorithm for collaborative filtering.

## 🎯 Project Overview

This project implements a collaborative filtering recommendation system using various K-Nearest Neighbors (KNN) algorithms provided by the Surprise Library. It predicts user ratings for unseen books and provides personalized recommendations based on similar users' preferences.

## 📂 Project Structure

```
book-recommendations-knn/
├── book_recommender.py      # Main BookRecommender class
├── example_usage.py         # Example demonstrating the system
├── requirements.txt         # Python dependencies
├── data/
│   ├── books.csv           # Book metadata (20 books)
│   └── ratings.csv         # User ratings (~75 ratings from 15 users)
└── README.md               # This file
```

## 🔧 Installation

1. **Create a virtual environment:**
   ```bash
   python -m venv venv
   ```

2. **Activate the virtual environment:**
   - **Windows:**
     ```bash
     venv\Scripts\activate
     ```
   - **macOS/Linux:**
     ```bash
     source venv/bin/activate
     ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## 📖 Quick Start

Run the example script to see the recommendation system in action:

```bash
python example_usage.py
```

Or use the command-line interface for quick recommendations:

```bash
# User-based recommendations for user 1 (default)
python book_recommender_simple.py --user_id 1

# Item-based recommendations with custom parameters
python book_recommender_simple.py --user_id 5 --n 10 --k 5 --item_based --min_periods 1

# Evaluate performance with RMSE and MAE
python book_recommender_simple.py --evaluate --user_based

# Show help
python book_recommender_simple.py --help
```

This will:
1. Load books and ratings data
2. Prepare the dataset for training
3. Train the KNN model
4. Perform cross-validation
5. Display user rating histories
6. Generate personalized recommendations for sample users
7. Compare different KNN algorithms

## 🎓 Key Concepts

### Collaborative Filtering
Finds patterns in user ratings to recommend items. If two users rated books similarly, they likely have similar tastes.

### K-Nearest Neighbors (KNN)
For a target user, KNN finds k users with similar rating patterns and uses their ratings to predict ratings for unseen books.

### Similarity Measures
- **Cosine Similarity:** Measures the angle between user rating vectors
- **Pearson Correlation:** Measures linear correlation between user ratings
- **Mean Squared Difference (MSD):** Measures squared differences between ratings

## 🤖 Available KNN Algorithms

The system implements four KNN variants from Surprise:

1. **KNNBasic**
   - Basic KNN approach using similarity-weighted average
   - Simplest and fastest

2. **KNNWithMeans**
   - Accounts for mean rating differences between users
   - Typically more accurate than KNNBasic

3. **KNNWithZScore**
   - Normalizes ratings using z-scores
   - Handles varying rating scales well

4. **KNNBaseline**
   - Uses bias estimation before neighborhood search
   - Usually most accurate but slower

## 📊 BookRecommender Class

### Initialization
```python
from book_recommender import BookRecommender

recommender = BookRecommender(
    books_path='data/books.csv',
    ratings_path='data/ratings.csv',
    algorithm='KNNBasic',  # or 'KNNWithMeans', 'KNNWithZScore', 'KNNBaseline'
    k=5  # Number of nearest neighbors
)
```

### Key Methods

- **`prepare_dataset()`** - Prepares data for training (80/20 train/test split)
- **`train()`** - Trains the KNN model
- **`cross_validate(cv=5)`** - Performs k-fold cross-validation with RMSE and MAE metrics
- **`predict_rating(user_id, book_id)`** - Predicts a rating for a user-book pair
- **`get_recommendations(user_id, n_recommendations=5)`** - Get top N recommendations
- **`print_recommendations(user_id, n_recommendations=5)`** - Print formatted recommendations
- **`print_user_history(user_id)`** - Show user's rating history
- **`compare_algorithms(...)`** - Compare performance of different KNN algorithms

## �️ Command-Line Interface (CLI)

The `book_recommender_simple.py` script includes a CLI for easy usage:

```bash
python book_recommender_simple.py --user_id 1 --n 5 --k 3 --user_based
```

### CLI Options

- `--user_id` (required): User ID to get recommendations for
- `--n`: Number of recommendations (default: 5)
- `--k`: Number of nearest neighbors (default: 3)
- `--user_based`: Use user-based KNN (default)
- `--item_based`: Use item-based KNN
- `--min_periods`: Minimum overlapping ratings for similarity (default: 2)
- `--books_path`: Path to books.csv (default: data/books.csv)
- `--ratings_path`: Path to ratings.csv (default: data/ratings.csv)
- `--evaluate`: Run evaluation with RMSE and MAE metrics
- `--test_size`: Test size for evaluation (default: 0.2)

### Examples

```bash
# Basic user-based recommendations
python book_recommender_simple.py --user_id 1

# Item-based with more neighbors
python book_recommender_simple.py --user_id 5 --n 10 --k 5 --item_based

# Evaluate user-based model performance
python book_recommender_simple.py --evaluate --user_based

# Evaluate item-based with custom test size
python book_recommender_simple.py --evaluate --item_based --test_size 0.3

# Custom data paths
python book_recommender_simple.py --user_id 3 --books_path /path/to/books.csv --ratings_path /path/to/ratings.csv
```

## �📈 Understanding the Output

### Cross-Validation Metrics

- **RMSE (Root Mean Squared Error)** - Lower is better. Heavily penalizes large errors.
- **MAE (Mean Absolute Error)** - Lower is better. Average absolute prediction error.

### Recommendations Format

For each book recommendation, you'll see:
- Book title and author
- Genre and publication year
- Predicted rating (1-5 scale)

## 🔍 How the Recommendation Process Works

1. **Find Neighbors** - For the target user, find k users with most similar rating patterns
2. **Calculate Similarity** - Use cosine similarity or Pearson correlation
3. **Predict Rating** - Weighted average of neighbors' ratings for the target book
4. **Rank Books** - Sort unrated books by predicted ratings
5. **Recommend** - Return top N books

## � Evaluation Metrics

The system includes evaluation capabilities using train-test split:

- **RMSE**: Root Mean Squared Error - measures prediction accuracy
- **MAE**: Mean Absolute Error - average prediction error
- **Lower values = better performance**

Example evaluation output:
```
📊 Evaluation Results (test_size=0.2):
--------------------------------------------------
RMSE: 0.7071
MAE:  0.5000
Predictions made: 4
```

## �💡 Example Usage

```python
from book_recommender import BookRecommender

# Initialize
recommender = BookRecommender('data/books.csv', 'data/ratings.csv', 'KNNWithMeans', k=5)

# Train
recommender.prepare_dataset()
recommender.train()

# Get recommendations for User 1
recommendations = recommender.get_recommendations(user_id=1, n_recommendations=5)

# Or print formatted recommendations
recommender.print_recommendations(user_id=1, n_recommendations=5)

# Cross-validate with 5-fold validation
results = recommender.cross_validate(cv=5)

# Compare algorithms
recommender.compare_algorithms()
```

## 📊 Dataset Information

### books.csv
- 20 books across multiple genres
- Includes: book_id, title, author, genre, year

### ratings.csv
- ~75 user ratings
- 15 users rating various books
- Rating scale: 1-5 stars

## 🧪 Experimentation Ideas

1. **Adjust k value** - Test how different k values affect recommendation quality
2. **Change similarity metric** - Compare cosine vs Pearson vs MSD
3. **Scale up data** - Use real datasets like MovieLens for books
4. **Item-based filtering** - Switch `user_based=False` for item-based recommendations
5. **Hyperparameter tuning** - Use GridSearchCV to find optimal parameters

## 📚 References

- [Surprise Library Documentation](https://surprise.readthedocs.io/)
- [Collaborative Filtering Algorithms](https://en.wikipedia.org/wiki/Collaborative_filtering)
- [K-Nearest Neighbors](https://en.wikipedia.org/wiki/K-nearest_neighbors_algorithm)

## 🎉 Next Steps

- Try with your own book rating data
- Experiment with different algorithms
- Combine with content-based filtering for hybrid recommendations
- Deploy as a web service

---

**Created:** 2024 | **License:** MIT
