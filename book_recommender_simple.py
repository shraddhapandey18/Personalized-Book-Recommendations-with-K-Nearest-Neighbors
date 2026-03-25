"""
Simple Book Recommender using pandas + KNN-like user-user similarity (no Surprise dependency)
"""

import pandas as pd
import numpy as np
import argparse
import os
from sklearn.model_selection import train_test_split

class SimpleBookRecommender:
    def __init__(self, books_path, ratings_path, k=3, user_based=True, min_periods=2):
        self.books_df = pd.read_csv(books_path)
        self.ratings_df = pd.read_csv(ratings_path)
        self.k = k
        self.user_based = user_based
        self.min_periods = min_periods
        self.user_item_matrix = None
        self.user_sim = None
        self._build_matrix()
        self._compute_similarity()

    def _build_matrix(self):
        self.user_item_matrix = self.ratings_df.pivot_table(
            index='user_id', columns='book_id', values='rating'
        )

    def _compute_similarity(self):
        # Pearson correlation on overlapping ratings; user-based or item-based
        matrix = self.user_item_matrix if self.user_based else self.user_item_matrix.T
        self.user_sim = matrix.corr(method='pearson', min_periods=self.min_periods)

    def _ensure_user_exists(self, user_id):
        if user_id not in self.user_item_matrix.index:
            raise ValueError(f'User {user_id} not found')

    def predict_rating(self, user_id, book_id):
        self._ensure_user_exists(user_id)

        if book_id not in self.user_item_matrix.columns:
            raise ValueError(f'Book {book_id} not found')

        existing_rating = self.user_item_matrix.loc[user_id, book_id]
        if not np.isnan(existing_rating):
            return existing_rating

        if self.user_based:
            similarities = self.user_sim[user_id].dropna().drop(user_id, errors='ignore')
            rated_neighbors = self.user_item_matrix[book_id].dropna().index
            candidate_sims = similarities.loc[similarities.index.intersection(rated_neighbors)]
            ratings = self.user_item_matrix.loc[candidate_sims.index, book_id]
        else:
            if book_id not in self.user_sim.columns:
                raise ValueError(f'Book {book_id} not found in similarity matrix')
            similarities = self.user_sim[book_id].dropna().drop(book_id, errors='ignore')
            user_rated_items = self.user_item_matrix.loc[user_id].dropna().index
            candidate_sims = similarities.loc[similarities.index.intersection(user_rated_items)]
            ratings = self.user_item_matrix.loc[user_id, candidate_sims.index]

        if candidate_sims.empty:
            fallback_mean = float(self.ratings_df[self.ratings_df.book_id == book_id]['rating'].mean())
            return max(1.0, min(5.0, fallback_mean))

        top_neighbors = candidate_sims.abs().sort_values(ascending=False).head(self.k)
        weights = candidate_sims.loc[top_neighbors.index]
        selected_ratings = ratings.loc[top_neighbors.index] if self.user_based else ratings.loc[top_neighbors.index]

        if weights.sum() == 0:
            estimate = float(selected_ratings.mean())
        else:
            estimate = float(np.dot(weights, selected_ratings) / weights.sum())

        clipped = max(1.0, min(5.0, estimate))
        return clipped

    def get_recommendations(self, user_id, n=5):
        self._ensure_user_exists(user_id)

        user_ratings = self.user_item_matrix.loc[user_id]
        unrated_books = user_ratings[user_ratings.isna()].index

        book_scores = []
        for book_id in unrated_books:
            try:
                pred = self.predict_rating(user_id, book_id)
            except Exception:
                continue
            book_scores.append((book_id, pred))

        book_scores.sort(key=lambda x: x[1], reverse=True)

        results = []
        for book_id, score in book_scores[:n]:
            book = self.books_df[self.books_df.book_id == book_id].iloc[0]
            results.append({
                'book_id': int(book_id),
                'title': book.title,
                'author': book.author,
                'genre': book.genre,
                'year': int(book.year),
                'predicted_rating': round(score, 2)
            })

        return results

    def print_recommendations(self, user_id, n=5):
        recs = self.get_recommendations(user_id, n)
        print(f"\nRecommendations for user {user_id}:")
        print("-" * 60)
        for i, r in enumerate(recs, 1):
            print(f"{i}. {r['title']} ({r['predicted_rating']}) - {r['author']} [{r['genre']}]")

    def evaluate(self, test_size=0.2, random_state=42):
        """
        Evaluate the recommender using RMSE and MAE on a train-test split
        
        Parameters:
        - test_size: Fraction of data to use for testing (default: 0.2)
        - random_state: Random seed for reproducibility
        
        Returns:
        - dict with 'rmse' and 'mae' scores
        """
        # Split ratings into train and test
        train_ratings, test_ratings = train_test_split(
            self.ratings_df, test_size=test_size, random_state=random_state
        )
        
        # Create training matrix
        train_matrix = train_ratings.pivot_table(
            index='user_id', columns='book_id', values='rating'
        )
        
        # Compute similarity on training data
        matrix = train_matrix if self.user_based else train_matrix.T
        train_sim = matrix.corr(method='pearson', min_periods=self.min_periods)
        
        # Predict on test set
        predictions = []
        actuals = []
        
        for _, row in test_ratings.iterrows():
            user_id = row['user_id']
            book_id = row['book_id']
            actual_rating = row['rating']
            
            # Skip if user or book not in training data
            if user_id not in train_matrix.index or book_id not in train_matrix.columns:
                continue
            
            # Skip if user already rated this book in training
            if not np.isnan(train_matrix.loc[user_id, book_id]):
                continue
            
            try:
                # Predict using training similarity
                if self.user_based:
                    similarities = train_sim[user_id].dropna().drop(user_id, errors='ignore')
                    rated_neighbors = train_matrix[book_id].dropna().index
                    candidate_sims = similarities.loc[similarities.index.intersection(rated_neighbors)]
                    ratings = train_matrix.loc[candidate_sims.index, book_id]
                else:
                    if book_id not in train_sim.columns:
                        continue
                    similarities = train_sim[book_id].dropna().drop(book_id, errors='ignore')
                    user_rated_items = train_matrix.loc[user_id].dropna().index
                    candidate_sims = similarities.loc[similarities.index.intersection(user_rated_items)]
                    ratings = train_matrix.loc[user_id, candidate_sims.index]
                
                if candidate_sims.empty:
                    continue
                
                top_neighbors = candidate_sims.abs().sort_values(ascending=False).head(self.k)
                weights = candidate_sims.loc[top_neighbors.index]
                selected_ratings = ratings.loc[top_neighbors.index] if self.user_based else ratings.loc[top_neighbors.index]
                
                if weights.sum() == 0:
                    pred = float(selected_ratings.mean())
                else:
                    pred = float(np.dot(weights, selected_ratings) / weights.sum())
                
                pred = max(1.0, min(5.0, pred))
                
                predictions.append(pred)
                actuals.append(actual_rating)
                
            except Exception:
                continue
        
        if not predictions:
            return {'rmse': float('nan'), 'mae': float('nan'), 'n_predictions': 0}
        
        # Calculate metrics
        predictions = np.array(predictions)
        actuals = np.array(actuals)
        
        rmse = np.sqrt(np.mean((predictions - actuals) ** 2))
        mae = np.mean(np.abs(predictions - actuals))
        
        return {
            'rmse': rmse,
            'mae': mae,
            'n_predictions': len(predictions)
        }

    def print_evaluation(self, test_size=0.2, random_state=42):
        """Print evaluation metrics"""
        results = self.evaluate(test_size, random_state)
        print(f"\n📊 Evaluation Results (test_size={test_size}):")
        print("-" * 50)
        print(f"RMSE: {results['rmse']:.4f}")
        print(f"MAE:  {results['mae']:.4f}")
        print(f"Predictions made: {results['n_predictions']}")
        print("\nLower RMSE/MAE = better performance")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Book Recommendation System using KNN')
    parser.add_argument('--user_id', type=int, help='User ID to get recommendations for')
    parser.add_argument('--n', type=int, default=5, help='Number of recommendations (default: 5)')
    parser.add_argument('--k', type=int, default=3, help='Number of nearest neighbors (default: 3)')
    parser.add_argument('--user_based', action='store_true', help='Use user-based KNN (default: True)')
    parser.add_argument('--item_based', action='store_true', help='Use item-based KNN')
    parser.add_argument('--min_periods', type=int, default=2, help='Minimum overlapping ratings for similarity (default: 2)')
    parser.add_argument('--books_path', type=str, default=None, help='Path to books.csv (default: data/books.csv)')
    parser.add_argument('--ratings_path', type=str, default=None, help='Path to ratings.csv (default: data/ratings.csv)')
    parser.add_argument('--evaluate', action='store_true', help='Run evaluation with RMSE and MAE metrics')
    parser.add_argument('--test_size', type=float, default=0.2, help='Test size for evaluation (default: 0.2)')

    args = parser.parse_args()

    # Set default paths
    if args.books_path is None:
        args.books_path = os.path.join(os.path.dirname(__file__), 'data', 'books.csv')
    if args.ratings_path is None:
        args.ratings_path = os.path.join(os.path.dirname(__file__), 'data', 'ratings.csv')

    # Determine mode
    user_based = args.user_based or not args.item_based  # default to user-based

    # Initialize recommender
    recommender = SimpleBookRecommender(
        books_path=args.books_path,
        ratings_path=args.ratings_path,
        k=args.k,
        user_based=user_based,
        min_periods=args.min_periods
    )

    # Run evaluation if requested
    if args.evaluate:
        recommender.print_evaluation(args.test_size)
    elif args.user_id is not None:
        # Print recommendations
        recommender.print_recommendations(args.user_id, args.n)
    else:
        parser.error("--user_id is required unless --evaluate is used")
