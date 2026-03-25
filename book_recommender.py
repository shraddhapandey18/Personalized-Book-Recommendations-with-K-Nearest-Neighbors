"""
Book Recommendation System using K-Nearest Neighbors (KNN)
Uses the Surprise Library for collaborative filtering
"""

import pandas as pd
import numpy as np
from surprise import Dataset, Reader, KNNBasic, KNNWithMeans, KNNWithZScore, KNNBaseline
from surprise.model_selection import cross_validate, train_test_split
import os


class BookRecommender:
    """
    A book recommendation system using KNN algorithm with Surprise library
    """
    
    def __init__(self, books_path, ratings_path, algorithm='KNNBasic', k=5):
        """
        Initialize the BookRecommender
        
        Parameters:
        - books_path: Path to books.csv
        - ratings_path: Path to ratings.csv
        - algorithm: KNN algorithm type ('KNNBasic', 'KNNWithMeans', 'KNNWithZScore', 'KNNBaseline')
        - k: Number of nearest neighbors to consider
        """
        self.books_path = books_path
        self.ratings_path = ratings_path
        self.k = k
        self.algorithm_name = algorithm
        self.model = None
        self.trainset = None
        self.testset = None
        self.books_df = None
        self.ratings_df = None
        self.book_dict = {}
        
        # Load data
        self._load_books()
        self._load_ratings()
        self._create_book_dict()
        
        # Initialize algorithm
        self._initialize_algorithm(algorithm, k)
    
    def _load_books(self):
        """Load books from CSV file"""
        self.books_df = pd.read_csv(self.books_path)
        print(f"✓ Loaded {len(self.books_df)} books")
    
    def _load_ratings(self):
        """Load ratings from CSV file"""
        self.ratings_df = pd.read_csv(self.ratings_path)
        print(f"✓ Loaded {len(self.ratings_df)} ratings")
    
    def _create_book_dict(self):
        """Create a dictionary for quick book lookup by ID"""
        self.book_dict = {}
        for _, row in self.books_df.iterrows():
            self.book_dict[row['book_id']] = {
                'title': row['title'],
                'author': row['author'],
                'genre': row['genre'],
                'year': row['year']
            }
    
    def _initialize_algorithm(self, algorithm, k):
        """Initialize the chosen KNN algorithm"""
        sim_options = {
            'name': 'cosine',  # Can also use 'pearson' or 'msd'
            'user_based': True  # Use user-based collaborative filtering
        }
        
        if algorithm == 'KNNBasic':
            self.model = KNNBasic(k=k, sim_options=sim_options)
        elif algorithm == 'KNNWithMeans':
            self.model = KNNWithMeans(k=k, sim_options=sim_options)
        elif algorithm == 'KNNWithZScore':
            self.model = KNNWithZScore(k=k, sim_options=sim_options)
        elif algorithm == 'KNNBaseline':
            self.model = KNNBaseline(k=k, sim_options=sim_options)
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")
        
        print(f"✓ Initialized {algorithm} with k={k}")
    
    def prepare_dataset(self):
        """Prepare dataset for training using Surprise framework"""
        # Surprise expects (user_id, item_id, rating)
        reader = Reader(rating_scale=(1, 5))
        data = Dataset.load_from_df(
            self.ratings_df[['user_id', 'book_id', 'rating']], 
            reader
        )
        
        # Split into train and test sets (80/20 split)
        self.trainset, self.testset = train_test_split(data, test_size=0.2, random_state=42)
        print(f"✓ Dataset split: {len(self.trainset)} training, {len(self.testset)} test ratings")
    
    def train(self):
        """Train the KNN model"""
        if self.trainset is None:
            self.prepare_dataset()
        
        self.model.fit(self.trainset)
        print(f"✓ Model trained successfully")
    
    def cross_validate(self, cv=5):
        """Perform k-fold cross-validation"""
        reader = Reader(rating_scale=(1, 5))
        data = Dataset.load_from_df(
            self.ratings_df[['user_id', 'book_id', 'rating']], 
            reader
        )
        
        results = cross_validate(self.model, data, cv=cv, measures=['RMSE', 'MAE'])
        
        print(f"\n📊 Cross-Validation Results (k={cv}):")
        print(f"   RMSE: {results['test_rmse'].mean():.4f} (+/- {results['test_rmse'].std():.4f})")
        print(f"   MAE:  {results['test_mae'].mean():.4f} (+/- {results['test_mae'].std():.4f})")
        
        return results
    
    def predict_rating(self, user_id, book_id):
        """Predict rating for a user-book pair"""
        if self.model.trainset is None:
            raise ValueError("Model not trained yet. Call train() first.")
        
        prediction = self.model.predict(user_id, book_id)
        return prediction.est
    
    def get_recommendations(self, user_id, n_recommendations=5):
        """
        Get top N book recommendations for a user
        
        Parameters:
        - user_id: User ID
        - n_recommendations: Number of recommendations to return
        
        Returns:
        - List of (book_id, predicted_rating, book_info) tuples
        """
        # Get all books
        all_book_ids = self.ratings_df['book_id'].unique()
        
        # Find books user hasn't rated
        user_books = self.ratings_df[self.ratings_df['user_id'] == user_id]['book_id'].values
        unrated_books = [book_id for book_id in all_book_ids if book_id not in user_books]
        
        # Predict ratings for unrated books
        predictions = []
        for book_id in unrated_books:
            pred_rating = self.predict_rating(user_id, book_id)
            predictions.append((book_id, pred_rating))
        
        # Sort by predicted rating (descending)
        predictions.sort(key=lambda x: x[1], reverse=True)
        
        # Return top N recommendations
        recommendations = []
        for book_id, pred_rating in predictions[:n_recommendations]:
            book_info = self.book_dict.get(book_id, {})
            recommendations.append({
                'book_id': book_id,
                'title': book_info.get('title', 'Unknown'),
                'author': book_info.get('author', 'Unknown'),
                'genre': book_info.get('genre', 'Unknown'),
                'predicted_rating': pred_rating
            })
        
        return recommendations
    
    def print_recommendations(self, user_id, n_recommendations=5):
        """Print formatted recommendations for a user"""
        recommendations = self.get_recommendations(user_id, n_recommendations)
        
        print(f"\n🎯 Top {n_recommendations} Recommendations for User {user_id}:")
        print("-" * 70)
        for i, rec in enumerate(recommendations, 1):
            print(f"{i}. {rec['title']}")
            print(f"   Author: {rec['author']} | Genre: {rec['genre']}")
            print(f"   Predicted Rating: {rec['predicted_rating']:.2f}/5.0")
            print()
    
    def get_user_history(self, user_id):
        """Get books and ratings for a specific user"""
        user_ratings = self.ratings_df[self.ratings_df['user_id'] == user_id]
        
        history = []
        for _, row in user_ratings.iterrows():
            book_id = row['book_id']
            rating = row['rating']
            book_info = self.book_dict.get(book_id, {})
            history.append({
                'book_id': book_id,
                'title': book_info.get('title', 'Unknown'),
                'author': book_info.get('author', 'Unknown'),
                'rating': rating
            })
        
        return history
    
    def print_user_history(self, user_id):
        """Print user's rating history"""
        history = self.get_user_history(user_id)
        
        print(f"\n📖 User {user_id}'s Rating History:")
        print("-" * 70)
        if not history:
            print("No ratings found for this user.")
        else:
            for i, book in enumerate(history, 1):
                rating_str = "⭐" * book['rating']
                print(f"{i}. {book['title']} ({book['author']})")
                print(f"   Rating: {rating_str} ({book['rating']}/5)\n")
    
    def compare_algorithms(self, test_algorithms=None, cv=3):
        """Compare different KNN algorithms"""
        if test_algorithms is None:
            test_algorithms = ['KNNBasic', 'KNNWithMeans', 'KNNWithZScore', 'KNNBaseline']
        
        results = {}
        reader = Reader(rating_scale=(1, 5))
        data = Dataset.load_from_df(
            self.ratings_df[['user_id', 'book_id', 'rating']], 
            reader
        )
        
        print(f"\n🔄 Comparing Algorithms (cv={cv}):")
        print("-" * 70)
        
        for algo_name in test_algorithms:
            # Initialize algorithm
            sim_options = {
                'name': 'cosine',
                'user_based': True
            }
            
            if algo_name == 'KNNBasic':
                algo = KNNBasic(k=self.k, sim_options=sim_options)
            elif algo_name == 'KNNWithMeans':
                algo = KNNWithMeans(k=self.k, sim_options=sim_options)
            elif algo_name == 'KNNWithZScore':
                algo = KNNWithZScore(k=self.k, sim_options=sim_options)
            elif algo_name == 'KNNBaseline':
                algo = KNNBaseline(k=self.k, sim_options=sim_options)
            else:
                continue
            
            # Cross validate
            cv_results = cross_validate(algo, data, cv=cv, measures=['RMSE', 'MAE'])
            
            results[algo_name] = {
                'rmse_mean': cv_results['test_rmse'].mean(),
                'rmse_std': cv_results['test_rmse'].std(),
                'mae_mean': cv_results['test_mae'].mean(),
                'mae_std': cv_results['test_mae'].std()
            }
            
            print(f"{algo_name}:")
            print(f"  RMSE: {results[algo_name]['rmse_mean']:.4f} (+/- {results[algo_name]['rmse_std']:.4f})")
            print(f"  MAE:  {results[algo_name]['mae_mean']:.4f} (+/- {results[algo_name]['mae_std']:.4f})\n")
        
        return results
