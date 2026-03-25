"""Example runner for SimpleBookRecommender"""

from book_recommender_simple import SimpleBookRecommender
import os

base_dir = os.path.dirname(os.path.abspath(__file__))
books_path = os.path.join(base_dir, 'data', 'books.csv')
ratings_path = os.path.join(base_dir, 'data', 'ratings.csv')

recommender = SimpleBookRecommender(books_path, ratings_path, k=3)

for user in [1, 5, 10]:
    recommender.print_recommendations(user, n=5)
