"""
Example usage of the BookRecommender system
Demonstrates how to use KNN for book recommendations
"""

from book_recommender import BookRecommender
import os

# Get the data directory
current_dir = os.path.dirname(os.path.abspath(__file__))
books_path = os.path.join(current_dir, 'data', 'books.csv')
ratings_path = os.path.join(current_dir, 'data', 'ratings.csv')

print("=" * 70)
print("📚 PERSONALIZED BOOK RECOMMENDATION SYSTEM - KNN ALGORITHM")
print("=" * 70)

# Initialize the recommender system
print("\n1️⃣ Initializing Book Recommender System...")
recommender = BookRecommender(
    books_path=books_path,
    ratings_path=ratings_path,
    algorithm='KNNBasic',
    k=3  # Use 3 nearest neighbors
)

# Prepare dataset
print("\n2️⃣ Preparing Dataset...")
recommender.prepare_dataset()

# Train the model
print("\n3️⃣ Training KNN Model...")
recommender.train()

# Cross-validation
print("\n4️⃣ Performing Cross-Validation...")
recommender.cross_validate(cv=5)

# Show user history
print("\n5️⃣ Showing User Histories...")
for user_id in [1, 5, 10]:
    recommender.print_user_history(user_id)

# Get recommendations
print("\n6️⃣ Getting Recommendations...")
for user_id in [1, 5, 10]:
    recommender.print_recommendations(user_id, n_recommendations=5)

# Compare different algorithms
print("\n7️⃣ Comparing Different KNN Algorithms...")
recommender.compare_algorithms(
    test_algorithms=['KNNBasic', 'KNNWithMeans', 'KNNWithZScore', 'KNNBaseline'],
    cv=3
)

print("\n" + "=" * 70)
print("✅ Recommendation System Demo Complete!")
print("=" * 70)
