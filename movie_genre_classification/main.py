import os
import argparse
from src.data_loader import load_data
from src.preprocessor import preprocess_data
from src.model import MovieGenreClassifier

def main():
    parser = argparse.ArgumentParser(description="Movie Genre Classification")
    parser.add_argument('--train', type=str, default='Genre Classification Dataset/train_data.txt',
                        help="Path to training data")
    parser.add_argument('--test', type=str, default='Genre Classification Dataset/test_data_solution.txt',
                        help="Path to test solution data for evaluation")
    parser.add_argument('--model_dir', type=str, default='model',
                        help="Directory to save the trained model")
    
    args = parser.parse_args()
    
    print("Step 1: Loading datasets...")
    train_df = load_data(args.train)
    test_df = load_data(args.test)
    
    if train_df.empty or test_df.empty:
        print("Failed to load data. Exiting...")
        return
        
    print(f"Loaded {len(train_df)} training samples and {len(test_df)} test samples.")
    
    print("\nStep 2: Preprocessing datasets...")
    train_df = preprocess_data(train_df)
    test_df = preprocess_data(test_df)
    
    # Feature & Target extraction
    X_train = train_df['cleaned_text']
    y_train = train_df['GENRE']
    
    X_test = test_df['cleaned_text']
    y_test = test_df['GENRE']
    
    print("\nStep 3: Initializing model...")
    model = MovieGenreClassifier(max_features=5000, random_state=42)
    
    print("\nStep 4: Training model...")
    model.train(X_train, y_train)
    
    print("\nStep 5: Evaluating model on test data...")
    print("--- Model Evaluation ---")
    model.evaluate(X_test, y_test)
    
    print("\nStep 6: Saving model...")
    model.save(directory=args.model_dir, filename='movie_genre_classifier.pkl')
    
    print("\nProcess completed successfully!")

if __name__ == '__main__':
    main()
