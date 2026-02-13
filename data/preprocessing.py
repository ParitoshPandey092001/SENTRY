import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional
from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import cosine_similarity
from collections import Counter
import logging

# For semantic embeddings
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class DataPreprocessor:
    """
    Handles data loading, cleaning, and basic preprocessing.
    """
    
    def __init__(self, text_column: str = "tweet", label_column: str = "class"):
        self.text_column = text_column
        self.label_column = label_column
        self.label_mapping = None
        self.reverse_label_mapping = None
    
    def load_data(self, data_path: str) -> pd.DataFrame:
        """
        Load dataset from CSV.
        
        Args:
            data_path: Path to CSV file
            
        Returns:
            DataFrame with text and labels
        """
        logger.info(f"Loading data from {data_path}")
        
        try:
            df = pd.read_csv(data_path)
            logger.info(f"Loaded {len(df)} samples")
            
            # Verify required columns exist
            if self.text_column not in df.columns:
                raise ValueError(f"Column '{self.text_column}' not found in dataset")
            if self.label_column not in df.columns:
                raise ValueError(f"Column '{self.label_column}' not found in dataset")
            
            return df
        
        except Exception as e:
            logger.error(f"Error loading data: {str(e)}")
            raise
    
    def clean_text(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean text data (remove nulls, extra whitespace, etc.)
        
        Args:
            df: Input DataFrame
            
        Returns:
            Cleaned DataFrame
        """
        logger.info("Cleaning text data...")
        
        initial_count = len(df)
        
        # Remove null values
        df = df.dropna(subset=[self.text_column, self.label_column])
        
        # Remove empty strings
        df = df[df[self.text_column].str.strip().str.len() > 0]
        
        # Strip whitespace
        df[self.text_column] = df[self.text_column].str.strip()
        
        # Remove duplicates
        df = df.drop_duplicates(subset=[self.text_column])
        
        final_count = len(df)
        removed = initial_count - final_count
        
        logger.info(f"Removed {removed} samples during cleaning")
        logger.info(f"Remaining samples: {final_count}")
        
        return df.reset_index(drop=True)
    
    def encode_labels(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Convert string labels to numeric indices.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with encoded labels
        """
        logger.info("Encoding labels...")
        
        # Get unique labels
        unique_labels = sorted(df[self.label_column].unique())
        
        # Create mapping
        self.label_mapping = {label: idx for idx, label in enumerate(unique_labels)}
        self.reverse_label_mapping = {idx: label for label, idx in self.label_mapping.items()}
        
        # Apply mapping
        df['label_encoded'] = df[self.label_column].map(self.label_mapping)
        
        logger.info(f"Label mapping: {self.label_mapping}")
        
        return df
    
    def get_statistics(self, df: pd.DataFrame) -> Dict:
        """
        Compute dataset statistics.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Dictionary of statistics
        """
        stats = {
            'total_samples': len(df),
            'num_classes': df['label_encoded'].nunique(),
            'class_distribution': df['label_encoded'].value_counts().to_dict(),
            'avg_text_length': df[self.text_column].str.len().mean(),
            'min_text_length': df[self.text_column].str.len().min(),
            'max_text_length': df[self.text_column].str.len().max(),
        }
        
        # Add class names to distribution
        if self.reverse_label_mapping:
            stats['class_names'] = {
                self.reverse_label_mapping[k]: v 
                for k, v in stats['class_distribution'].items()
            }
        
        return stats
    
    def preprocess(self, data_path: str) -> Tuple[pd.DataFrame, Dict]:
        """
        Full preprocessing pipeline.
        
        Args:
            data_path: Path to dataset
            
        Returns:
            Processed DataFrame and statistics
        """
        # Load data
        df = self.load_data(data_path)
        
        # Clean
        df = self.clean_text(df)
        
        # Encode labels
        df = self.encode_labels(df)
        
        # Get statistics
        stats = self.get_statistics(df)
        
        return df, stats


class SetConstructor:
    """
    Constructs sets of tweets using various strategies including semantic similarity.
    """
    
    def __init__(
        self,
        set_size: int = 5,
        min_set_size: int = 2,
        strategy: str = "semantic_hard_negative",
        random_seed: int = 42,
        model_name: str = "all-MiniLM-L6-v2"
    ):
        """
        Args:
            set_size: Target number of tweets per set
            min_set_size: Minimum tweets required to form a set
            strategy: 'class_based', 'random', 'semantic', 'semantic_hard_negative'
            random_seed: Random seed for reproducibility
            model_name: Sentence transformer model for embeddings
        """
        self.set_size = set_size
        self.min_set_size = min_set_size
        self.strategy = strategy
        self.random_seed = random_seed
        self.model_name = model_name
        np.random.seed(random_seed)
        
        # Initialize sentence transformer if needed
        if strategy in ['semantic', 'semantic_hard_negative']:
            logger.info(f"Loading sentence transformer model: {model_name}")
            self.encoder = SentenceTransformer(model_name)
            logger.info("Model loaded successfully")
        else:
            self.encoder = None
    
    def encode_tweets(self, tweets: List[str]) -> np.ndarray:
        """
        Encode tweets using sentence transformer.
        
        Args:
            tweets: List of tweet texts
            
        Returns:
            Embeddings matrix of shape (n_tweets, embedding_dim)
        """
        logger.info(f"Encoding {len(tweets)} tweets...")
        embeddings = self.encoder.encode(
            tweets,
            batch_size=32,
            show_progress_bar=True,
            convert_to_numpy=True
        )
        logger.info(f"Embeddings shape: {embeddings.shape}")
        return embeddings
    
    def create_semantic_hard_negative_sets(
    self, 
    df: pd.DataFrame,
    num_same_class: int = None,
    num_hard_negatives: int = None
) -> pd.DataFrame:
        """
        OPTIMIZED: Create sets using semantic similarity with hard negative mining.
        Uses vectorized operations instead of per-sample loops.
        """
        logger.info(f"Creating semantic sets with hard negative mining (size={self.set_size})...")
        
        # Default values
        if num_same_class is None:
            num_same_class = max(1, self.set_size - 2)
        if num_hard_negatives is None:
            num_hard_negatives = min(2, self.set_size - num_same_class - 1)
        
        logger.info(f"Per set: 1 anchor + {num_same_class} same-class + {num_hard_negatives} hard negatives")
        
        # Encode all tweets
        tweets = df['tweet'].tolist()
        labels = df['label_encoded'].values  # Use numpy array
        embeddings = self.encode_tweets(tweets)
        
        logger.info("Computing similarity matrix...")
        # Compute full similarity matrix once (vectorized)
        similarity_matrix = cosine_similarity(embeddings)
        # Set diagonal to -1 to exclude self-similarity
        np.fill_diagonal(similarity_matrix, -1)
        
        logger.info("Building sets from similarity matrix...")
        sets_data = []
        
        # Process in batches to show progress
        from tqdm import tqdm
        
        for idx in tqdm(range(len(df)), desc="Creating sets"):
            anchor_tweet = tweets[idx]
            anchor_label = labels[idx]
            
            # Get similarities for this anchor
            sims = similarity_matrix[idx]
            
            # Find same-class neighbors
            same_class_mask = (labels == anchor_label) & (np.arange(len(labels)) != idx)
            same_class_indices = np.where(same_class_mask)[0]
            
            if len(same_class_indices) == 0:
                continue
            
            # Get top same-class neighbors
            same_class_sims = sims[same_class_indices]
            num_available_same = min(num_same_class, len(same_class_sims))
            top_same_idx = np.argpartition(same_class_sims, -num_available_same)[-num_available_same:]
            top_same_idx = top_same_idx[np.argsort(same_class_sims[top_same_idx])[::-1]]
            same_class_tweets = [tweets[same_class_indices[i]] for i in top_same_idx]
            
            # Find different-class neighbors (hard negatives)
            diff_class_mask = labels != anchor_label
            diff_class_indices = np.where(diff_class_mask)[0]
            
            hard_negative_tweets = []
            if len(diff_class_indices) > 0 and num_hard_negatives > 0:
                diff_class_sims = sims[diff_class_indices]
                num_available_hard = min(num_hard_negatives, len(diff_class_sims))
                top_hard_idx = np.argpartition(diff_class_sims, -num_available_hard)[-num_available_hard:]
                top_hard_idx = top_hard_idx[np.argsort(diff_class_sims[top_hard_idx])[::-1]]
                hard_negative_tweets = [tweets[diff_class_indices[i]] for i in top_hard_idx]
            
            # Create set
            tweet_set = [anchor_tweet] + same_class_tweets + hard_negative_tweets
            
            if len(tweet_set) >= self.min_set_size:
                sets_data.append({
                    'tweets': tweet_set,
                    'label': anchor_label,
                    'set_size': len(tweet_set),
                    'num_same_class': len(same_class_tweets),
                    'num_hard_negatives': len(hard_negative_tweets),
                    'set_type': 'semantic_hard_negative'
                })
        
        sets_df = pd.DataFrame(sets_data)
        
        if len(sets_df) > 0:
            logger.info(f"Created {len(sets_df)} semantic sets with hard negatives")
            logger.info(f"Sets per class: {sets_df['label'].value_counts().to_dict()}")
            logger.info(f"Avg same-class per set: {sets_df['num_same_class'].mean():.2f}")
            logger.info(f"Avg hard negatives per set: {sets_df['num_hard_negatives'].mean():.2f}")
        else:
            logger.warning("No sets created!")
        
        return sets_df
    
    def create_semantic_sets(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create sets using pure semantic similarity (k-nearest neighbors).
        
        Args:
            df: DataFrame with 'tweet' and 'label_encoded' columns
            
        Returns:
            DataFrame where each row is a set of tweets
        """
        logger.info(f"Creating semantic similarity sets (size={self.set_size})...")
        
        # Encode all tweets
        tweets = df['tweet'].tolist()
        labels = df['label_encoded'].tolist()
        embeddings = self.encode_tweets(tweets)
        
        sets_data = []
        
        # For each tweet as anchor
        for idx in range(len(df)):
            anchor_tweet = tweets[idx]
            anchor_label = labels[idx]
            anchor_emb = embeddings[idx].reshape(1, -1)
            
            # Find k-1 nearest neighbors (excluding self)
            similarities = cosine_similarity(anchor_emb, embeddings)[0]
            similarities[idx] = -1  # Exclude self
            
            # Get top-k neighbors
            num_neighbors = min(self.set_size - 1, len(similarities) - 1)
            top_indices = np.argsort(similarities)[-(num_neighbors):][::-1]
            
            # Create set
            tweet_set = [anchor_tweet] + [tweets[i] for i in top_indices]
            neighbor_labels = [labels[i] for i in top_indices]
            
            # Compute label purity (how many are same class)
            same_class_count = sum([1 for l in neighbor_labels if l == anchor_label])
            label_purity = same_class_count / len(neighbor_labels) if neighbor_labels else 0
            
            if len(tweet_set) >= self.min_set_size:
                sets_data.append({
                    'tweets': tweet_set,
                    'label': anchor_label,
                    'set_size': len(tweet_set),
                    'label_purity': label_purity,
                    'set_type': 'semantic'
                })
        
        sets_df = pd.DataFrame(sets_data)
        
        if len(sets_df) > 0:
            logger.info(f"Created {len(sets_df)} semantic sets")
            logger.info(f"Sets per class: {sets_df['label'].value_counts().to_dict()}")
            logger.info(f"Avg label purity: {sets_df['label_purity'].mean():.2%}")
        else:
            logger.warning("No sets created!")
        
        return sets_df
    
    def create_class_based_sets(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create sets by grouping tweets from the same class.
        
        Args:
            df: DataFrame with 'tweet' and 'label_encoded' columns
            
        Returns:
            DataFrame where each row is a set of tweets
        """
        logger.info(f"Creating class-based sets (size={self.set_size})...")
        
        sets_data = []
        
        for class_label in df['label_encoded'].unique():
            # Get all tweets from this class
            class_tweets = df[df['label_encoded'] == class_label]['tweet'].tolist()
            
            # Shuffle for randomness
            np.random.shuffle(class_tweets)
            
            # Create sets
            for i in range(0, len(class_tweets), self.set_size):
                tweet_set = class_tweets[i:i + self.set_size]
                
                # Only keep if meets minimum size
                if len(tweet_set) >= self.min_set_size:
                    sets_data.append({
                        'tweets': tweet_set,
                        'label': class_label,
                        'set_size': len(tweet_set),
                        'set_type': 'class_based'
                    })
        
        sets_df = pd.DataFrame(sets_data)
        
        if len(sets_df) > 0:
            logger.info(f"Created {len(sets_df)} class-based sets")
            logger.info(f"Sets per class: {sets_df['label'].value_counts().to_dict()}")
        else:
            logger.warning("No sets created!")
        
        return sets_df
    
    def create_random_sets(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create sets by randomly sampling tweets (regardless of class).
        
        Args:
            df: DataFrame with tweets
            
        Returns:
            DataFrame of random sets
        """
        logger.info(f"Creating random sets (size={self.set_size})...")
        
        tweets = df['tweet'].tolist()
        labels = df['label_encoded'].tolist()
        
        # Shuffle
        indices = np.arange(len(tweets))
        np.random.shuffle(indices)
        
        sets_data = []
        
        for i in range(0, len(indices), self.set_size):
            set_indices = indices[i:i + self.set_size]
            
            if len(set_indices) >= self.min_set_size:
                tweet_set = [tweets[idx] for idx in set_indices]
                label_set = [labels[idx] for idx in set_indices]
                
                # Majority vote for label
                majority_label = Counter(label_set).most_common(1)[0][0]
                
                sets_data.append({
                    'tweets': tweet_set,
                    'label': majority_label,
                    'set_size': len(tweet_set),
                    'set_type': 'random'
                })
        
        sets_df = pd.DataFrame(sets_data)
        logger.info(f"Created {len(sets_df)} random sets")
        
        return sets_df
    
    def construct_sets(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Main method to construct sets based on strategy.
        
        Args:
            df: Preprocessed DataFrame
            
        Returns:
            DataFrame of sets
        """
        if self.strategy == "semantic_hard_negative":
            return self.create_semantic_hard_negative_sets(df)
        elif self.strategy == "semantic":
            return self.create_semantic_sets(df)
        elif self.strategy == "class_based":
            return self.create_class_based_sets(df)
        elif self.strategy == "random":
            return self.create_random_sets(df)
        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")
    
    def get_set_statistics(self, sets_df: pd.DataFrame) -> Dict:
        """
        Compute statistics about the constructed sets.
        
        Args:
            sets_df: DataFrame of sets
            
        Returns:
            Dictionary of statistics
        """
        if len(sets_df) == 0:
            return {
                'total_sets': 0,
                'avg_set_size': 0,
                'min_set_size': 0,
                'max_set_size': 0,
                'sets_per_class': {},
            }
        
        stats = {
            'total_sets': len(sets_df),
            'avg_set_size': sets_df['set_size'].mean(),
            'min_set_size': sets_df['set_size'].min(),
            'max_set_size': sets_df['set_size'].max(),
            'sets_per_class': sets_df['label'].value_counts().to_dict(),
        }
        
        # Add strategy-specific stats
        if 'set_type' in sets_df.columns:
            stats['set_type'] = sets_df['set_type'].iloc[0]
        
        if 'label_purity' in sets_df.columns:
            stats['avg_label_purity'] = sets_df['label_purity'].mean()
            stats['min_label_purity'] = sets_df['label_purity'].min()
            stats['max_label_purity'] = sets_df['label_purity'].max()
        
        if 'num_hard_negatives' in sets_df.columns:
            stats['avg_hard_negatives'] = sets_df['num_hard_negatives'].mean()
            stats['avg_same_class'] = sets_df['num_same_class'].mean()
        
        return stats


def split_data(
    sets_df: pd.DataFrame,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split sets into train/val/test with stratification.
    
    Args:
        sets_df: DataFrame of sets
        train_ratio: Proportion for training
        val_ratio: Proportion for validation
        test_ratio: Proportion for testing
        random_seed: Random seed
        
    Returns:
        train_df, val_df, test_df
    """
    logger.info("Splitting data into train/val/test...")
    
    # Check ratios sum to 1
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Ratios must sum to 1"
    
    # First split: train vs (val + test)
    train_df, temp_df = train_test_split(
        sets_df,
        test_size=(val_ratio + test_ratio),
        random_state=random_seed,
        stratify=sets_df['label']
    )
    
    # Second split: val vs test
    val_size = val_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=(1 - val_size),
        random_state=random_seed,
        stratify=temp_df['label']
    )
    
    # Reset indices
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    
    logger.info(f"Train sets: {len(train_df)}")
    logger.info(f"Val sets: {len(val_df)}")
    logger.info(f"Test sets: {len(test_df)}")
    
    return train_df, val_df, test_df


def prepare_data(
    data_path: str,
    set_size: int = 5,
    min_set_size: int = 2,
    strategy: str = "semantic_hard_negative",
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    text_column: str = "tweet",
    label_column: str = "class",
    random_seed: int = 42,
    model_name: str = "all-MiniLM-L6-v2"
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict]:
    """
    Complete data preparation pipeline with semantic set construction.
    
    Args:
        data_path: Path to CSV file
        set_size: Target tweets per set
        min_set_size: Minimum tweets per set
        strategy: Set construction strategy
            - 'semantic_hard_negative': Semantic + hard negative mining (RECOMMENDED)
            - 'semantic': Pure semantic similarity
            - 'class_based': Group by class (baseline)
            - 'random': Random grouping (baseline)
        train_ratio: Training split ratio
        val_ratio: Validation split ratio
        test_ratio: Test split ratio
        text_column: Name of text column
        label_column: Name of label column
        random_seed: Random seed
        model_name: Sentence transformer model name
        
    Returns:
        train_df, val_df, test_df, metadata_dict
    """
    # Step 1: Preprocess individual tweets
    preprocessor = DataPreprocessor(text_column, label_column)
    df, stats = preprocessor.preprocess(data_path)
    
    # Step 2: Construct sets
    constructor = SetConstructor(
        set_size=set_size,
        min_set_size=min_set_size,
        strategy=strategy,
        random_seed=random_seed,
        model_name=model_name
    )
    sets_df = constructor.construct_sets(df)
    set_stats = constructor.get_set_statistics(sets_df)
    
    # Step 3: Split data
    train_df, val_df, test_df = split_data(
        sets_df, train_ratio, val_ratio, test_ratio, random_seed
    )
    
    # Combine metadata
    metadata = {
        'data_stats': stats,
        'set_stats': set_stats,
        'split_sizes': {
            'train': len(train_df),
            'val': len(val_df),
            'test': len(test_df)
        },
        'label_mapping': preprocessor.label_mapping,
        'reverse_label_mapping': preprocessor.reverse_label_mapping,
        'strategy': strategy
    }
    
    return train_df, val_df, test_df, metadata


# Testing
if __name__ == "__main__":
    # Setup basic logging for testing
    logging.basicConfig(
        level=logging.INFO,
        format='%(levelname)s | %(message)s'
    )
    
    print("\n" + "="*80)
    print("TESTING SEMANTIC SET CONSTRUCTION")
    print("="*80)
    
    # Test different strategies
    strategies = [
        "semantic_hard_negative",  # Our main contribution
        "semantic",                # Ablation
        "class_based",            # Baseline
        "random"                  # Baseline
    ]
    
    for strategy in strategies:
        print(f"\n{'='*80}")
        print(f"Testing strategy: {strategy.upper()}")
        print(f"{'='*80}")
        
        try:
            train_df, val_df, test_df, metadata = prepare_data(
                data_path="data/labeled_data.csv",
                set_size=5,
                min_set_size=2,
                strategy=strategy,
                random_seed=42
            )
            
            print(f"\n✓ Strategy '{strategy}' completed successfully")
            
            print("\nDataset Statistics:")
            for key, value in metadata['data_stats'].items():
                print(f"  {key}: {value}")
            
            print("\nSet Statistics:")
            for key, value in metadata['set_stats'].items():
                print(f"  {key}: {value}")
            
            print("\nSplit Sizes:")
            for key, value in metadata['split_sizes'].items():
                print(f"  {key}: {value}")
            
            print("\nSample from train set:")
            sample = train_df.head(1).iloc[0]
            print(f"  Label: {sample['label']}")
            print(f"  Set size: {sample['set_size']}")
            print(f"  First 2 tweets: {sample['tweets'][:2]}")
            
        except Exception as e:
            logger.error(f"Strategy '{strategy}' failed: {str(e)}")
            import traceback
            traceback.print_exc()