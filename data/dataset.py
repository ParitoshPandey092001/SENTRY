"""
PyTorch Dataset classes for set-based hate speech detection.
Handles encoding, batching, and triplet sampling for DPO.
"""

import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from typing import List, Tuple, Optional, Dict
import logging

logger = logging.getLogger(__name__)


class HateSpeechSetDataset(Dataset):
    """
    Dataset for predictive set embeddings.
    Each sample is a SET of tweets (already encoded as embeddings).
    """
    
    def __init__(
        self,
        sets_df: pd.DataFrame,
        set_size: int = 5,
        return_tweets: bool = False
    ):
        """
        Args:
            sets_df: DataFrame with 'tweets' (list) and 'label' (int) columns
            set_size: Maximum tweets per set (for padding)
            return_tweets: If True, return raw tweets (for encoding later)
        """
        self.data = sets_df.reset_index(drop=True)
        self.set_size = set_size
        self.return_tweets = return_tweets
        
        # Store class information for triplet sampling
        self.labels = self.data['label'].values
        self.label_to_indices = self._create_label_index()
        
        logger.info(f"Initialized dataset with {len(self)} sets")
    
    def _create_label_index(self) -> Dict[int, np.ndarray]:
        """Create mapping from label to set indices for efficient sampling"""
        label_to_indices = {}
        for label in np.unique(self.labels):
            label_to_indices[label] = np.where(self.labels == label)[0]
        return label_to_indices
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Tuple:
        """
        Get a single set.
        
        Returns:
            If return_tweets=True: (tweets_list, label, set_idx)
            If return_tweets=False: Would return embeddings (but we do encoding in collate_fn)
        """
        row = self.data.iloc[idx]
        tweets = row['tweets']
        label = row['label']
        
        # Ensure tweets is a list
        if not isinstance(tweets, list):
            tweets = [tweets]
        
        # Truncate or pad to set_size
        tweets = tweets[:self.set_size]
        
        return tweets, label, idx
    
    def sample_positive(self, anchor_idx: int) -> int:
        """
        Sample a positive set (same class as anchor).
        
        Args:
            anchor_idx: Index of anchor set
            
        Returns:
            Index of positive set
        """
        anchor_label = self.labels[anchor_idx]
        same_class_indices = self.label_to_indices[anchor_label]
        
        # Remove anchor itself
        candidates = same_class_indices[same_class_indices != anchor_idx]
        
        if len(candidates) == 0:
            # If only one sample in class, return anchor itself
            return anchor_idx
        
        return np.random.choice(candidates)
    
    def sample_negative(self, anchor_idx: int) -> int:
        """
        Sample a negative set (different class from anchor).
        
        Args:
            anchor_idx: Index of anchor set
            
        Returns:
            Index of negative set
        """
        anchor_label = self.labels[anchor_idx]
        
        # Get all labels except anchor's
        other_labels = [l for l in self.label_to_indices.keys() if l != anchor_label]
        
        if len(other_labels) == 0:
            # Edge case: only one class (shouldn't happen)
            logger.warning("Only one class in dataset!")
            return anchor_idx
        
        # Randomly pick a different class
        neg_label = np.random.choice(other_labels)
        
        # Sample from that class
        neg_candidates = self.label_to_indices[neg_label]
        return np.random.choice(neg_candidates)
    
    def get_triplet(self, anchor_idx: int) -> Tuple[int, int, int]:
        """
        Get anchor, positive, negative indices.
        
        Args:
            anchor_idx: Index of anchor set
            
        Returns:
            (anchor_idx, positive_idx, negative_idx)
        """
        pos_idx = self.sample_positive(anchor_idx)
        neg_idx = self.sample_negative(anchor_idx)
        return anchor_idx, pos_idx, neg_idx


class TweetDataset(Dataset):
    """
    Simple dataset for individual tweets (for tweet-level DPO).
    """
    
    def __init__(self, tweets: List[str], labels: List[int]):
        """
        Args:
            tweets: List of tweet strings
            labels: List of corresponding labels
        """
        self.tweets = tweets
        self.labels = np.array(labels)
        
        # Create label index for triplet sampling
        self.label_to_indices = {}
        for label in np.unique(self.labels):
            self.label_to_indices[label] = np.where(self.labels == label)[0]
    
    def __len__(self) -> int:
        return len(self.tweets)
    
    def __getitem__(self, idx: int) -> Tuple[str, int]:
        return self.tweets[idx], self.labels[idx]
    
    def sample_positive(self, anchor_idx: int) -> int:
        """Sample tweet with same label"""
        anchor_label = self.labels[anchor_idx]
        same_class = self.label_to_indices[anchor_label]
        candidates = same_class[same_class != anchor_idx]
        
        if len(candidates) == 0:
            return anchor_idx
        return np.random.choice(candidates)
    
    def sample_negative(self, anchor_idx: int) -> int:
        """Sample tweet with different label"""
        anchor_label = self.labels[anchor_idx]
        other_labels = [l for l in self.label_to_indices.keys() if l != anchor_label]
        
        if len(other_labels) == 0:
            return anchor_idx
        
        neg_label = np.random.choice(other_labels)
        return np.random.choice(self.label_to_indices[neg_label])


def collate_fn_basic(batch: List[Tuple]) -> Tuple[List[List[str]], torch.Tensor, torch.Tensor]:
    """
    Basic collate function that just stacks batches.
    Encoding happens in the training loop.
    
    Args:
        batch: List of (tweets, label, idx) tuples
        
    Returns:
        batch_tweets: List of tweet lists (batch_size x set_size)
        batch_labels: Tensor of labels (batch_size,)
        batch_indices: Tensor of set indices (batch_size,)
    """
    tweets_lists, labels, indices = zip(*batch)
    
    batch_labels = torch.tensor(labels, dtype=torch.long)
    batch_indices = torch.tensor(indices, dtype=torch.long)
    
    return list(tweets_lists), batch_labels, batch_indices


def collate_fn_with_triplets(batch: List[Tuple], dataset: HateSpeechSetDataset) -> Dict:
    """
    Collate function that also samples positive/negative sets for DPO.
    
    Args:
        batch: List of (tweets, label, idx) tuples
        dataset: Dataset object (needed for sampling)
        
    Returns:
        Dictionary containing:
            - anchor_tweets: Anchor set tweets
            - anchor_labels: Anchor labels
            - pos_tweets: Positive set tweets (same class)
            - neg_tweets: Negative set tweets (different class)
    """
    tweets_lists, labels, indices = zip(*batch)
    
    # Sample positives and negatives for each anchor
    pos_indices = [dataset.sample_positive(idx) for idx in indices]
    neg_indices = [dataset.sample_negative(idx) for idx in indices]
    
    # Get positive and negative sets
    pos_tweets = [dataset.data.iloc[idx]['tweets'] for idx in pos_indices]
    neg_tweets = [dataset.data.iloc[idx]['tweets'] for idx in neg_indices]
    
    return {
        'anchor_tweets': list(tweets_lists),
        'anchor_labels': torch.tensor(labels, dtype=torch.long),
        'anchor_indices': torch.tensor(indices, dtype=torch.long),
        'pos_tweets': pos_tweets,
        'pos_indices': torch.tensor(pos_indices, dtype=torch.long),
        'neg_tweets': neg_tweets,
        'neg_indices': torch.tensor(neg_indices, dtype=torch.long),
    }


def create_tweet_dataset_from_sets(sets_df: pd.DataFrame) -> TweetDataset:
    """
    Extract all individual tweets from sets for tweet-level DPO.
    
    Args:
        sets_df: DataFrame with 'tweets' and 'label' columns
        
    Returns:
        TweetDataset with individual tweets
    """
    all_tweets = []
    all_labels = []
    
    for _, row in sets_df.iterrows():
        tweets = row['tweets']
        label = row['label']
        
        # Add each tweet with its set's label
        for tweet in tweets:
            if isinstance(tweet, str) and len(tweet.strip()) > 0:
                all_tweets.append(tweet)
                all_labels.append(label)
    
    logger.info(f"Extracted {len(all_tweets)} individual tweets from sets")
    
    return TweetDataset(all_tweets, all_labels)


def get_dataloader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool = True,
    num_workers: int = 0,
    collate_fn = None
) -> DataLoader:
    """
    Create DataLoader with proper settings.
    
    Args:
        dataset: PyTorch Dataset
        batch_size: Batch size
        shuffle: Whether to shuffle
        num_workers: Number of worker processes
        collate_fn: Custom collate function
        
    Returns:
        DataLoader
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True if torch.cuda.is_available() else False
    )


# Testing
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(levelname)s | %(message)s')
    
    # Create dummy data
    dummy_sets = pd.DataFrame({
        'tweets': [
            ['tweet1', 'tweet2', 'tweet3'],
            ['tweet4', 'tweet5'],
            ['tweet6', 'tweet7', 'tweet8', 'tweet9'],
            ['tweet10', 'tweet11'],
        ],
        'label': [0, 1, 0, 1]
    })
    
    # Test basic dataset
    dataset = HateSpeechSetDataset(dummy_sets, set_size=5)
    print(f"\nDataset length: {len(dataset)}")
    
    # Test single sample
    tweets, label, idx = dataset[0]
    print(f"\nSample 0:")
    print(f"  Tweets: {tweets}")
    print(f"  Label: {label}")
    print(f"  Index: {idx}")
    
    # Test triplet sampling
    anchor_idx, pos_idx, neg_idx = dataset.get_triplet(0)
    print(f"\nTriplet for anchor 0:")
    print(f"  Anchor: {anchor_idx} (label={dataset.labels[anchor_idx]})")
    print(f"  Positive: {pos_idx} (label={dataset.labels[pos_idx]})")
    print(f"  Negative: {neg_idx} (label={dataset.labels[neg_idx]})")
    
    # Test basic collate
    batch = [dataset[i] for i in range(2)]
    tweets_batch, labels_batch, indices_batch = collate_fn_basic(batch)
    print(f"\nBasic collate output:")
    print(f"  Batch size: {len(tweets_batch)}")
    print(f"  Labels: {labels_batch}")
    
    # Test triplet collate
    collated = collate_fn_with_triplets(batch, dataset)
    print(f"\nTriplet collate output:")
    print(f"  Keys: {collated.keys()}")
    print(f"  Anchor labels: {collated['anchor_labels']}")
    
    # Test DataLoader
    loader = get_dataloader(dataset, batch_size=2, collate_fn=collate_fn_basic)
    print(f"\nDataLoader test:")
    for i, (tweets, labels, indices) in enumerate(loader):
        print(f"  Batch {i}: {len(tweets)} sets, labels={labels}")
        if i >= 1:
            break
    
    # Test tweet dataset
    tweet_dataset = create_tweet_dataset_from_sets(dummy_sets)
    print(f"\nTweet dataset: {len(tweet_dataset)} tweets")
    
    print("\n✓ All tests passed!")