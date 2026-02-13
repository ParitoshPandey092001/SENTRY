import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel
from typing import List, Union, Optional
import logging

logger = logging.getLogger(__name__)


class TransformerEncoder(nn.Module):
    """
    Wrapper around HuggingFace transformer models.
    Handles tokenization and embedding extraction.
    """
    
    def __init__(
        self,
        model_name: str = "distilbert-base-uncased",
        max_length: int = 128,
        freeze: bool = False,
        pooling_strategy: str = "cls"
    ):
        """
        Args:
            model_name: HuggingFace model name
            max_length: Maximum sequence length
            freeze: If True, freeze encoder weights
            pooling_strategy: How to pool token embeddings ('cls', 'mean', 'max')
        """
        super().__init__()
        
        self.model_name = model_name
        self.max_length = max_length
        self.pooling_strategy = pooling_strategy
        
        logger.info(f"Loading transformer: {model_name}")
        
        # Load tokenizer and model
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        
        # Get embedding dimension
        self.embedding_dim = self.model.config.hidden_size
        logger.info(f"Embedding dimension: {self.embedding_dim}")
        
        # Freeze if requested
        if freeze:
            self.freeze_encoder()
        
        self._is_frozen = freeze
    
    def freeze_encoder(self):
        """Freeze all encoder parameters"""
        logger.info("Freezing encoder parameters")
        for param in self.model.parameters():
            param.requires_grad = False
        self._is_frozen = True
    
    def unfreeze_encoder(self):
        """Unfreeze all encoder parameters"""
        logger.info("Unfreezing encoder parameters")
        for param in self.model.parameters():
            param.requires_grad = True
        self._is_frozen = False
    
    def is_frozen(self) -> bool:
        """Check if encoder is frozen"""
        return self._is_frozen
    
    def _pool_embeddings(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Pool token embeddings to get sentence embedding.
        
        Args:
            hidden_states: (batch_size, seq_len, hidden_dim)
            attention_mask: (batch_size, seq_len)
            
        Returns:
            pooled: (batch_size, hidden_dim)
        """
        if self.pooling_strategy == "cls":
            # Use [CLS] token (first token)
            return hidden_states[:, 0, :]
        
        elif self.pooling_strategy == "mean":
            # Mean pooling over non-padding tokens
            mask_expanded = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
            sum_embeddings = torch.sum(hidden_states * mask_expanded, dim=1)
            sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
            return sum_embeddings / sum_mask
        
        elif self.pooling_strategy == "max":
            # Max pooling
            mask_expanded = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
            hidden_states[mask_expanded == 0] = -1e9  # Set padding to very negative
            return torch.max(hidden_states, dim=1)[0]
        
        else:
            raise ValueError(f"Unknown pooling strategy: {self.pooling_strategy}")
    
    def forward(self, texts: List[str]) -> torch.Tensor:
        """
        Encode a batch of texts.
        
        Args:
            texts: List of text strings
            
        Returns:
            embeddings: (batch_size, embedding_dim)
        """
        # Tokenize
        inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )
        
        # Move to same device as model
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        
        # Forward pass
        outputs = self.model(**inputs)
        
        # Pool to get sentence embeddings
        embeddings = self._pool_embeddings(
            outputs.last_hidden_state,
            inputs['attention_mask']
        )
        
        return embeddings
    
    def encode_batch(
        self,
        texts: List[str],
        batch_size: int = 32,
        show_progress: bool = False
    ) -> torch.Tensor:
        """
        Encode a large list of texts in batches (for efficiency).
        Useful for encoding entire datasets at once.
        
        Args:
            texts: List of text strings
            batch_size: Encoding batch size
            show_progress: Show progress bar
            
        Returns:
            embeddings: (num_texts, embedding_dim)
        """
        embeddings_list = []
        
        iterator = range(0, len(texts), batch_size)
        if show_progress:
            try:
                from tqdm import tqdm
                iterator = tqdm(iterator, desc="Encoding")
            except ImportError:
                pass
        
        self.eval()
        with torch.no_grad():
            for i in iterator:
                batch_texts = texts[i:i + batch_size]
                batch_embeddings = self.forward(batch_texts)
                embeddings_list.append(batch_embeddings.cpu())
        
        return torch.cat(embeddings_list, dim=0)
    
    def encode_sets(
        self,
        tweet_sets: List[List[str]],
        pool_fn = None
    ) -> torch.Tensor:
        """
        Encode sets of tweets.
        
        Args:
            tweet_sets: List of lists of tweets (batch_size, set_size, varying)
            pool_fn: Optional pooling function (default: mean)
            
        Returns:
            set_embeddings: (batch_size, embedding_dim)
        """
        if pool_fn is None:
            pool_fn = lambda x: torch.mean(x, dim=0)
        
        set_embeddings = []
        
        for tweet_set in tweet_sets:
            # Filter out empty tweets
            valid_tweets = [t for t in tweet_set if isinstance(t, str) and len(t.strip()) > 0]
            
            if len(valid_tweets) == 0:
                # Handle empty set (shouldn't happen, but be safe)
                set_embeddings.append(torch.zeros(self.embedding_dim, device=self.model.device))
                continue
            
            # Encode all tweets in the set
            tweet_embeddings = self.forward(valid_tweets)  # (set_size, embedding_dim)
            
            # Pool to get set embedding
            set_embedding = pool_fn(tweet_embeddings)  # (embedding_dim,)
            set_embeddings.append(set_embedding)
        
        return torch.stack(set_embeddings)  # (batch_size, embedding_dim)
    
    def get_trainable_parameters(self):
        """Get list of trainable parameters (useful for optimizer)"""
        return [p for p in self.parameters() if p.requires_grad]
    
    def count_parameters(self) -> dict:
        """Count total and trainable parameters"""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            'total': total,
            'trainable': trainable,
            'frozen': total - trainable,
            'trainable_pct': 100 * trainable / total if total > 0 else 0
        }


class CachedEncoder(TransformerEncoder):
    """
    Encoder with caching capability.
    Useful if you want to pre-compute embeddings once and reuse them.
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.cache = {}
        self.cache_enabled = False
    
    def enable_cache(self):
        """Enable embedding caching"""
        self.cache_enabled = True
        logger.info("Embedding cache enabled")
    
    def disable_cache(self):
        """Disable and clear cache"""
        self.cache_enabled = False
        self.cache.clear()
        logger.info("Embedding cache disabled and cleared")
    
    def clear_cache(self):
        """Clear cache without disabling"""
        self.cache.clear()
        logger.info(f"Cache cleared")
    
    def forward(self, texts: List[str]) -> torch.Tensor:
        """Forward with caching"""
        if not self.cache_enabled:
            return super().forward(texts)
        
        # Check cache
        uncached_texts = []
        uncached_indices = []
        embeddings = [None] * len(texts)
        
        for i, text in enumerate(texts):
            if text in self.cache:
                embeddings[i] = self.cache[text]
            else:
                uncached_texts.append(text)
                uncached_indices.append(i)
        
        # Encode uncached texts
        if uncached_texts:
            new_embeddings = super().forward(uncached_texts)
            
            # Update cache and results
            for i, idx in enumerate(uncached_indices):
                emb = new_embeddings[i]
                embeddings[idx] = emb
                self.cache[uncached_texts[i]] = emb
        
        return torch.stack(embeddings)
    
    def cache_size(self) -> int:
        """Get number of cached embeddings"""
        return len(self.cache)


# Testing
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(levelname)s | %(message)s')
    
    # Test basic encoder
    print("="*80)
    print("Testing TransformerEncoder")
    print("="*80)
    
    encoder = TransformerEncoder(
        model_name="distilbert-base-uncased",
        max_length=128,
        pooling_strategy="cls"
    )
    
    # Count parameters
    param_info = encoder.count_parameters()
    print(f"\nParameters:")
    print(f"  Total: {param_info['total']:,}")
    print(f"  Trainable: {param_info['trainable']:,} ({param_info['trainable_pct']:.1f}%)")
    
    # Test single batch encoding
    test_texts = [
        "This is a test tweet",
        "Another test tweet here",
        "One more for good measure"
    ]
    
    print(f"\nEncoding {len(test_texts)} texts...")
    embeddings = encoder(test_texts)
    print(f"Output shape: {embeddings.shape}")
    print(f"Output dtype: {embeddings.dtype}")
    print(f"Output device: {embeddings.device}")
    
    # Test set encoding
    print("\nTesting set encoding...")
    tweet_sets = [
        ["tweet 1a", "tweet 1b", "tweet 1c"],
        ["tweet 2a", "tweet 2b"],
        ["tweet 3a", "tweet 3b", "tweet 3c", "tweet 3d"]
    ]
    
    set_embeddings = encoder.encode_sets(tweet_sets)
    print(f"Set embeddings shape: {set_embeddings.shape}")
    
    # Test freezing
    print("\nTesting freeze/unfreeze...")
    print(f"Initially frozen: {encoder.is_frozen()}")
    
    encoder.freeze_encoder()
    print(f"After freeze: {encoder.is_frozen()}")
    param_info = encoder.count_parameters()
    print(f"Trainable params: {param_info['trainable']:,}")
    
    encoder.unfreeze_encoder()
    print(f"After unfreeze: {encoder.is_frozen()}")
    param_info = encoder.count_parameters()
    print(f"Trainable params: {param_info['trainable']:,}")
    
    # Test different pooling strategies
    print("\nTesting pooling strategies...")
    for strategy in ["cls", "mean", "max"]:
        enc = TransformerEncoder(pooling_strategy=strategy)
        emb = enc(["test text"])
        print(f"  {strategy}: {emb.shape}")
    
    # Test cached encoder
    print("\n" + "="*80)
    print("Testing CachedEncoder")
    print("="*80)
    
    cached_encoder = CachedEncoder()
    cached_encoder.enable_cache()
    
    # First pass (fills cache)
    texts = ["cache test 1", "cache test 2"]
    emb1 = cached_encoder(texts)
    print(f"\nFirst encoding: cache size = {cached_encoder.cache_size()}")
    
    # Second pass (uses cache)
    emb2 = cached_encoder(texts)
    print(f"Second encoding: cache size = {cached_encoder.cache_size()}")
    print(f"Embeddings identical: {torch.allclose(emb1, emb2)}")
    
    # Test with new text
    texts_mixed = ["cache test 1", "new text"]
    emb3 = cached_encoder(texts_mixed)
    print(f"Mixed encoding: cache size = {cached_encoder.cache_size()}")
    
    print("\nAll encoder tests passed!")