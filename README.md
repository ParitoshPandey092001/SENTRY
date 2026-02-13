

```
┌─────────────────────────────────────────────────────────────┐
│  INPUT: labeled_data.csv                                    │
│  24,783 tweets with labels (hate/offensive/neutral)         │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│  DATA PREPROCESSING                                          │
│  • Remove nulls, duplicates, whitespace                     │
│  • Encode labels: "hate"→0, "offensive"→1, "neutral"→2      │
│                                                              │
│  Output: 24,783 clean tweets                                │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│  SET CONSTRUCTION                                            │
│  Group tweets by class into sets of K tweets                │
│                                                              │
│  🔧 ABLATION 1: Set Size                                    │
│     • K = 1 (baseline: no sets, individual tweets)          │
│     • K = 3 (small sets)                                    │
│     • K = 5 (default) ← YOU RAN THIS                        │
│     • K = 10 (large sets)                                   │
│     • K = 15 (very large sets)                              │
│                                                              │
│  Class Distribution After Grouping (K=5):                   │
│    Hate:      1,430 tweets → ~286 sets (5.8%)               │
│    Offensive: 19,190 tweets → ~3,838 sets (77.4%)           │
│    Neutral:   4,163 tweets → ~833 sets (16.8%)              │
│                                                              │
│  Output: 4,957 sets                                          │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│  TRAIN/VAL/TEST SPLIT (70/15/15)                            │
│                                                              │
│  Train: 3,470 sets (~17,350 tweets)                         │
│  Val:   743 sets (~3,715 tweets)                            │
│  Test:  744 sets (~3,720 tweets) ← YOUR RESULTS             │
└─────────────────────────────────────────────────────────────┘
```

---


```
┌─────────────────────────────────────────────────────────────┐
│  INPUT: Batch of 8 Sets                                     │
│  Each set: ["tweet1", "tweet2", "tweet3", "tweet4", "tweet5"]│
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│  COMPONENT 1: ENCODER                                        │
│  Transform text → embeddings                                 │
│                                                              │
│  🔧 ABLATION 2: Encoder Choice                              │
│     • DistilBERT (66M params) ← YOU RAN THIS                │
│     • BERT-base (110M params)                               │
│     • RoBERTa-base (125M params)                            │
│     • HateBERT (specialized for hate speech)                │
│                                                              │
│  Process:                                                    │
│    Input:  ["tweet1", "tweet2", "tweet3", "tweet4", "tweet5"]│
│            ↓                                                 │
│    Tokenize → [101, 2023, 2003, ..., 102] (each tweet)      │
│            ↓                                                 │
│    Encode → 5 embeddings × 768 dimensions                   │
│                                                              │
│  Output Shape: (5, 768) per set                             │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│  COMPONENT 2: POOLING                                        │
│  Aggregate tweet embeddings → set embedding                  │
│                                                              │
│  🔧 ABLATION 3: Pooling Strategy                            │
│                                                              │
│  A) Mean Pooling (0 params) ← YOU RAN THIS                  │
│     φ = (1/5) × Σ(e₁, e₂, e₃, e₄, e₅)                      │
│     Simple average, permutation-invariant                   │
│                                                              │
│  B) Max Pooling (0 params)                                  │
│     φ = max(e₁, e₂, e₃, e₄, e₅) [element-wise]             │
│     Captures most salient features                          │
│                                                              │
│  C) Attention Pooling (~300K params)                        │
│     α₁...α₅ = softmax(MLP(e₁...e₅))                        │
│     φ = Σ αᵢ × eᵢ                                           │
│     Learns importance weights                               │
│                                                              │
│  D) DeepSets (~525K params)                                 │
│     φ = ρ(Σ ψ(eᵢ))                                          │
│     Learnable transformation + aggregation                  │
│                                                              │
│  E) Set Transformer (~4.7M params)                          │
│     Multi-head self-attention within set                    │
│     Models tweet interactions                               │
│                                                              │
│  Output Shape: (768,) per set                               │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│  COMPONENT 3: CLASSIFIER                                     │
│  Set embedding → class probabilities                         │
│                                                              │
│  🔧 ABLATION 4: Classifier Architecture                     │
│                                                              │
│  A) MLP (2-layer, 230K params) ← YOU RAN THIS               │
│     768 → Dropout → Linear(768→256) → ReLU                  │
│         → Dropout → Linear(256→128) → ReLU                  │
│         → Dropout → Linear(128→3)                           │
│                                                              │
│  B) Linear (2K params)                                      │
│     768 → Linear(768→3)                                     │
│     Simple baseline                                         │
│                                                              │
│  C) Cosine (2K params)                                      │
│     Learn class prototypes, use cosine similarity           │
│     Good for metric learning                                │
│                                                              │
│  D) Residual (462K params)                                  │
│     Deeper network with skip connections                    │
│                                                              │
│  Output Shape: (3,) [logits for hate/offensive/neutral]     │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│  OUTPUT: Predictions                                         │
│  Logits → Softmax → [P(hate), P(offensive), P(neutral)]     │
└─────────────────────────────────────────────────────────────┘
```

---


```
┌─────────────────────────────────────────────────────────────┐
│  MULTI-OBJECTIVE LOSS                                        │
│                                                              │
│  L_total = λ_CE × L_CE + λ_tweet × L_tweet_DPO              │
│            + λ_set × L_set_DPO                               │
│                                                              │
│  🔧 ABLATION 5: Loss Configuration ← KEY ABLATION!          │
└─────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────┐
│  LOSS COMPONENT 1: Classification Loss (L_CE)                │
│                                                               │
│  L_CE = CrossEntropy(logits, true_label)                     │
│                                                               │
│  Ensures: Model learns to classify correctly                 │
│  Weight: λ_CE = 1.0 (always on)                              │
└──────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────┐
│  LOSS COMPONENT 2: Tweet-Level DPO (L_tweet_DPO)             │
│                                                               │
│  For each tweet embedding:                                   │
│    • Sample positive: tweet from SAME class                  │
│    • Sample negative: tweet from DIFFERENT class             │
│                                                               │
│  L_tweet_DPO = -log σ(β × (sim(e_anchor, e_pos)            │
│                            - sim(e_anchor, e_neg)))          │
│                                                               │
│  Ensures: Same-class tweets → closer in embedding space      │
│  Weight: λ_tweet = 0.1 ← YOU RAN THIS                        │
│                                                               │
│  🔧 Ablation Options:                                        │
│     • λ_tweet = 0.0 (disable tweet-DPO)                      │
│     • λ_tweet = 0.05 (weak)                                  │
│     • λ_tweet = 0.1 (default)                                │
│     • λ_tweet = 0.2 (strong)                                 │
└──────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────┐
│  LOSS COMPONENT 3: Set-Level DPO (L_set_DPO)                 │
│                                                               │
│  For each set embedding:                                     │
│    • Sample positive: set from SAME class                    │
│    • Sample negative: set from DIFFERENT class               │
│                                                               │
│  L_set_DPO = -log σ(β × (sim(φ_anchor, φ_pos)              │
│                          - sim(φ_anchor, φ_neg)))            │
│                                                               │
│  Ensures: Same-class sets → closer in embedding space        │
│  Weight: λ_set = 0.5 ← YOU RAN THIS                          │
│                                                               │
│  🔧 Ablation Options:                                        │
│     • λ_set = 0.0 (disable set-DPO)                          │
│     • λ_set = 0.3 (weak)                                     │
│     • λ_set = 0.5 (default)                                  │
│     • λ_set = 1.0 (strong)                                   │
└──────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────┐
│  DPO PARAMETERS                                               │
│                                                               │
│  🔧 ABLATION 6: DPO Temperature (β)                          │
│     • β = 0.01 (very sharp, hard constraints)                │
│     • β = 0.1 (default) ← YOU RAN THIS                       │
│     • β = 1.0 (soft)                                         │
│     • β = 10.0 (very soft)                                   │
│                                                               │
│  🔧 ABLATION 7: DPO Margin                                   │
│     • margin = 0.0 (default) ← YOU RAN THIS                  │
│     • margin = 0.1 (require small separation)                │
│     • margin = 0.5 (require large separation)                │
└──────────────────────────────────────────────────────────────┘
```

---


```
┌─────────────────────────────────────────────────────────────┐
│  TRAINING CONFIGURATION                                      │
│                                                              │
│  🔧 ABLATION 8: Training Hyperparameters                    │
│                                                              │
│  Epochs: 10 ← YOU RAN THIS                                  │
│  Batch Size: 8 sets                                         │
│  Learning Rate:                                             │
│    • Encoder: 2e-6 (small, preserve pretrained weights)     │
│    • Classifier: 2e-5 (larger, learn from scratch)          │
│  Optimizer: AdamW                                           │
│  Scheduler: Linear warmup (500 steps)                       │
│  Gradient Clipping: 1.0                                     │
│  Mixed Precision: True (if GPU available)                   │
│                                                              │
│  Ablation Options:                                          │
│    • Freeze encoder (only train classifier)                 │
│    • Different LR: 1e-5, 5e-5, 1e-4                         │
│    • More epochs: 20, 30                                    │
│    • Larger batch: 16, 32                                   │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│  TRAINING LOOP (per batch)                                   │
│                                                              │
│  1. Sample batch: 8 sets (anchor)                           │
│  2. Sample positive sets: 8 sets (same class as anchors)    │
│  3. Sample negative sets: 8 sets (diff class from anchors)  │
│                                                              │
│  4. Forward pass:                                           │
│     • Encode all tweets (8 × 5 = 40 tweets)                 │
│     • Pool to get set embeddings (8 sets)                   │
│     • Classify (8 predictions)                              │
│                                                              │
│  5. Compute losses:                                         │
│     • L_CE: CrossEntropy(predictions, labels)               │
│     • L_tweet_DPO: Contrastive on tweet embeddings          │
│     • L_set_DPO: Contrastive on set embeddings              │
│     • L_total = 1.0×L_CE + 0.1×L_tweet + 0.5×L_set          │
│                                                              │
│  6. Backprop & update weights                               │
│                                                              │
│  7. Repeat for ~430 batches per epoch                       │
└─────────────────────────────────────────────────────────────┘
```

---


```
┌─────────────────────────────────────────────────────────────┐
│  TEST SET EVALUATION (744 sets, ~3,720 tweets)              │
│                                                              │
│  Overall Performance:                                        │
│    ✅ Accuracy:    96.1% (715/744 sets correct)             │
│    ✅ Macro F1:    83.7%                                     │
│    ✅ Weighted F1: 95.6%                                     │
│                                                              │
│  Per-Class Results:                                          │
│                                                              │
│  🔴 HATE (43 sets):                                         │
│     Precision: 79.2%                                        │
│     Recall:    44.2% ← LOW (only caught 19/43)              │
│     F1:        56.7% ← WEAKEST CLASS                        │
│     Main Error: 19/43 confused with offensive (44%)         │
│                                                              │
│  🔵 OFFENSIVE (576 sets):                                   │
│     Precision: 96.8%                                        │
│     Recall:    100% ← PERFECT                               │
│     F1:        98.4% ← BEST CLASS                           │
│     Errors: None! Perfect recall                            │
│                                                              │
│  🟢 NEUTRAL (125 sets):                                     │
│     Precision: 96.0%                                        │
│     Recall:    96.0%                                        │
│     F1:        96.0% ← VERY GOOD                            │
│     Errors: 5 sets confused with hate (4%)                  │
│                                                              │
│  Confusion Matrix:                                           │
│             Predicted →                                      │
│  True ↓    Hate  Offensive  Neutral                         │
│  Hate        19      19        5      (44% recall)          │
│  Offensive    0     576        0      (100% recall)         │
│  Neutral      5       0      120      (96% recall)          │
└─────────────────────────────────────────────────────────────┘
```

---


```
┌───────────────────────────────────────────────────────────────────┐
│  RECOMMENDED ABLATION EXPERIMENTS                                 │
├───────────────────────────────────────────────────────────────────┤
│                                                                   │
│  BASELINE (what you ran):                                        │
│    • Set size: 5                                                 │
│    • Encoder: DistilBERT                                         │
│    • Pooling: Mean                                               │
│    • Classifier: MLP                                             │
│    • Loss: CE (1.0) + Tweet-DPO (0.1) + Set-DPO (0.5)           │
│    • Result: 96.1% accuracy, 56.7% hate F1                      │
│                                                                   │
├───────────────────────────────────────────────────────────────────┤
│  EXPERIMENT 1: No DPO (CE only)                                  │
│    Change: λ_tweet=0, λ_set=0                                    │
│    Purpose: Does DPO help?                                       │
│    Expected: -2 to -4% accuracy, worse hate F1                  │
│                                                                   │
├───────────────────────────────────────────────────────────────────┤
│  EXPERIMENT 2: Set-DPO only                                      │
│    Change: λ_tweet=0, λ_set=0.5                                  │
│    Purpose: Which DPO matters more?                              │
│    Expected: Similar to baseline (set-DPO is key)               │
│                                                                   │
├───────────────────────────────────────────────────────────────────┤
│  EXPERIMENT 3: Tweet-DPO only                                    │
│    Change: λ_tweet=0.1, λ_set=0                                  │
│    Purpose: Does tweet-level DPO alone help?                    │
│    Expected: Slightly worse than baseline                       │
│                                                                   │
├───────────────────────────────────────────────────────────────────┤
│  EXPERIMENT 4: Attention Pooling                                 │
│    Change: pooling="attention"                                   │
│    Purpose: Is mean pooling sufficient?                          │
│    Expected: +1 to +2% accuracy, better hate F1                 │
│                                                                   │
├───────────────────────────────────────────────────────────────────┤
│  EXPERIMENT 5: Larger Sets                                       │
│    Change: set_size=10                                           │
│    Purpose: Does more redundancy help?                           │
│    Expected: Similar or slightly better accuracy                │
│                                                                   │
├───────────────────────────────────────────────────────────────────┤
│  EXPERIMENT 6: Individual Tweets (no sets)                       │
│    Change: set_size=1                                            │
│    Purpose: Baseline comparison                                  │
│    Expected: ~92-94% accuracy (worse than sets)                 │
│                                                                   │
├───────────────────────────────────────────────────────────────────┤
│  EXPERIMENT 7: Class Weighting                                   │
│    Change: Add class_weights for imbalanced data                │
│    Purpose: Improve hate detection                               │
│    Expected: Lower overall acc, +8-12% hate F1                  │
│                                                                   │
├───────────────────────────────────────────────────────────────────┤
│  EXPERIMENT 8: RoBERTa Encoder                                   │
│    Change: encoder="roberta-base"                                │
│    Purpose: Does better encoder help?                            │
│    Expected: +1 to +3% accuracy                                  │
│                                                                   │
├───────────────────────────────────────────────────────────────────┤
│  EXPERIMENT 9: Higher Set-DPO Weight                             │
│    Change: λ_set=1.0                                             │
│    Purpose: Does stronger alignment help?                        │
│    Expected: Better embedding structure, similar accuracy       │
│                                                                   │
├───────────────────────────────────────────────────────────────────┤
│  EXPERIMENT 10: DeepSets Pooling                                 │
│    Change: pooling="deepsets"                                    │
│    Purpose: Does learnable pooling help?                         │
│    Expected: +1 to +2% accuracy, more parameters                │
└───────────────────────────────────────────────────────────────────┘
```

---
