#!/bin/bash

# Script to run different experimental configurations
# Makes it easy to compare different setups

echo "=========================================="
echo "Running Predictive Set Embeddings Experiments"
echo "=========================================="

# Baseline: Single-tweet classifier (no sets)
echo "\n[1/5] Running baseline: Single tweets, no sets..."
python3 main.py \
    --experiment_name "baseline_single_tweets" \
    --set_size 1 \
    --lambda_tweet_dpo 0.0 \
    --lambda_set_dpo 0.0

# Experiment 1: Sets with CE only (no DPO)
echo "\n[2/5] Running Exp 1: Sets + CE only (no DPO)..."
python3 main.py \
    --experiment_name "exp1_sets_ce_only" \
    --set_size 5 \
    --pooling_type "mean" \
    --lambda_tweet_dpo 0.0 \
    --lambda_set_dpo 0.0

# Experiment 2: Sets + Set-DPO only
echo "\n[3/5] Running Exp 2: Sets + Set-DPO..."
python3 main.py \
    --experiment_name "exp2_sets_set_dpo" \
    --set_size 5 \
    --pooling_type "mean" \
    --lambda_tweet_dpo 0.0 \
    --lambda_set_dpo 0.5

# Experiment 3: Sets + Tweet-DPO + Set-DPO (full model)
echo "\n[4/5] Running Exp 3: Full model (Tweet + Set DPO)..."
python3 main.py \
    --experiment_name "exp3_full_model" \
    --set_size 5 \
    --pooling_type "mean" \
    --lambda_tweet_dpo 0.1 \
    --lambda_set_dpo 0.5

# Experiment 4: Full model with Attention Pooling
echo "\n[5/5] Running Exp 4: Full model + Attention pooling..."
python3 main.py \
    --experiment_name "exp4_attention_pooling" \
    --set_size 5 \
    --pooling_type "attention" \
    --lambda_tweet_dpo 0.1 \
    --lambda_set_dpo 0.5

echo "\n=========================================="
echo "All experiments completed!"
echo "Check experiments/runs/ for results"
echo "=========================================="