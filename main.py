#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Experiment 6: Permutation-equivariant encoder (DeepSets) + Attention pooling.
"""

import torch
from torch.utils.data import DataLoader
import sys, os, logging

# Add project root to path
sys.path.insert(0, os.path.abspath('.'))

# Project imports
from config.config import get_default_config
from data.preprocessing import prepare_data
from data.dataset import HateSpeechSetDataset, collate_fn_with_triplets
from models.full_model import create_model_from_config
from losses.combined_loss import create_loss_from_config
from training.trainer import Trainer, create_optimizer, create_scheduler
from training.evaluator import evaluate_model
from utils.logger import setup_logger


def main():
    print("\n" + "=" * 80)
    print("PREDICTIVE SET EMBEDDINGS + DPO (Exp 006 – Eq DeepSets + Attention Pooling)")
    print("=" * 80)

    # ------------------------------------------------------------------
    # 1. Configuration
    # ------------------------------------------------------------------
    config = get_default_config()

    # --- Core experiment flags ---
    config.data.set_size = 5
    config.data.text_column = "tweet"
    config.data.label_column = "class"

    # Loss weights
    config.loss.lambda_ce = 1.0
    config.loss.lambda_tweet_dpo = 0.1
    config.loss.lambda_set_dpo = 0.5

    # Training params
    config.training.num_epochs = 10
    config.training.batch_size = 8

    # Model: permutation-equivariant encoder (DeepSets)
    config.model.use_equivariant = True
    config.model.equivariant_type = "deepsets"
    config.model.equivariant_layers = 1
    config.model.equivariant_hidden = 256
    config.model.equivariant_dropout = 0.1

    # --- EXP 6: Attention pooling ---
    config.model.pooling_type = "attention"
    config.model.attention_hidden = 256
    config.model.attention_heads = 1
    config.model.attention_dropout = 0.1

    # Logging
    config.logging.experiment_name = "exp_006_eq_deepsets_attn"

    # ------------------------------------------------------------------
    # 2. Logger / device
    # ------------------------------------------------------------------
    exp_logger = setup_logger(
        name=config.logging.experiment_name,
        log_dir=config.logging.log_dir,
        config=config.__dict__,
    )
    exp_logger.info("Configuration loaded")

    device = torch.device(config.training.device)
    exp_logger.info(f"Using device: {device}")

    # ------------------------------------------------------------------
    # 3. Data preparation
    # ------------------------------------------------------------------
    exp_logger.info("\n" + "=" * 60)
    exp_logger.info("PREPARING DATA")
    exp_logger.info("=" * 60)

    train_sets, val_sets, test_sets, metadata = prepare_data(
        data_path=config.data.data_path,
        set_size=config.data.set_size,
        min_set_size=config.data.min_set_size,
        train_ratio=config.data.train_ratio,
        val_ratio=config.data.val_ratio,
        test_ratio=config.data.test_ratio,
        text_column=config.data.text_column,
        label_column=config.data.label_column,
        random_seed=config.data.random_seed,
    )

    exp_logger.log_data_stats(metadata["data_stats"])
    exp_logger.log_data_stats(metadata["set_stats"])
    config.data.label_mapping = metadata["label_mapping"]
    config.data.reverse_label_mapping = metadata["reverse_label_mapping"]

    # ------------------------------------------------------------------
    # 4. Datasets / loaders
    # ------------------------------------------------------------------
    exp_logger.info("\n" + "=" * 60)
    exp_logger.info("CREATING DATALOADERS")
    exp_logger.info("=" * 60)

    train_dataset = HateSpeechSetDataset(train_sets, set_size=config.data.set_size)
    val_dataset   = HateSpeechSetDataset(val_sets,   set_size=config.data.set_size)
    test_dataset  = HateSpeechSetDataset(test_sets,  set_size=config.data.set_size)

    def collate_with_triplets(batch):
        return collate_fn_with_triplets(batch, train_dataset)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        collate_fn=collate_with_triplets,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_fn_with_triplets(b, val_dataset),
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_fn_with_triplets(b, test_dataset),
        num_workers=0,
    )

    exp_logger.info(f"Train batches: {len(train_loader)}")
    exp_logger.info(f"Val batches: {len(val_loader)}")
    exp_logger.info(f"Test batches: {len(test_loader)}")

    # ------------------------------------------------------------------
    # 5. Model / loss / optimizer / scheduler
    # ------------------------------------------------------------------
    exp_logger.info("\n" + "=" * 60)
    exp_logger.info("CREATING MODEL")
    exp_logger.info("=" * 60)

    model = create_model_from_config(config).to(device)
    exp_logger.log_model_summary(model)

    exp_logger.info("\n" + "=" * 60)
    exp_logger.info("CREATING LOSS FUNCTION")
    exp_logger.info("=" * 60)
    loss_fn = create_loss_from_config(config)

    exp_logger.info("\n" + "=" * 60)
    exp_logger.info("CREATING OPTIMIZER")
    exp_logger.info("=" * 60)
    optimizer = create_optimizer(model, config)
    scheduler = create_scheduler(
        optimizer,
        len(train_loader) * config.training.num_epochs,
        config,
    )

    # ------------------------------------------------------------------
    # 6. Trainer
    # ------------------------------------------------------------------
    exp_logger.info("\n" + "=" * 60)
    exp_logger.info("CREATING TRAINER")
    exp_logger.info("=" * 60)

    trainer = Trainer(
        model=model,
        loss_fn=loss_fn,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        config=config,
        exp_logger=exp_logger,
        use_amp=config.training.mixed_precision,
    )

    # ------------------------------------------------------------------
    # 7. Train
    # ------------------------------------------------------------------
    exp_logger.info("\n" + "=" * 60)
    exp_logger.info("STARTING TRAINING")
    exp_logger.info("=" * 60)
    history = trainer.train(config.training.num_epochs)

    # ------------------------------------------------------------------
    # 8. Evaluate
    # ------------------------------------------------------------------
    exp_logger.info("\n" + "=" * 60)
    exp_logger.info("EVALUATING ON TEST SET")
    exp_logger.info("=" * 60)

    best_path = os.path.join(config.logging.checkpoint_dir, "best_model.pt")
    if os.path.exists(best_path):
        exp_logger.info(f"Loading best model from {best_path}")
        trainer.load_checkpoint(best_path)

    test_metrics = evaluate_model(
        model=model,
        dataloader=test_loader,
        device=device,
        class_names=config.data.class_names,
    )

    exp_logger.save_final_metrics(test_metrics, filename="test_results.json")

    # ------------------------------------------------------------------
    # 9. Save final model
    # ------------------------------------------------------------------
    exp_logger.info("\n" + "=" * 60)
    exp_logger.info("SAVING FINAL MODEL")
    exp_logger.info("=" * 60)

    final_path = os.path.join(config.logging.checkpoint_dir, "final_model.pt")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": config.__dict__,
            "metadata": metadata,
            "test_metrics": test_metrics,
        },
        final_path,
    )

    exp_logger.info(f"Final model saved to {final_path}")
    exp_logger.info("\n" + "=" * 80)
    exp_logger.info("TRAINING COMPLETE")
    exp_logger.info("=" * 80)
    exp_logger.info(f"\nBest Val Acc: {trainer.best_val_acc:.4f}")
    exp_logger.info(f"Best Val Loss: {trainer.best_val_loss:.4f}")
    exp_logger.info(f"\nTest Accuracy: {test_metrics['accuracy']:.4f}")
    exp_logger.info(f"Macro F1: {test_metrics['macro_f1']:.4f}")
    exp_logger.info(f"Weighted F1: {test_metrics['weighted_f1']:.4f}")
    exp_logger.info(f"\nResults saved to: {config.logging.exp_dir}")
    exp_logger.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    try:
        main()
    except KeyboardInterrupt:
        print("\nTraining interrupted by user.")
    except Exception as e:
        logging.error(f"Training failed with error: {e}")
        raise
