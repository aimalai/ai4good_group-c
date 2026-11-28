"""Matched 10-epoch training script for S2-only L-TAE ablation."""

import argparse
import importlib.util
import os
import sys
from datetime import datetime
from pathlib import Path

os.environ.setdefault("DISFOR_DATA_ROOT", "/zfs/ai4good/datasets/forest_disturbance")

import lightning as L
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger

# Resolve repo root defensively (parent containing forest_disturbance/)
script_path = Path(__file__).resolve()
ablation_dir = script_path.parents[1]
repo_root = next(
    (p for p in script_path.parents if (p / "forest_disturbance").is_dir()),
    script_path.parents[3],
)
sys.path.insert(0, str(repo_root))

from forest_disturbance.build import build_datamodule, build_mapping
from forest_disturbance.config import load_config, save_config
from forest_disturbance.models.lit_module import DisturbanceModule
from forest_disturbance.models.loss import RecentDisturbanceLoss

# Load S2-only L-TAE model from inside Malaiappan-working-folder/dual_ltae_s2_ablation/models/
model_path = ablation_dir / "models" / "ltae_s2_only.py"
spec = importlib.util.spec_from_file_location("ltae_s2_only", model_path)
ltae_module = importlib.util.module_from_spec(spec)
sys.modules["ltae_s2_only"] = ltae_module
spec.loader.exec_module(ltae_module)


class LTAES2DisturbanceModule(DisturbanceModule):
    """Uses exact parent DisturbanceModule train/val/eval steps + Dual L-TAE LR schedule."""

    def __init__(self, *args, eta_min=3e-6, **kwargs):
        super().__init__(*args, **kwargs)
        self.eta_min = eta_min

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
        max_epochs = max(1, int(self.trainer.max_epochs))
        if max_epochs == 1:
            return optimizer

        # Exact Dual L-TAE schedule: Epoch 1 warm-up, then cosine decay
        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=0.10,
            end_factor=1.0,
            total_iters=1,
        )
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, max_epochs - 1),
            eta_min=self.eta_min,
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup, cosine],
            milestones=[1],
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
            },
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    # Load prof's base config so official loss, seed, and operational CUSUM evaluator match exactly
    config = load_config(str(repo_root / "configs" / "statistical_mlp.yaml"), args.overrides)

    config["model"] = {
        "name": "ltae_s2_only_ablation",
        "s2_dim": 128,
        "s2_heads": 8,
        "fusion_dim": 512,
        "dropout": 0.10,
        "s2_acquisition_dropout": 0.20,
    }

    output_dir = (
        Path(config["output_root"])
        / f"{config['run_name']}_{datetime.now():%Y%m%d-%H%M%S}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    save_config(config, output_dir / "config.yaml")
    print("Run folder:", output_dir)

    torch.set_float32_matmul_precision("high")
    L.seed_everything(config["seed"], workers=True)

    mapping = build_mapping(config)
    datamodule = build_datamodule(config, mapping)

    model = ltae_module.SingleLTAES2(num_classes=mapping.num_classes)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {trainable:,}")
    print("Foundation-model parameters: 0 (S2-only ablation)")

    loss = RecentDisturbanceLoss(
        no_disturbance_id=mapping.no_disturbance_id,
        **config["loss"],
    )

    module = LTAES2DisturbanceModule(
        model,
        loss,
        mapping,
        **config["optimizer"],
        output_dir=output_dir,
        evaluation=config["evaluation"],
        eta_min=3e-6,
    )

    tc = config["trainer"]
    trainer = L.Trainer(
        accelerator=tc["accelerator"],
        devices=tc["devices"],
        precision=tc["precision"],
        max_epochs=tc["max_epochs"],
        limit_train_batches=tc["limit_train_batches"],
        gradient_clip_val=1.0,
        default_root_dir=output_dir,
        logger=CSVLogger(save_dir=output_dir, name="", version=""),
        callbacks=[
            ModelCheckpoint(
                dirpath=output_dir / "checkpoints",
                save_top_k=0,
                save_last=True,
            )
        ],
    )

    trainer.fit(module, datamodule=datamodule)


if __name__ == "__main__":
    main()
