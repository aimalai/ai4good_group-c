"""Fast 3-epoch training script for TemporalTCNModel with auxiliary supervision and OneCycleLR."""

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
from lightning.pytorch.loggers import CSVLogger, WandbLogger

repo_root = Path(__file__).resolve().parents[1]
sys.path.append(str(repo_root))

from forest_disturbance.build import MODELS, build_datamodule, build_mapping
from forest_disturbance.config import load_config, save_config
from forest_disturbance.models.lit_module import DisturbanceModule
from forest_disturbance.models.loss import RecentDisturbanceLoss

model_path = repo_root / "Malaiappan-working-folder" / "models" / "temporal_tcn.py"
spec = importlib.util.spec_from_file_location("temporal_tcn", model_path)
seq_module = importlib.util.module_from_spec(spec)
sys.modules["temporal_tcn"] = seq_module
spec.loader.exec_module(seq_module)

MODELS["temporal_tcn"] = seq_module.TemporalTCNModel


class FastTCNDisturbanceModule(DisturbanceModule):
    def __init__(self, *args, aux_weight: float = 0.25, **kwargs):
        super().__init__(*args, **kwargs)
        self.aux_weight = aux_weight

    def _shared_step(self, batch, stage):
        if stage != "train":
            return super()._shared_step(batch, stage)

        logits, s2_logits, s1_logits = self.model(batch, return_aux=True)

        main_loss = self.loss(logits, batch["target"])
        s2_loss = self.loss(s2_logits, batch["target"])
        s1_loss = self.loss(s1_logits, batch["target"])
        loss = main_loss + self.aux_weight * (s2_loss + s1_loss)

        batch_size = len(batch["sample_id"])
        self.log("train/loss", loss, on_step=True, on_epoch=True, prog_bar=True, batch_size=batch_size)
        self.log("train/main_loss", main_loss, on_step=False, on_epoch=True, batch_size=batch_size)
        return logits, loss

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
        total_steps = max(1, int(self.trainer.estimated_stepping_batches))
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=self.lr,
            total_steps=total_steps,
            pct_start=0.15,
            anneal_strategy="cos",
            div_factor=10.0,
            final_div_factor=100.0,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
            },
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("overrides", nargs="*")
    args, _ = parser.parse_known_args()

    # Load base config first so loss and evaluation parameters are properly populated
    base_cfg = load_config(str(repo_root / "configs" / "statistical_mlp.yaml"), [])
    tcn_cfg_path = repo_root / "Malaiappan-working-folder" / "configs" / "temporal_tcn.yaml"
    tcn_cfg = load_config(str(tcn_cfg_path), args.overrides)

    # Merge tcn_cfg over base_cfg while preserving base loss/evaluation settings if empty
    config = base_cfg
    for k, v in tcn_cfg.items():
        if k == "loss" and not v:
            continue
        config[k] = v

    torch.set_float32_matmul_precision("high")
    L.seed_everything(config["seed"], workers=True)

    output_dir = Path(config["output_root"]) / f"{config['run_name']}_{datetime.now():%Y%m%d-%H%M%S}"
    output_dir.mkdir(parents=True, exist_ok=True)
    save_config(config, output_dir / "config.yaml")
    print("Run folder:", output_dir)

    mapping = build_mapping(config)
    datamodule = build_datamodule(config, mapping)

    model = seq_module.TemporalTCNModel(
        num_classes=mapping.num_classes,
        **config["model"],
    )

    loss = RecentDisturbanceLoss(
        no_disturbance_id=mapping.no_disturbance_id,
        **config["loss"],
    )

    module = FastTCNDisturbanceModule(
        model,
        loss,
        mapping,
        **config["optimizer"],
        output_dir=output_dir,
        evaluation=config["evaluation"],
        aux_weight=0.25,
    )

    tc = config["trainer"]
    log_cfg = config.get("logger", {})
    if log_cfg.get("kind") == "wandb":
        logger = WandbLogger(
            project=log_cfg.get("project", "forest-disturbance-exploration"),
            entity=log_cfg.get("entity"),
            name=output_dir.name,
            save_dir=str(output_dir),
            offline=log_cfg.get("offline", False),
        )
    else:
        logger = CSVLogger(save_dir=output_dir, name="", version="")

    trainer = L.Trainer(
        accelerator=tc["accelerator"],
        devices=tc["devices"],
        precision=tc["precision"],
        max_epochs=tc["max_epochs"],
        limit_train_batches=tc["limit_train_batches"],
        gradient_clip_val=tc["gradient_clip_val"],
        default_root_dir=output_dir,
        logger=logger,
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
