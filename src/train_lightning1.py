#!/usr/bin/env python

import os
import sys
import glob
import torch
import lightning as L
from lightning.pytorch.loggers import WandbLogger

sys.path.append(os.path.join(os.path.dirname(__file__), "../"))

from src.utils.parser_args import parser
from src.utils.train_utils import (
    train_load,
    test_load,
    get_samples_steps_per_epoch,
    model_setup,
    set_gpus,
)
from src.utils.load_pretrained_models import (
    load_train_model,
    load_test_model,
)
from src.utils.callbacks import (
    get_callbacks,
    get_callbacks_eval,
)
import torch.distributed as dist
import lightning as L

class DebugCallback(L.Callback):
    def on_fit_start(self, trainer, pl_module):
        print(f"[RANK {trainer.global_rank}] on_fit_start", flush=True)

    def on_train_start(self, trainer, pl_module):
        print(f"[RANK {trainer.global_rank}] on_train_start", flush=True)

    def on_train_epoch_start(self, trainer, pl_module):
        print(f"[RANK {trainer.global_rank}] on_train_epoch_start", flush=True)

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        print(f"[RANK {trainer.global_rank}] batch_start {batch_idx}", flush=True)

    def on_before_backward(self, trainer, pl_module, loss):
        print(f"[RANK {trainer.global_rank}] before_backward", flush=True)

    def on_after_backward(self, trainer, pl_module):
        print(f"[RANK {trainer.global_rank}] after_backward", flush=True)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        print(f"[RANK {trainer.global_rank}] batch_end {batch_idx}", flush=True)

os.environ["WANDB_MODE"] = "offline"

# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------

def setup_wandb(args):
    return WandbLogger(
        project=args.wandb_projectname,
        entity=args.wandb_entity,
        name=args.wandb_displayname,
        log_model="all",
    )


def build_trainer(args, gpus, logger, training=True):
    #callbacks = get_callbacks(args) if training else get_callbacks_eval(args)

    strategy = "auto" if args.correction else "ddp" if training else None
    logger = False #JUST TEST
   


    return L.Trainer(
        #callbacks=callbacks, #to be adapted
        callbacks=[DebugCallback()],
        #callbacks=[],
        accelerator="gpu",
        #devices= "auto", 
        devices= int(os.environ.get("LOCAL_WORLD_SIZE", 1)), 
        default_root_dir=args.model_prefix,
        logger=logger,
        max_epochs=args.num_epochs if training else None,
        strategy=strategy,
        num_nodes = int(os.environ.get("SLURM_NNODES", 1)),
        limit_train_batches=args.train_batches if training else None,
        #limit_val_batches=5 if training else None,
        limit_val_batches=0, #remove later
        num_sanity_val_steps=0, #remove later
        #limit_train_batches=10, #remove later
        enable_checkpointing=False,
    )

def rprint(msg):
        print(
        f"[RANK {os.environ.get('RANK', '?')} | "
        f"LOCAL_RANK {os.environ.get('LOCAL_RANK', '?')}] {msg}",
        flush=True,
        )

def safe_len(x, name):
    try:
        return len(x)
    except Exception as e:
        return f"<len failed for {name}: {type(e).__name__}: {e}>"


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

def main():
    args = parser.parse_args()
    torch.autograd.set_detect_anomaly(False)

    training_mode = not args.predict
    args.local_rank = int(os.environ.get("LOCAL_RANK", 0))
    args.rank = int(os.environ.get("RANK", 0))
    args.local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", 1))
    args.world_size = int(os.environ.get("WORLD_SIZE", 1))   
    torch.cuda.set_device(args.local_rank)       

    # --------------------------------------------------
    # Data
    # --------------------------------------------------
    args = get_samples_steps_per_epoch(args)

    if training_mode:
        args.data_train = glob.glob(os.path.join(args.data_train[0], "*.parquet"))
        train_loader, val_loader, data_config, train_input_names = train_load(args)
    else:
        test_loaders, data_config = test_load(args)

    rprint(f"train files: {len(args.data_train)}")
    rprint(f"train_loader len: {safe_len(train_loader, 'train_loader')}")
    rprint(f"val_loader len: {safe_len(val_loader, 'val_loader')}")

    # --------------------------------------------------
    # Model & devices
    # --------------------------------------------------
    model = model_setup(args, data_config)
    gpus, dev = set_gpus(args)


    if training_mode and args.load_model_weights:
        model = load_train_model(args, dev)

    # --------------------------------------------------
    # Logger
    # --------------------------------------------------
    #wandb_logger = setup_wandb(args)
    wandb_logger = False

    # --------------------------------------------------
    # Training
    # --------------------------------------------------
    if training_mode:
        trainer = build_trainer(args, gpus, wandb_logger, training=True)
        #args.local_rank = trainer.global_rank
       
        rprint("before dist check")
        if dist.is_available() and dist.is_initialized():
            x = torch.tensor([int(args.rank)], device=torch.device("cuda", args.local_rank))
            rprint(f"before all_reduce: {x.item()}")
            dist.all_reduce(x)
            rprint(f"after all_reduce: {x.item()}")
        else:
            rprint("dist not initialized yet")
       
        trainer.fit(
            model=model,
            train_dataloaders=train_loader,
            val_dataloaders=val_loader,
        )

    # --------------------------------------------------
    # Evaluation
    # --------------------------------------------------
    if args.data_test:
        if args.load_model_weights:
            model = load_test_model(args, dev)

        trainer = build_trainer(args, gpus, wandb_logger, training=False)

        for name, get_test_loader in test_loaders.items():
            test_loader = get_test_loader()
            trainer.validate(
                model=model,
                dataloaders=test_loader,
            )


if __name__ == "__main__":
    main()
