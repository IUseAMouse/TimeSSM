"""
Train a TimeSSM trunk on windows and items, on one GPU or several.

    python scripts/train_trunk.py --config configs/patched/trunk.yaml run.name=trunk
    python scripts/train_trunk.py --config ... run.name=trunk trainer.devices=3 trainer.strategy=ddp

The model is whatever `model.builder` builds. A batch of windows is scored as train_patched
scores it, a batch of items as train_graft does; `training.batch` rows are shared between the
processes of a distributed run, each drawing its own batches.

Writes <run.out>/<run.name>/{config.yaml, metrics.csv, <run.name>.ckpt}; a run whose
checkpoint exists resumes from it, and a new one starts from the averaged weights of the
checkpoint or export `run.init` names (a second phase, with its own optimizer and schedule:
`model.seq_length` is then the longest context read, `data.context` that of the usual batches
and `data.long_contexts` those of a share `data.p_long` of them). The checkpoint is Lightning's: `state_dict` holds the
averaged weights under `model.` (what the evaluation harness loads), `current_model_state`
the last ones. Every `run.eval_every` steps the averaged weights are scored on the held-out
subsets, by the first process only; `data.dev_root` names the corpus they are read in when
it is not the one trained on (an audit against a benchmark that holds them takes their series
out of a corpus, and the score would silently be that of fewer subsets).
"""

import argparse
from pathlib import Path

import pytorch_lightning as pl
import torch
from omegaconf import OmegaConf
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint, WeightAveraging
from pytorch_lightning.loggers import CSVLogger, WandbLogger
from pytorch_lightning.utilities import grad_norm
from torch.optim.swa_utils import get_ema_multi_avg_fn
from torch.utils.data import DataLoader

from timessm.conditioned import ConditionedSSM, trunk_weights
from timessm.corpus import DEV_ITEMS, WindowBatches, data_kwargs, train_subsets
from timessm.hub import _builder

from dev_eval import dev_score
from train_graft import GRAFT_DEV, dev_batches, gain, has_wandb_key, item_losses, wandb_id
from train_patched import decay_groups, raw_frame, schedule, step_loss


# What the held-out batches of items set whatever the data block of the run says: they are the
# same from one run to the next.
HELD = {"same_width": False, "p_null": 0.0, "p_smooth": 0.5, "p_mixed": 0.0, "p_chain": 0.0,
        "p_calendar": 0.0, "p_blend": 0.0, "p_copy": 0.0, "real_lags": False, "responses": 4,
        "p_driven": 0.0, "p_gate": 0.0, "p_dated": 0.0, "p_drift": 0.0, "p_recur": 0.0}


def precision(cfg) -> str:
    """training.precision: "bfloat16" (the passes of a step under that autocast and the float32
    products in TF32: every run so far), "tf32" (no autocast: float32 with products of 10 bits
    of mantissa) or "float32" (neither)."""
    p = cfg.training.get("precision", "bfloat16")
    if p not in ("bfloat16", "tf32", "float32"):
        raise ValueError(f"training.precision: {p!r}")
    return p


class Trunk(pl.LightningModule):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.save_hyperparameters({"config": OmegaConf.to_container(cfg, resolve=True)})
        self.model = _builder(cfg.model)(cfg)
        self.model.half_pass = precision(cfg) == "bfloat16"
        self.register_buffer("levels", torch.tensor(self.model.levels), persistent=False)
        self.held = None

    def training_step(self, batch, _):
        x, y, w, *item = batch
        t = self.cfg.training
        if item and isinstance(self.model, ConditionedSSM):
            loss = item_losses(self.model, x, y, w, *item, self.levels, t.context_loss,
                               t.get("context_skip", 2), relative=t.get("relative"),
                               raw=raw_frame(t))[0]
        else:
            loss = step_loss(self.model, x, y, w, self.levels, t, self.model.patch, None, *item)
        self.log("train/items" if item else "train/windows", loss)
        return loss

    def on_before_optimizer_step(self, optimizer):
        self.log("train/grad", grad_norm(self.model, 2)["grad_2.0_norm_total"])

    def validation_step(self, batch, _):
        if not self.trainer.is_global_zero:
            return
        cfg = self.cfg
        scores = dev_score(self.model, cfg.data.get("dev_root") or cfg.data.root,
                           batch=cfg.run.get("score_batch", 128))
        scores = {f"dev/{k}": v for k, v in scores.items()}
        if isinstance(self.model, ConditionedSSM):
            if self.held is None:
                # The same batches whatever the data block of the run (HELD): the items of the
                # held-out sources (dev_items; dev_unseen leaves out those a run trains on), and
                # covariates that act on their windows (dev_effects: every one acts, half with memory).
                # dev_built follows the run: the items its own data block builds on those windows.
                n = cfg.run.get("dev_batches", 16)
                seen = DEV_ITEMS if cfg.data.get("train_on_dev_items", False) else ()
                self.held = {"dev_items": dev_batches(cfg, self.model, n, p_cov_synth=0.0, **HELD),
                             "dev_unseen": dev_batches(cfg, self.model, n, [s for s in GRAFT_DEV if s not in seen],
                                                       p_cov_synth=0.0, **HELD) if seen else [],
                             "dev_effects": dev_batches(cfg, self.model, n, p_cov_synth=1.0, **HELD),
                             "dev_built": dev_batches(cfg, self.model, n, p_cov_synth=1.0, same_width=False)}
            for name, held in self.held.items():
                if held:
                    read = gain(self.model, held, self.levels, self.device)
                    scores.update({f"{name}/{k}": v for k, v in read.items()})
        self.log_dict(scores, rank_zero_only=True, batch_size=1)

    def configure_optimizers(self):
        t = self.cfg.training
        groups = decay_groups(self.model, self.model.parameters(), t.weight_decay,
                              t.get("decay_rule", "matrices"), t.get("s4d_decay"))
        opt = torch.optim.AdamW(groups, lr=t.lr)
        lr = lambda s: schedule(s, t.warmup, t.steps, t.get("schedule", "cosine"), t.get("decay", 0.2))
        return {"optimizer": opt, "lr_scheduler": {
            "scheduler": torch.optim.lr_scheduler.LambdaLR(opt, lr), "interval": "step"}}

    def train_dataloader(self):
        cfg, t, tr = self.cfg, self.cfg.training, self.trainer
        seed = cfg.run.seed + self.global_step
        data = WindowBatches(
            cfg.data.root, t.batch // tr.world_size,
            max_horizon=t.max_horizon, patch=self.model.patch,
            seed=(seed, tr.global_rank) if tr.global_rank else seed,
            names=train_subsets(cfg.data.root, multivariate=cfg.data.get("p_multi", 0) > 0,
                                dev_items=cfg.data.get("train_on_dev_items", False)),
            **{"context": self.model.input_length, **data_kwargs(cfg.data)})
        workers = cfg.data.workers // tr.world_size
        return DataLoader(data, batch_size=None, num_workers=workers, pin_memory=True,
                          prefetch_factor=4 if workers else None, persistent_workers=workers > 0)

    def val_dataloader(self):
        return [0]              # the held-out subsets are read in validation_step


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = OmegaConf.merge(OmegaConf.load(a.config), OmegaConf.from_dotlist(a.overrides))
    pl.seed_everything(cfg.run.seed)
    torch.backends.cuda.matmul.allow_tf32 = precision(cfg) != "float32"
    run = Path(cfg.run.out) / cfg.run.name
    run.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, run / "config.yaml")

    module = Trunk(cfg)
    n_params = sum(p.numel() for p in module.model.parameters())
    pl.utilities.rank_zero_info(f"{cfg.run.name}: {n_params:,} parameters")
    if cfg.model.get("max_params") and n_params > cfg.model.max_params:
        raise SystemExit(f"{n_params} parameters, above model.max_params {cfg.model.max_params}")

    t, tr, name = cfg.training, cfg.get("trainer") or {}, cfg.run.name
    loggers = [CSVLogger(run, name=None, version="")]
    if cfg.get("wandb") and cfg.wandb.get("project") and has_wandb_key():
        loggers.append(WandbLogger(
            project=cfg.wandb.project, entity=cfg.wandb.get("entity"), name=name, save_dir=run,
            id=wandb_id(run), resume="allow", tags=list(cfg.wandb.get("tags", []))))
    callbacks = [LearningRateMonitor("step"),
                 ModelCheckpoint(run, name, every_n_train_steps=cfg.run.eval_every,
                                 enable_version_counter=False)]
    if cfg.run.get("keep_every"):
        callbacks.append(ModelCheckpoint(run, name + "_{step}", save_top_k=-1,
                                         auto_insert_metric_name=False,
                                         every_n_train_steps=cfg.run.keep_every))
    if t.ema > 0:
        callbacks.append(WeightAveraging(multi_avg_fn=get_ema_multi_avg_fn(t.ema)))
    trainer = pl.Trainer(
        max_steps=t.steps, accelerator=tr.get("accelerator", "auto"),
        devices=tr.get("devices", 1), strategy=tr.get("strategy", "auto"),
        gradient_clip_val=1.0, logger=loggers, callbacks=callbacks,
        log_every_n_steps=cfg.run.get("log_every", 200), val_check_interval=cfg.run.eval_every,
        check_val_every_n_epoch=None, num_sanity_val_steps=0, use_distributed_sampler=False,
        enable_progress_bar=False, default_root_dir=run)
    last = run / f"{name}.ckpt"
    if cfg.run.get("init") and not last.exists():
        module.model.load_state_dict(trunk_weights(cfg.run.init))
    trainer.fit(module, ckpt_path=cfg.run.get("resume") or (last if last.exists() else None),
                weights_only=False)


if __name__ == "__main__":
    main()
