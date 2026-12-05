"""Recipe schema + validator. Unknown keys are rejected (a silently ignored field = a wrong experiment)."""
from __future__ import annotations

import json
from pathlib import Path

REQUIRED = {"id", "hypothesis", "axis", "model", "train_on"}
ALLOWED = REQUIRED | {
    "nn_match_heads", "nn_match_rank", "nn_feed_rel",
    "train_files",      # int: number of evenly spaced train part files (train / train+val modes)
    "features",         # list[str] to use; default = all numeric non-key columns
    "addons",           # list[str]: cached feature tables to join; default []
    "drop_features",    # list[str] removed from the default set
    "params",           # dict: LightGBM params override
    "num_boost_round",  # int, default 2000 (early stopping 100)
    "seeds",            # list[int], default [0]; scores averaged
    "pos_mode",         # "none" | "const0" | "median"  (pos used as feature in train, constant at inference)
    "neg_downsample",   # float in (0,1]: keep this share of negatives in train feeds
    "only_pos_feeds",   # bool, default true for train
    "val_weight",       # float, weight of val rows in train+val mode
    "control",          # id of the control run for paired bootstrap
    "kill_test",        # str: what result closes the hypothesis
    "export_test",      # bool: write submission file
    "tiebreak",         # column used to break ties at export (default f1)
    "feature_version",  # "v0" (default) | "v1" (+global stats; val_kfold only)
    "weight_mode", "es_mode", "num_threads", "full_fit",
    "notes",
    "cb_loss", "cb_params",
    "nn_folds", "nn_epochs", "nn_batch_size", "nn_patience", "nn_lr", "nn_device",
    "nn_pretrain_files", "nn_pretrain_epochs", "nn_pretrain_ckpt", "nn_tabular",
    "nn_d", "nn_layers", "nn_heads", "nn_hist_len", "nn_cand_attn", "nn_amp", "nn_workers",
    "nn_resume", "nn_emb_in_ram", "nn_din_checkpoint", "nn_checkpoint_every", "nn_finetune_only", "nn_finetune_seed", "nn_finetune_lr",
    "nn_seed", "nn_pos_tower", "nn_recency", "nn_set_layer", "nn_score",
    "nn_ema", "nn_ema_pretrain", "nn_soup",
    "nn_input_clip", "nn_input_log", "nn_grad_clip", "nn_residual", "nn_ema_horizon", "nn_bucket",
    "nn_cascade_margin", "nn_ft_frac",
}
AXES = {"DATA", "FEATURES", "MODEL", "BLEND", "FORENSICS"}
MODELS = {"lgb_lambdarank", "lgb_xendcg", "lgb_binary"}
TRAIN_ON = {"val_kfold", "train", "train+val"}


def validate(r: dict) -> dict:
    unknown = set(r) - ALLOWED
    assert not unknown, f"unknown keys: {unknown}"
    missing = REQUIRED - set(r)
    assert not missing, f"missing keys: {missing}"
    assert r["axis"] in AXES, r["axis"]
    assert r["model"] in MODELS or (isinstance(r["model"], str) and r["model"].startswith("script:") and r["model"][7:].strip()), r["model"]
    assert r["train_on"] in TRAIN_ON, r["train_on"]
    r.setdefault("addons", [])
    assert isinstance(r["addons"], list) and all(isinstance(a, str) for a in r["addons"]), \
        "addons must be a list of strings"
    if r["train_on"] != "val_kfold":
        assert int(r.get("train_files", 0)) > 0, "train_files required for train modes"
    assert r.get("feature_version", "v0") in {"v0", "v1"}, r.get("feature_version")
    assert r.get("feature_version", "v0") == "v0" or r["train_on"] == "val_kfold", \
        "feature_version v1 is allowed only with train_on=val_kfold: ctr_tr/pos_tr stats come from train labels and would leak on train feeds"
    assert r.get("pos_mode", "none") in {"none", "const0", "median"}
    if r.get("pos_mode", "none") != "none":
        assert r["train_on"] == "train", "pos_mode only for train mode (val has no pos)"
    assert r.get("weight_mode", "none") in {"none", "inv_M"}
    assert r.get("es_mode", "inner") in {"inner", "fixed"}
    assert r.get("es_mode", "inner") != "fixed" or r["train_on"] == "val_kfold", "fixed ES is only supported in val_kfold"
    if "cb_loss" in r:
        assert r["cb_loss"] in {"YetiRank", "QueryRMSE", "Logloss"}
    if "cb_params" in r:
        assert isinstance(r["cb_params"], dict), "cb_params must be a dictionary"
    if "nn_pretrain_files" in r:
        assert type(r["nn_pretrain_files"]) is int and r["nn_pretrain_files"] > 0
        assert type(r.get("nn_pretrain_epochs")) is int and r["nn_pretrain_epochs"] > 0
        assert isinstance(r.get("nn_pretrain_ckpt"), str) and r["nn_pretrain_ckpt"].endswith('.pt')
    for key in ("nn_input_log", "nn_residual", "nn_bucket"):
        if key in r: assert type(r[key]) is bool
    for key in ("nn_input_clip", "nn_grad_clip"):
        if key in r: assert type(r[key]) in (int, float) and 0 < r[key] < float("inf")
    if "nn_ema_horizon" in r: assert type(r["nn_ema_horizon"]) in (int, float) and 0 < r["nn_ema_horizon"] <= 1 and not r.get("nn_ema", 0)
    if "nn_ema" in r: assert type(r["nn_ema"]) in (int, float) and 0 <= r["nn_ema"] < 1
    if "nn_ema_pretrain" in r: assert type(r["nn_ema_pretrain"]) is bool
    if "nn_soup" in r: assert type(r["nn_soup"]) is int and r["nn_soup"] >= 1
    if "nn_resume" in r: assert type(r["nn_resume"]) is bool
    if "nn_emb_in_ram" in r: assert type(r["nn_emb_in_ram"]) is bool
    if "nn_din_checkpoint" in r: assert type(r["nn_din_checkpoint"]) is bool
    if "nn_checkpoint_every" in r: assert type(r["nn_checkpoint_every"]) is int and r["nn_checkpoint_every"] > 0
    if "nn_finetune_only" in r: assert isinstance(r["nn_finetune_only"], str) and r["nn_finetune_only"].endswith('.pt') and "nn_pretrain_files" in r
    if "nn_finetune_seed" in r: assert type(r["nn_finetune_seed"]) is int and 0 <= r["nn_finetune_seed"] < 2**32 // 100
    if "nn_tabular" in r:
        assert type(r["nn_tabular"]) is bool
    for key in ("nn_pos_tower", "nn_recency", "nn_set_layer"):
        if key in r: assert type(r[key]) is bool
    if "nn_seed" in r: assert type(r["nn_seed"]) is int and 0 <= r["nn_seed"] < 2**32 // 100
    if "nn_score" in r: assert r["nn_score"] in {"mha", "din_mlp"}
    if "nn_ft_frac" in r: assert type(r["nn_ft_frac"]) in (int, float) and 0 < r["nn_ft_frac"] <= 1
    if "nn_cascade_margin" in r: assert type(r["nn_cascade_margin"]) is int and r["nn_cascade_margin"] >= 0 and "nn_pretrain_files" in r
    for key in ("nn_d", "nn_layers", "nn_heads", "nn_hist_len", "nn_workers"):
        if key in r: assert type(r[key]) is int and r[key] > 0
    for key in ("nn_amp", "nn_cand_attn"):
        if key in r: assert type(r[key]) is bool
    assert r.get("nn_d", 64) % r.get("nn_heads", 2) == 0
    if "nn_device" in r:
        assert r["nn_device"] in {"cpu", "xpu", "cuda", "auto"}, r["nn_device"]
    if "full_fit" in r:
        assert type(r["full_fit"]) is bool, "full_fit must be a boolean"
        assert not r["full_fit"] or r["train_on"] == "val_kfold", "full_fit requires val_kfold"
    if "num_threads" in r:
        assert type(r["num_threads"]) is int and r["num_threads"] > 0, "num_threads must be a positive integer"
    return r


def load(path: str | Path) -> dict:
    return validate(json.loads(Path(path).read_text(encoding="utf-8")))
