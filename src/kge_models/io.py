"""Local store/load_model pair for the vendored engine -- mirrors dicee's
static_funcs.store/load_model contract exactly (same model.pt/configuration.json/
report.json/entity_to_idx.csv/relation_to_idx.csv shape) so evaluation/evaluator.py
needs only a one-branch change to load either engine's runs. See
kge_models/base.py's module docstring for what's and isn't ported.
"""
import json
import os

import pandas as pd
import torch

from .models import initialize_model


def store(model, run_dir: str) -> None:
    torch.save(model.state_dict(), os.path.join(run_dir, "model.pt"))


def load_model(run_dir: str):
    """Same return shape as dicee.static_funcs.load_model:
    (model, (entity_to_idx, relation_to_idx))."""
    weights = torch.load(os.path.join(run_dir, "model.pt"), torch.device('cpu'))
    with open(os.path.join(run_dir, "configuration.json")) as f:
        configs = json.load(f)
    with open(os.path.join(run_dir, "report.json")) as f:
        report = json.load(f)
    configs["num_entities"] = report["num_entities"]
    configs["num_relations"] = report["num_relations"]

    model = initialize_model(configs)
    model.load_state_dict(weights)
    for p in model.parameters():
        p.requires_grad = False
    model.eval()

    entity_to_idx = {v["entity"]: k for k, v in
                     pd.read_csv(os.path.join(run_dir, "entity_to_idx.csv"), index_col=0,
                                dtype={'entity': str}).to_dict(orient='index').items()}
    relation_to_idx = {v["relation"]: k for k, v in
                       pd.read_csv(os.path.join(run_dir, "relation_to_idx.csv"), index_col=0,
                                  dtype={'relation': str}).to_dict(orient='index').items()}
    return model, (entity_to_idx, relation_to_idx)
