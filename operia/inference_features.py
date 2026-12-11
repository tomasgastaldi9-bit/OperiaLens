"""Frozen feature restoration and rule selection shared by training and serving."""
import numpy as np

from operia.advanced_features import COLUMNS, transform_numeric
from operia.features import Transformer
from operia.logistic_metrics import group_candidates


def restore(table,geom,params):
    base=Transformer(**params["legacy"]).transform(table["raw"])[:,params["mask"]].astype(np.float64)
    if "geometry" not in params:
        return base
    g=params["geometry"]
    cols=[COLUMNS.index(key) for key in g["columns"]]
    return np.column_stack((base,transform_numeric(geom[:,cols],tuple(np.asarray(g[k]) for k in ("medians","means","scales")))))


def rule_choices(table):
    confidence = [r["mean_confidence"] for r in table["raw"]]
    ranking = group_candidates(table["metadata"], confidence, deterministic=True)
    return {key: options[0] for key, options in ranking.items() if len(options) == 1}


def proposal(c, engine):
    return dict(field=c["field"],value=c["value"],box=c["box"],engine=engine,
                rule_rejection=c["rule_rejection"],label_edits=c["features"]["label_edits"],
                confidence=c["features"]["mean_confidence"])
