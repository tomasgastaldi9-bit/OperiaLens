"""Replay the frozen Tesseract hybrid to measure end-to-end CPU cost."""
import json
import resource
from time import perf_counter

import cv2
import numpy as np
from threadpoolctl import threadpool_limits

from operia.advanced_features import derive, transform_numeric
from operia.audit_candidates import candidates
from operia.audit_ocr import Configuration, read
from operia.dataset import write_json
from operia.features import Transformer, feature_rows
from operia.logistic_metrics import group_candidates
from operia.logistic_numpy import sigmoid
from operia.ranking_experiment import choices, rule_choices
from operia.recovery_audit import OUT, archive, frozen, source_image
from operia.recovery_experiment import baseline
from operia.features import load_tables


def run():
    cv2.setNumThreads(1)
    config=Configuration(**archive("session41/training_grid.json")["winner"])
    model=archive("session06b/models.json")
    info=archive("session06b/training_grid.json")["hybrid"]
    head=model["fits"][info["name"]]
    assert head["c"]==info["c"]
    transformer=Transformer(**model["legacy_transformer"])
    numeric=head["numeric"]
    fitted=tuple(np.asarray(numeric[k]) for k in ("medians","means","scales"))
    coefficients=np.asarray(head["coefficients"])
    primary=baseline(load_tables())
    _,refs=frozen()
    output=[]
    with threadpool_limits(limits=1):
        for item in json.loads((OUT/"paddle_cohort.json").read_text()):
            key=item["id"]
            path=source_image(refs[key])
            start=perf_counter()
            ocr=read(path,config)
            proposal=candidates(ocr["tokens"])
            metadata=[dict(image_id=key,field=c["field"],value=c["value"],rule_rejection=c["rule_rejection"])
                      for c in proposal]
            raw=list(feature_rows(dict(ocr=ocr,candidates=proposal)))
            if proposal:
                templ=[dict(field=c["field"],value=c["value"],corrected_box=c["corrected_box"],
                           confidence=c["features"]["mean_confidence"]) for c in proposal]
                added=np.asarray([[row[n] if row[n] is not None else np.nan for n in numeric["columns"]]
                                    for row in derive(ocr["tokens"],templ)])
                matrix=np.column_stack((transformer.transform(raw)[:,model["legacy_mask"]],
                                        transform_numeric(added,fitted)))
                scores=sigmoid(matrix@coefficients+head["intercept"])
                selected={**choices(group_candidates(metadata,scores),info["policy"]),
                          **rule_choices(dict(metadata=metadata,raw=raw))}
                value={field:entry[2] for (_,field),entry in selected.items()}
            else:
                value={}
            elapsed=(perf_counter()-start)*1000
            output.append(dict(id=key,split=item["split"],profile=item["profile"],full_ms=elapsed,
                               archived_value_match=value=={f:c["value"] for f,c in primary[key].items()}))
    write_json(OUT/"tesseract_replay_latency.json",dict(rows=output,
                median_ms=float(np.median([r["full_ms"] for r in output])),
                p95_ms=float(np.quantile([r["full_ms"] for r in output],.95)),
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                identical=sum(r["archived_value_match"] for r in output)))


if __name__=="__main__":
    run()
