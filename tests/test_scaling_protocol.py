import json

import numpy as np
import pytest

from operia.dataset import transform
from operia.recovery_audit import frozen
from operia.scale_dataset import OUT,manifest,seal_check
from operia.scale_evaluation import bootstrap
from operia.scale_ocr import cohort


def test_seal_is_required_for_independent_generation():
    with pytest.raises(ValueError,match="seal SHA"):
        seal_check(None)


def test_v3_manifest_preserves_split_counts_boxes_and_pilot():
    expected={"train":(600,3000,360,18),"validation":(200,1000,90,12),"test":(200,1000,120,24)}
    current=set()
    for split,(originals,images,tess,paddle) in expected.items():
        rows=manifest(split)
        assert len({r["original"] for r in rows})==originals and len(rows)==images
        assert len(cohort(rows,"tesseract",split))==tess and len(cohort(rows,"paddle",split))==paddle
        hashes={r["sha256"] for r in rows}
        assert len(hashes)==images and not current & hashes
        current.update(hashes)
        key=rows[0]["original"]
        items=[r for r in rows if r["original"]==key]
        clean=next(r for r in items if r["profile"]=="clean")
        for r in items:
            assert r["values"]==clean["values"]
            assert r["evidence"]==transform(clean["evidence"],np.asarray(r["transform"]))
    _,pilot=frozen()
    assert current.isdisjoint({r["sha256"] for r in pilot.values()})


def test_independent_report_keeps_family_and_original_cluster_denominators():
    report=json.loads((OUT/"evaluation_test.json").read_text())
    assert report["pages"]==120
    assert len(report["shadow"]["methods"])==4
    assert report["shadow"]["methods"]["union"]["test"]["pages"]==24
    assert report["intervals"]["retrained_minus_historic_evidence_f1"]["family"]["clusters"]==6
    assert report["intervals"]["retrained_minus_historic_evidence_f1"]["original"]["clusters"]==24
    record=json.loads((OUT/"test_open.json").read_text())
    assert len(record["verified_seal"])==40 and record["family_ids"]==list(range(24,30))
