"""Notebook-independent, review-only invoice inference and evidence contract."""
import json
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from operia.advanced_features import COLUMNS,derive
from operia.audit_candidates import candidates
from operia.dataset import FIELDS,SIZE
from operia.features import feature_rows
from operia.invoice_io import DocumentError,canonical,route
from operia.logistic_metrics import choose,group_candidates
from operia.logistic_numpy import sigmoid
from operia.inference_features import proposal, restore, rule_choices

SOURCE="fb81718d2a892ae0f41986bc934781972b29a2ca"
MODELS=Path(__file__).resolve().parents[1]/"reports/session11/frozen_models"
REPO=Path(__file__).resolve().parents[1]
MODELS_ALLOWED=("historic_hybrid","logistic","xgboost")
BRAZIL_RECOVERY_CUTOFF = 4.6


@lru_cache(maxsize=3)
def artifacts(method):
    if method=="historic_hybrid":
        prior=json.loads((REPO/"reports/session06b/models.json").read_text())
        picked=json.loads((REPO/"reports/session06b/training_grid.json").read_text())["hybrid"]
        h=prior["fits"][picked["name"]]
        return dict(legacy=prior["legacy_transformer"],mask=prior["legacy_mask"],geometry=h["numeric"]),picked["policy"],h
    params=json.loads((MODELS/f"{method}_transform.json").read_text())
    policy=json.loads((MODELS/"policies.json").read_text())[method]["policy"]
    return params,policy,joblib.load(MODELS/f"{method}.joblib")


def ranked(tokens,proposed,method):
    transform,policy,head=artifacts(method)
    if not proposed:
        return {},{},policy
    raw=list(feature_rows(dict(ocr=dict(tokens=tokens),candidates=proposed)))
    meta=[dict(image_id="invoice",field=p["field"],value=p["value"],rule_rejection=p["rule_rejection"])
          for p in proposed]
    extracted=[dict(field=p["field"],value=p["value"],corrected_box=p["corrected_box"],
                    confidence=p["features"]["mean_confidence"]) for p in proposed]
    geometry=np.asarray([[np.nan if row[k] is None else row[k] for k in COLUMNS] for row in derive(tokens,extracted)])
    table=dict(raw=raw,metadata=meta)
    with threadpool_limits(limits=1):
        x=restore(table,geometry,transform)
        y=(sigmoid(x@np.asarray(head["coefficients"])+head["intercept"]) if method=="historic_hybrid"
           else head.predict_proba(x)[:,1])
    return group_candidates(meta,y),rule_choices(table) if method!="xgboost" else {},policy


def shadow(raster):
    from operia.recovery_experiment import paddle_candidates

    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        image=folder/"page.png"
        raster.save(image)
        from operia.dataset import digest
        request=folder/"request.json"
        output=folder/"ocr.json"
        request.write_text(json.dumps([dict(id="invoice",profile="real",split="shadow",path=str(image),sha256=digest(image))]))
        try:
            subprocess.run([str(REPO/"runtimes/paddle/.venv/bin/python"),str(REPO/"runtimes/paddle/ocr_runner.py"),
                            str(request),str(output)],cwd=REPO,timeout=90,check=True,capture_output=True)
        except (OSError,subprocess.SubprocessError) as exc:
            raise DocumentError("Shadow OCR worker failed") from exc
        p=json.loads(output.read_text())["rows"][0]
        p["tokens"]=canonical(p["tokens"],*raster.size)
        return paddle_candidates(p),p["text"]


def inference(content,*,model="logistic",mode="auto",paddle=False,inspect_text=True,date_reread=False,
              number_agreement=False,number_label_review=False,number_header_review=False,number_role_guard=True,
              number_reference_guard=True,number_locale_rules=True,number_brazil_review=False,
              number_brazil_jpeg_confirmation=True):
    if model not in MODELS_ALLOWED:
        raise ValueError("Unknown frozen model")
    start=perf_counter()
    recovery_deadline = start + BRAZIL_RECOVERY_CUTOFF if number_brazil_review else None
    doc=route(content,mode,inspect_text=inspect_text)
    route_ms=(perf_counter()-start)*1000
    tokens=doc["tokens"]
    proposed=candidates(tokens)
    ranking,rules,policy=ranked(tokens,proposed,model)
    fields={}
    for field in FIELDS:
        key=("invoice",field)
        ordered=ranking.get(key)
        selected=rules.get(key)
        rule=selected is not None
        if not rule:
            selected=choose(ordered,policy["threshold"],policy["margin"])
        reason=None
        if selected is None:
            if not doc["engine"]:
                reason=doc["reason"]
            elif not ordered:
                reason="no_candidate"
            elif ordered[0][0]<policy["threshold"]:
                reason="score_below_threshold"
            else:
                reason="competing_values"
        fields[field]=dict(value=selected[2] if selected else None,
            evidence_box=proposed[selected[1]]["box"] if selected else None,
            engine=doc["engine"],model=model,model_version=SOURCE,
            confidence=None if rule or selected is None else selected[0],
            confidence_kind="uncalibrated_model_score" if selected and not rule else None,
            decision_source="rule" if rule else "model" if selected else None,
            state="review_required" if selected else "abstained",abstention_reason=reason)
    date_field = fields["date"]
    if date_reread and doc["engine"] == "tesseract" and date_field["value"] is None:
        from operia.date_reread import confirmed_date
        from operia.header_policy_experiment import supplemental_headers

        baseline = {name: (fields[name]["value"], fields[name]["evidence_box"])
                    for name in ("invoice_number", "date")}
        suggestion = supplemental_headers(tokens, baseline)["date"]
        (value, box), _ = confirmed_date(baseline["date"], suggestion, doc["raster"])
        if value is not None:
            date_field.update(value=value, evidence_box=box, decision_source="rule",
                              state="review_required", abstention_reason=None)
    pool=[proposal(p,doc["engine"]) for p in proposed]
    number_field = fields["invoice_number"]
    from operia.number_role_evidence import competing_number_evidence, number_role_conflict

    competing = []
    localized = None
    if number_role_guard and doc["engine"] == "tesseract":
        competing = competing_number_evidence(tokens, include_reference=number_reference_guard)
    if number_locale_rules and doc["engine"] == "tesseract":
        from operia.number_localized import localized_number_evidence

        localized, local_competitors = localized_number_evidence(tokens)
        if number_role_guard:
            competing.extend(local_competitors)
    conflict = number_role_conflict(number_field["value"], number_field["evidence_box"], competing)
    if conflict:
        number_field.update(value=None, evidence_box=None, confidence=None, confidence_kind=None,
                            decision_source=None, state="abstained", abstention_reason=conflict)
    if (localized and number_field["value"] is None
            and not number_role_conflict(localized["value"], localized["box"], competing)):
        number_field.update(value=localized["value"], evidence_box=localized["box"],
                            decision_source="rule", state="review_required", abstention_reason=None)
    if number_agreement and doc["engine"] == "tesseract" and number_field["value"] is None:
        from operia.ml_v4_candidates import agree, build_pool

        candidates_by_field, _, _ = build_pool(
            {"fields": fields, "candidates": pool}, doc, fields=("invoice_number",)
        )
        suggestion = agree(candidates_by_field["invoice_number"])
        if suggestion and not number_role_conflict(suggestion["value"], suggestion["box"], competing):
            number_field.update(value=suggestion["value"], evidence_box=suggestion["box"],
                                decision_source="rule", state="review_required", abstention_reason=None)
    if ((number_label_review or number_header_review) and doc["kind"] == "image"
            and doc["engine"] == "tesseract" and number_field["value"] is None):
        from operia.number_label_review import LABEL_FOUND, number_label_reason

        reason = number_label_reason(tokens, doc["raster"])
        if reason and number_label_review and not conflict:
            number_field["abstention_reason"] = reason
        if number_header_review and reason == LABEL_FOUND:
            from operia.number_header_review import header_review_suggestion

            suggestion = header_review_suggestion(doc["raster"], extraction_started=start,
                                                  recovery_deadline=recovery_deadline,
                                                  number_role_guard=number_role_guard,
                                                  number_reference_guard=number_reference_guard,
                                                  number_locale_rules=number_locale_rules)
            if suggestion and not number_role_conflict(suggestion["value"], suggestion["box"], competing):
                number_field.update(value=suggestion["value"], evidence_box=suggestion["box"],
                                    decision_source="rule", state="review_required", abstention_reason=None)
    if number_brazil_review and doc["engine"] == "tesseract" and number_field["value"] is None:
        from operia.number_brazil_locator import (
            brazil_header_hint, danfe_jpeg_hint, danfe_portal_hint, locate_and_read, locate_number_region, service_header_hint,
            header_formats, service_header_probe_hint,
        )

        jpeg = number_brazil_jpeg_confirmation and content.startswith(b"\xff\xd8\xff")
        header_hint = brazil_header_hint(tokens)
        portal_hint = (jpeg or header_hint) and danfe_portal_hint(tokens)
        if header_hint or portal_hint or (jpeg and danfe_jpeg_hint(tokens)):
            service_header = header_hint and service_header_hint(tokens)
            service_pdf = service_header and doc["kind"] == "pdf"
            page_region = locate_number_region(tokens) if header_hint and (portal_hint or service_pdf) else None
            deskew_matrix = None
            probe_service = False
            small_service_header = False
            if jpeg and header_hint and abs(doc.get("ocr_angle", 0)) < 2:
                width, height = doc["raster"].size
                small_service_header = (width <= 850 and 1.25 <= height / width <= 1.65
                                        and (header_formats(tokens) == {"danfse"} or service_header_probe_hint(tokens)))
            if jpeg and header_hint and abs(doc.get("ocr_angle", 0)) >= 2:
                corrected_tokens = [{**token, "image_box": token["box"]} for token in tokens]
                if service_header_hint(corrected_tokens):
                    deskew_matrix = doc.get("ocr_matrix")
                elif service_header_probe_hint(corrected_tokens):
                    deskew_matrix = doc.get("ocr_matrix")
                    probe_service = True
            suggestion = locate_and_read(
                doc["raster"], extraction_started=start,
                jpeg_confirmation=jpeg, focused_only=not header_hint, marked_first=portal_hint,
                page_location=page_region[1] if page_region and page_region[0] == "danfe" else None,
                service_page_location=page_region[1] if service_pdf and page_region and page_region[0] == "danfse" else None,
                service_header=service_header, recovery_deadline=recovery_deadline,
                deskew_matrix=deskew_matrix,
                probe_service=probe_service, small_service_header=small_service_header,
            )
            if suggestion and not number_role_conflict(suggestion["value"], suggestion["box"], competing):
                number_field.update(value=suggestion["value"], evidence_box=suggestion["box"],
                                    decision_source="rule", state="review_required", abstention_reason=None)
    main_ms=(perf_counter()-start)*1000
    shadow_result=None
    if paddle:
        from operia.recovery_experiment import deduplicate

        began=perf_counter()
        try:
            alternate,shadow_text=shadow(doc["raster"])
            shadow_result=dict(status="ok",text=shadow_text,candidates=alternate,union=deduplicate([*pool,*alternate]))
        except DocumentError:
            shadow_result=dict(status="unavailable",candidates=[],union=deduplicate(pool))
        shadow_result["latency_ms"]=(perf_counter()-began)*1000
    return dict(contract_version=1,document_kind=doc["kind"],route=doc["engine"],route_reason=doc["reason"],
        coordinates=dict(origin="top_left",width=SIZE[0],height=SIZE[1]),fields=fields,candidates=pool,
        review_required=True,model_version=SOURCE,latency_ms=(perf_counter()-start)*1000,
        primary_latency_ms=main_ms,route_ms=route_ms,ocr_ms=doc.get("ocr_ms"),shadow=shadow_result,ocr_text=doc["text"])
