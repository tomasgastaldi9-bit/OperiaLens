from time import perf_counter

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from operia import number_brazil_locator
from operia.number_brazil_benchmark import fixture
from operia.number_brazil_locator import brazil_header_hint, digit_word, locate_and_read, locate_number_region
from operia.pilot import overlap
from operia.serving.api import create_app


def token(text, x, y, width, height=8, *, confidence=94):
    box = [x, y, x+width, y+height]
    return {"text": text, "box": box, "image_box": box, "confidence": confidence}


def test_danfe_locates_cell_without_reading_number():
    labels = [
        token("DANFE", 65, 23, 84),
        token("NUMERL", 52, 70, 63),
        token("SÉRIE", 505, 70, 45),
        token("CHAVE DE ACESSO", 50, 97, 124),
    ]
    kind, region = locate_number_region(labels)
    assert kind == "danfe"
    assert 115 < region[0] < 505 and 115 < region[2] < 505
    assert locate_number_region([label for label in labels if label["text"] != "SÉRIE"]) is None


def test_danfe_vertical_block_uses_main_header_instead_of_receipt():
    receipt = [
        token("Nº", 657, 13, 12), token("000.000.042", 674, 13, 54),
        token("Série", 657, 22, 28),
    ]
    main = [
        token("DANFE", 330, 42, 54), token("CHAVE DE ACESSO", 450, 59, 100),
        token("N°", 311, 76, 12), token("000.000.042", 329, 76, 61),
        token("Série", 311, 87, 30),
    ]
    kind, box = locate_number_region(receipt + main)
    assert kind == "danfe"
    assert box[0] <= 329 < 390 <= box[2] < 450
    assert box[1] <= 76 < 84 <= box[3] < 87
    assert locate_number_region(receipt + main[:-1]) is None
    assert locate_number_region(receipt + main[:2]) is None


def test_danfe_unlabeled_block_requires_series_and_key_in_expected_columns():
    receipt = [
        token("000.000.042", 650, 21, 58, 4),
        token("Série", 650, 28, 30, 4),
    ]
    main = [
        token("DANFE", 352, 51, 43, 4),
        token("CHAVE DE ACESSO", 440, 72, 40, 4),
        token("000.000.042", 346, 101, 57, 4),
        token("Série", 348, 107, 33, 4),
    ]
    kind, box = locate_number_region(receipt + main)
    assert kind == "danfe"
    assert box[0] < 346 < 403 < box[2] < 440
    assert box[1] < 101 < 105 < box[3] < 107
    assert locate_number_region(receipt + main[:-1]) is None
    assert locate_number_region(receipt + main[:1] + main[2:]) is None
    assert locate_number_region(receipt + main + [token("000.000.092", 345, 95, 57, 4)]) is None


def test_focused_danfe_requires_neighboring_notice_and_domain():
    main = [
        token("DANFE", 352, 51, 43, 4), token("000.000.042", 346, 101, 57, 4),
        token("Série", 348, 107, 33, 4), token("Consulta de autenticidade", 439, 101, 112, 4),
        token("www.nfe.fazenda.gov.br", 439, 107, 90, 4),
    ]
    assert number_brazil_locator.danfe_jpeg_hint(main)
    box = number_brazil_locator.focused_danfe_region(main)
    assert box[0] < 346 < 403 < box[2] < 439
    assert number_brazil_locator.focused_danfe_region(main[:-1]) is None
    assert number_brazil_locator.focused_danfe_region(main[:2] + main[3:]) is None
    unrelated = main[:-1] + [token("www.nfe.fazenda.gov.br", 620, 107, 90, 4)]
    assert number_brazil_locator.focused_danfe_region(unrelated) is None


def test_marked_danfe_requires_main_title_and_portal_column():
    receipt = [token("Nº", 640, 20, 12, 4), token("000.000.042", 654, 20, 62, 4), token("Série", 640, 26, 21, 4)]
    header = [token("DANFE", 345, 43, 32, 4), token("DOCUMENTO AUXILIAR", 317, 48, 88, 4)]
    number = [token("Nº", 310, 76, 14, 4), token("000.000.042", 328, 76, 62, 4), token("Série", 310, 82, 21, 4)]
    portal = [
        token("Consulta de autenticidade no portal nacional", 447, 73, 170, 4),
        token("www.nfe.fazenda.gov.br/portal", 452, 79, 120, 4),
    ]
    locate = number_brazil_locator.focused_danfe_region
    box = locate(receipt + header + number + portal, marked=True)
    assert box[0] < 328 < 390 < box[2] < 447
    assert locate(receipt + header[:1] + number + portal, marked=True) is None
    assert locate(receipt + header + number + portal[:1], marked=True) is None
    assert locate(receipt + header + number[:1] + number[2:] + portal, marked=True) is None
    assert number_brazil_locator.danfe_jpeg_hint(portal[:1])
    assert number_brazil_locator.danfe_portal_hint([token("no portal", 480, 75, 45, 4)])
    assert not number_brazil_locator.danfe_portal_hint([token("no portal", 100, 75, 45, 4)])
    assert not number_brazil_locator.danfe_portal_hint([token("no portal", 480, 180, 45, 4)])


@pytest.mark.parametrize("stop", ("NÚMERO DA DPS", "NÚMERO DO DPS"))
def test_danfse_uses_service_invoice_label_and_next_row_stop(stop):
    labels = [
        token("DANFSe", 130, 13, 68),
        token("CHAVE DE ACESSO", 48, 37, 145),
        token("NÚMERO DA NFS-e", 48, 62, 145),
        token("COMPETÊNCIA", 280, 62, 100),
        token(stop, 48, 92, 122),
    ]
    kind, region = locate_number_region(labels)
    assert kind == "danfse"
    assert 70 <= region[1] < region[3] < 92
    assert locate_number_region(labels[:-1]) is None
    labels[2]["text"] = stop
    assert locate_number_region(labels) is None


def test_tax_key_and_disjoint_digit_chunks_cannot_be_invoice_numbers():
    assert digit_word([token("000.175.331", 20, 30, 95)], "danfe", 55) == "000175331"
    for kind in ("danfe", "danfse"):
        assert digit_word([token("9" * 44, 20, 30, 210)], kind, 55) is None
        assert digit_word([token("625", 20, 30, 35), token("173", 60, 30, 35)], kind, 55) is None


def test_compact_service_header_requires_top_title_without_a_competing_danfe():
    service = token("DANFSe", 490, 12, 54)
    danfe = token("DANFE", 355, 41, 49)
    assert number_brazil_locator.service_header_hint([service])
    assert not number_brazil_locator.service_header_hint([service, danfe])
    assert not number_brazil_locator.service_header_hint([token("DANFSe", 490, 90, 54)])


def test_service_jpeg_skips_second_wide_scan_only_after_corroborating_the_compact_box(monkeypatch):
    raster = Image.new("L", (760, 1075), 255)
    compact = [15, 44, 120, 49]
    wide = [15, 44, 100, 50]
    calls = []
    current = None

    def recognize(path, *, psm, **_kwargs):
        nonlocal current
        with Image.open(path) as crop:
            current = ("wide" if crop.height > 500 else "compact", psm)
        calls.append(current)
        return {"tokens": []}

    detections = {("compact", 11): ("danfse", compact), ("wide", 6): ("danfse", wide)}
    candidate = {"value": "888", "box": [16, 45, 32, 49]}

    def reread(_raster, _kind, box, _read, *, jpeg_confirmation=False):
        return candidate if box is wide and jpeg_confirmation else None

    monkeypatch.setattr(number_brazil_locator, "recognize", recognize)
    monkeypatch.setattr(number_brazil_locator, "inspect_header", lambda _: (False, detections.get(current)))
    monkeypatch.setattr(number_brazil_locator, "reread_region", reread)
    assert locate_and_read(raster, service_header=True, jpeg_confirmation=True) == candidate
    assert calls == [("compact", 11), ("compact", 6), ("wide", 6)]

    calls.clear()
    wide[:] = [280, 55, 350, 60]
    assert locate_and_read(raster, service_header=True, jpeg_confirmation=True) == candidate
    assert calls == [("compact", 11), ("compact", 6), ("wide", 6), ("wide", 11)]


def test_service_deskew_projects_evidence_and_retries_with_the_same_deadline(monkeypatch):
    raster = Image.new("L", (760, 510), 255)
    matrix = [[1, 0, 14], [0, 1, 9], [0, 0, 1]]
    candidate = {"value": "123", "box": [20, 25, 42, 36]}
    calls = []

    def scan(image, deadline, **kwargs):
        calls.append((image, deadline, kwargs))
        return candidate if image is not raster else None

    monkeypatch.setattr(number_brazil_locator, "locate_in_raster", scan)
    assert locate_and_read(raster, jpeg_confirmation=True, deskew_matrix=matrix) == {
        "value": "123", "box": [6, 16, 28, 27],
    }
    assert len(calls) == 1 and calls[0][2]["service_header"]

    calls.clear()
    candidate["box"] = [10, 25, 42, 36]
    assert locate_and_read(raster, jpeg_confirmation=True, deskew_matrix=matrix) is None
    assert len(calls) == 2 and calls[1][0] is raster
    assert calls[0][1] == calls[1][1]


def test_uncertain_service_hint_requires_nfse_and_neighbor_together_at_the_top():
    probe = number_brazil_locator.service_header_probe_hint
    assert probe([token("NFS-e", 40, 32, 35), token("Competência", 200, 32, 80)])
    assert not probe([token("NF-e", 40, 32, 35), token("Competência", 200, 32, 80)])
    assert not probe([token("NFS-e", 40, 32, 35), token("Competência", 200, 54, 80)])
    assert not probe([token("NFS-e", 40, 140, 35), token("Competência", 200, 140, 80)])


def test_photo_band_requires_two_neighbors_with_the_same_local_slant():
    slanted = number_brazil_locator.service_row_slanted
    number = token("Número da NFS-e", 30, 48, 82)
    assert slanted([number, token("Competência", 160, 46, 74), token("Data e Hora", 335, 45, 90)])
    assert slanted([number, token("Competência", 160, 50, 74), token("Data e Hora", 335, 51, 90)])
    assert not slanted([number, token("Competência", 160, 46, 74)])
    assert not slanted([number, token("Competência", 160, 46, 74), token("Data e Hora", 335, 50, 90)])
    assert not slanted([number, token("Competência", 160, 48, 74), token("Data e Hora", 335, 48, 90)])


def test_restored_service_crop_requires_two_shared_header_misses(monkeypatch):
    raster = Image.new("L", (789, 1116), 255)
    region = [20, 48, 125, 55]
    calls = []
    existing = False

    def scan(image, psm):
        calls.append((image.width, psm))
        return []

    def inspect(_, *, restored_service=False):
        return False, ("danfse", region) if existing or restored_service else None

    def reread(image, kind, box, _, **kwargs):
        assert image.size == raster.size and kind == "danfse" and box == region
        return kwargs

    monkeypatch.setattr(number_brazil_locator, "inspect_header", inspect)
    monkeypatch.setattr(number_brazil_locator, "reread_region", reread)
    assert number_brazil_locator.reread_small_service_header(raster, scan) == {"jpeg_confirmation": True}
    assert calls == [(1578, 11), (2367, 11), (2367, 6)]

    existing = True
    calls.clear()
    assert number_brazil_locator.reread_small_service_header(raster, scan) == {"service_band": True}
    assert calls == [(1578, 11)]


def test_photo_band_is_a_bounded_fallback_for_failed_word_isolation(monkeypatch):
    raster = Image.new("L", (950, 1340), 255)
    region = [12, 39, 98, 54]
    calls = []
    isolated = False

    def reread(*args, service_band=False, jpeg_confirmation=False):
        calls.append((service_band, jpeg_confirmation))
        return None

    monkeypatch.setattr(number_brazil_locator, "recognize", lambda *args, **kwargs: {"tokens": []})
    monkeypatch.setattr(number_brazil_locator, "inspect_header", lambda _: (False, ("danfse", region)))
    monkeypatch.setattr(number_brazil_locator, "service_row_slanted", lambda _: True)
    monkeypatch.setattr(number_brazil_locator, "reread_region", reread)
    monkeypatch.setattr(number_brazil_locator, "isolate_word", lambda *args: object() if isolated else None)

    assert locate_and_read(raster, jpeg_confirmation=True, service_header=True) is None
    assert calls == [(False, False), (False, True), (True, False)]
    calls.clear()
    isolated = True
    assert locate_and_read(raster, jpeg_confirmation=True, service_header=True) is None
    assert calls == [(False, False), (False, True)]


def test_photo_wide_scan_prioritizes_block_mode_after_two_compact_misses(monkeypatch):
    raster = Image.new("L", (950, 1340), 255)
    region = [12, 39, 98, 54]
    candidate = {"value": "123", "box": [14, 44, 33, 49]}
    scans = []
    confirmed = True

    def recognize(path, *, psm, **kwargs):
        with Image.open(path) as scan:
            scans.append((scan.height > 500, psm))
        return {"tokens": []}

    def inspect(_):
        return False, ("danfse", region) if scans[-1] == (True, 6) else None

    monkeypatch.setattr(number_brazil_locator, "recognize", recognize)
    monkeypatch.setattr(number_brazil_locator, "inspect_header", inspect)
    monkeypatch.setattr(number_brazil_locator, "reread_region", lambda *args, **kwargs: candidate if confirmed else None)
    assert locate_and_read(raster, jpeg_confirmation=True, service_header=True) == candidate
    assert scans == [(False, 11), (False, 6), (True, 6)]
    scans.clear()
    confirmed = False
    assert locate_and_read(raster, jpeg_confirmation=True, service_header=True) is None
    assert scans == [(False, 11), (False, 6), (True, 6), (True, 11)]


def test_uncertain_service_probe_requires_two_service_titles_to_scan_wide(monkeypatch):
    raster = Image.new("L", (760, 1075), 255)
    calls = []

    def read(path, *, psm, **kwargs):
        with Image.open(path) as image:
            calls.append((psm, image.height))
        return {"tokens": []}

    monkeypatch.setattr(number_brazil_locator, "recognize", read)
    monkeypatch.setattr(number_brazil_locator, "inspect_header", lambda _: (False, None))

    def probe():
        return number_brazil_locator.locate_in_raster(
            raster, perf_counter() + 5, jpeg_confirmation=True, service_header=True, verify_service_header=True,
        )

    formats = iter([{"danfse"}, set()])
    monkeypatch.setattr(number_brazil_locator, "header_formats", lambda _: next(formats))
    assert probe() is None
    assert calls == [(11, 392), (6, 392)]

    calls.clear()
    formats = iter([{"danfse"}, {"danfe"}])
    assert probe() is None
    assert calls == [(11, 392), (6, 392)]

    calls.clear()
    formats = iter([{"danfse"}] * 4)
    assert probe() is None
    assert calls == [(11, 392), (6, 392), (11, 614), (6, 614)]

    calls.clear()
    formats = iter([{"danfse"}, {"danfse"}])
    monkeypatch.setattr(number_brazil_locator, "inspect_header", lambda _: (False, ("danfse", [20, 30, 42, 50])))
    monkeypatch.setattr(number_brazil_locator, "reread_region", lambda *args, **kwargs: None)
    assert probe() is None
    assert calls == [(11, 392), (6, 392)]


def test_brazil_hint_and_elapsed_budget_gate_reread():
    assert brazil_header_hint([token("_NUMERLi", 25, 35, 110)])
    assert brazil_header_hint([token("DANFSe", 25, 35, 100)])
    assert brazil_header_hint([token("CHAVE DE ACESSO_", 25, 35, 110)])
    assert not brazil_header_hint([token("Invoice number:", 25, 35, 100)])
    assert not brazil_header_hint([token("DANFE", 25, 200, 100)])
    assert locate_and_read(None, extraction_started=perf_counter()-23) is None
    assert locate_and_read(None, recovery_deadline=perf_counter()-1) is None


def test_service_page_location_rereads_before_trying_the_header(monkeypatch):
    raster = Image.new("L", (760, 1075), 255)
    box = [10, 30, 50, 42]
    candidate = {"value": "100", "box": [12, 33, 29, 39]}
    confirmed = True
    calls = []

    def reread(_raster, kind, region, _read):
        calls.append((kind, region))
        return candidate if confirmed else None

    def recognize(*args, psm, **kwargs):
        calls.append(psm)
        return {"tokens": []}

    monkeypatch.setattr(number_brazil_locator, "reread_region", reread)
    monkeypatch.setattr(number_brazil_locator, "recognize", recognize)
    assert locate_and_read(raster, service_header=True, service_page_location=box) == candidate
    assert calls == [("danfse", box)]
    calls.clear()
    confirmed = False
    assert locate_and_read(raster, service_header=True, service_page_location=box) is None
    assert calls == [("danfse", box), 11, 6, 11, 6]


def test_small_service_number_band_requires_a_visible_gap_and_margins():
    raster = Image.new("L", number_brazil_locator.SIZE, 255)
    draw = ImageDraw.Draw(raster)
    region = (20, 20, 60, 44)
    draw.rectangle((23, 22, 32, 28), fill=0)
    draw.rectangle((23, 33, 35, 43), fill=0)
    assert number_brazil_locator.isolate_word(raster, region) is None
    word, origin = number_brazil_locator.isolate_word(raster, region, service_band=True)
    assert origin == (23, 22) and word.height == 7 * 3 + 2 * number_brazil_locator.BORDER

    clipped = raster.copy()
    ImageDraw.Draw(clipped).rectangle((20, 22, 23, 28), fill=0)
    assert number_brazil_locator.isolate_word(clipped, region, service_band=True) is None

    continuous = Image.new("L", number_brazil_locator.SIZE, 255)
    continuous_ink = ImageDraw.Draw(continuous)
    for y in range(22, 40):
        x = 23 + (y % 4) * 3
        continuous_ink.line((x, y, x + 6, y), fill=0)
    assert number_brazil_locator.isolate_word(continuous, region, service_band=True) is None


def test_small_service_reread_requires_agreement_across_preprocessing(monkeypatch):
    raster = Image.new("L", number_brazil_locator.SIZE, 255)
    word = Image.new("L", (64, 56), 224)
    ImageDraw.Draw(word).rectangle((17, 19, 40, 38), fill=0)
    monkeypatch.setattr(number_brazil_locator, "isolate_word", lambda *args, **kwargs: (word, (23, 22)))
    attempts = []

    def read(image, psm):
        attempts.append((image, psm))
        return [token("123" if psm == 7 else "128", 17, 19, 24)]

    assert number_brazil_locator.reread_region(raster, "danfse", (20, 20, 60, 44), read, service_band=True) is None
    assert [psm for _, psm in attempts] == [7, 10]
    assert attempts[0][0] is word
    assert attempts[1][0].getextrema() == (0, 255)


def test_jpeg_confirmation_requires_agreement_and_keeps_the_original_box(monkeypatch):
    raster = Image.new("L", (760, 510), 255)
    word = Image.new("L", (185, 55), 244)
    monkeypatch.setattr(number_brazil_locator, "isolate_word", lambda *_: (word, (150, 70)))
    first = token("625173", 16, 16, 80, 22)
    reads = {7: [first], 8: [token("'625173", 16, 16, 80, 22)], 10: [first]}

    def read(image, psm):
        if psm == 10:
            assert set(image.getextrema()) <= {0, 255}
        return reads[psm]

    assert number_brazil_locator.reread_region(raster, "danfe", None, read) is None
    result = number_brazil_locator.reread_region(raster, "danfe", None, read, jpeg_confirmation=True)
    assert result["value"] == "625173" and result["box"][:2] == [150, 70]
    reads[8] = [token("625179", 16, 16, 80, 22)]
    assert number_brazil_locator.reread_region(raster, "danfe", None, read, jpeg_confirmation=True) is None


def test_agreeing_header_skips_only_the_extra_search_and_reuses_word_reads(monkeypatch):
    raster = Image.new("L", (760, 1075), 255)
    word = Image.new("L", (185, 55), 244)
    region = [146, 32, 180, 38]
    good = token("000.047.012", 16, 16, 80, 22)
    monkeypatch.setattr(number_brazil_locator, "inspect_header", lambda _: (False, ("danfe", region)))
    monkeypatch.setattr(number_brazil_locator, "isolate_word", lambda *_: (word, (150, 70)))
    calls = []
    reads = {11: [], 6: [], 7: [good], 8: [good], 10: [good]}

    def read(_path, *, psm, **_kwargs):
        calls.append(psm)
        return {"tokens": reads[psm]}

    monkeypatch.setattr(number_brazil_locator, "recognize", read)
    result = locate_and_read(raster, jpeg_confirmation=True, page_location=region)
    assert result["value"] == "000047012"
    assert calls == [11, 7, 8]

    calls.clear()
    reads[8] = []
    result = locate_and_read(raster, jpeg_confirmation=True, page_location=region)
    assert result["value"] == "000047012"
    assert calls == [11, 7, 8, 6, 10]


def test_focused_jpeg_requires_two_overlapping_rereads_without_a_conflicting_number(monkeypatch):
    raster = Image.new("L", (760, 510), 255)
    word = Image.new("L", (185, 55), 244)
    monkeypatch.setattr(number_brazil_locator, "isolate_word", lambda *_: (word, (150, 70)))
    weak = token("000.047,012", 16, 16, 80, 22, confidence=46)
    good = token("000.047.012", 16, 16, 80, 22, confidence=88)
    conflict = token("000.047.019", 16, 16, 80, 22, confidence=88)

    def reread(tokens):
        reads = iter(tokens)
        return number_brazil_locator.reread_region(
            raster, "danfe", None, lambda *_: next(reads), jpeg_confirmation=True, focused_danfe=True,
        )

    result = reread([[weak], [], [good], [good]])
    assert result["value"] == "000047012" and result["box"][:2] == [150, 70]
    assert reread([[weak], [], [good], [conflict]]) is None
    assert reread([[weak], [conflict], [good], [good]]) is None
    assert reread([[weak], [], [good], [token("000.047.012", 104, 16, 52, 22)]]) is None


def test_brazil_pilot_is_opt_in_and_fills_only_the_number(monkeypatch):
    auth = "brazil-synthetic-integration-token"
    monkeypatch.setenv("OPERIA_API_TOKEN", auth)
    monkeypatch.setenv("OPERIA_WORKERS", "1")
    samples = [fixture(kind, 0, "clean") for kind in ("danfe", "danfse")]
    headers = {"Authorization": f"Bearer {auth}", "Content-Type": "image/png"}
    baseline = []
    monkeypatch.delenv("OPERIA_REVIEW_NUMBER_BRAZIL", raising=False)
    with TestClient(create_app()) as client:
        assert client.get("/ready").json()["number_brazil_recovery"] is False
        for image, _ in samples:
            response = client.post("/v1/extract?route=ocr", content=image, headers=headers)
            assert response.status_code == 200
            fields = response.json()["fields"]
            assert fields["invoice_number"]["value"] is None
            baseline.append(fields)

    monkeypatch.setenv("OPERIA_REVIEW_NUMBER_BRAZIL", "1")
    with TestClient(create_app()) as client:
        assert client.get("/ready").json()["number_brazil_recovery"] is True
        for (image, truth), previous in zip(samples, baseline, strict=True):
            response = client.post("/v1/extract?route=ocr", content=image, headers=headers)
            assert response.status_code == 200
            fields = response.json()["fields"]
            number = fields["invoice_number"]
            assert number["value"] == truth["number"] and overlap(number["evidence_box"], truth["box"])
            assert number["state"] == "review_required"
            assert all(fields[name] == value for name, value in previous.items() if name != "invoice_number")
