from operia.number_brazil_locator import digit_word, locate_number_region


def token(text, x, y, width, height=8):
    box = [x, y, x+width, y+height]
    return {"text": text, "box": box, "image_box": box, "confidence": 94}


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


def test_danfse_uses_service_invoice_label_and_next_row_stop():
    labels = [
        token("DANFSe", 130, 13, 68),
        token("CHAVE DE ACESSO", 48, 37, 145),
        token("NÚMERO DA NFS-e", 48, 62, 145),
        token("COMPETÊNCIA", 280, 62, 100),
        token("NÚMERO DA DPS", 48, 92, 122),
    ]
    kind, region = locate_number_region(labels)
    assert kind == "danfse"
    assert 70 <= region[1] < region[3] < 92
    assert locate_number_region(labels[:-1]) is None
    labels[2]["text"] = "NÚMERO DA DPS"
    assert locate_number_region(labels) is None


def test_tax_key_and_disjoint_digit_chunks_cannot_be_invoice_numbers():
    assert digit_word([token("000.175.331", 20, 30, 95)], "danfe", 55) == "000175331"
    for kind in ("danfe", "danfse"):
        assert digit_word([token("9" * 44, 20, 30, 210)], kind, 55) is None
        assert digit_word([token("625", 20, 30, 35), token("173", 60, 30, 35)], kind, 55) is None
