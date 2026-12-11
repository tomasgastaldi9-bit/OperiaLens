"""Pin the official public OCR and VLM files used in the CPU experiment."""
import argparse
import json
from pathlib import Path

from operia.dataset import write_json
from operia.layoutlm_checkpoint import ORIGIN, checksum, download, read_url
from operia.recovery_audit import OUT

CACHE = Path("data/session10_assets")
SOURCES = {
    "det": ("PaddlePaddle/PP-OCRv5_mobile_det","0d63e78e2b680928f6b1747d76a08db6e645efb7",
            ("README.md","inference.json","inference.pdiparams","inference.yml")),
    "rec": ("PaddlePaddle/en_PP-OCRv5_mobile_rec","267c36e24c331595590fe7bd72bde2436fd286f2",
            ("README.md","inference.json","inference.pdiparams","inference.yml")),
    "vlm": ("HuggingFaceTB/SmolVLM-256M-Instruct","d039ab0d4b9311b617e8ffec1d06c8464364aeb3",
            ("README.md","config.json","generation_config.json","model.safetensors","tokenizer.json",
             "tokenizer_config.json","special_tokens_map.json","preprocessor_config.json",
             "processor_config.json","chat_template.json","added_tokens.json","vocab.json","merges.txt")),
}


def get(key):
    repo, rev, required = SOURCES[key]
    root = CACHE/key
    pin = OUT/f"{key}_checkpoint.json"
    if pin.exists():
        record = json.loads(pin.read_text())
        assert (record["repo"],record["revision"],set(record["files"])) == (repo,rev,set(required))
    else:
        metadata = read_url(f"{ORIGIN}/api/models/{repo}/revision/{rev}?blobs=true")
        assert metadata["sha"] == rev
        card = metadata["cardData"]
        assert card["license"] == "apache-2.0"
        known = {f["rfilename"]:f for f in metadata["siblings"]}
        record = dict(repo=repo,revision=rev,card_license=card["license"],datasets=card.get("datasets",[]),files={})
        for name in required:
            file=known[name]
            record["files"][name] = dict(bytes=file["size"],sha256=file.get("lfs",{}).get("sha256"))
            if name.endswith((".safetensors",".pdiparams")) and not record["files"][name]["sha256"]:
                raise ValueError(f"Missing authoritative weight digest: {name}")
    for name,expected in record["files"].items():
        path=root/name
        if path.exists():
            actual=checksum(path)
            if expected["sha256"] and actual != expected["sha256"]:
                raise ValueError(f"Asset digest mismatch: {path}")
        else:
            actual=download(f"{ORIGIN}/{repo}/resolve/{rev}/{name}",path,expected["sha256"])
        assert path.stat().st_size == expected["bytes"]
        expected["sha256"]=actual
    write_json(pin,record)
    return root


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("asset",choices=tuple(SOURCES))
    print(get(parser.parse_args().asset))
