"""Bounded local document input and native PDF text routing."""
import json
import math
import subprocess
import sys
import tempfile
import unicodedata
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from time import perf_counter

import pypdfium2 as pdf
from pypdfium2 import raw
from PIL import Image, ImageOps, UnidentifiedImageError

from operia.dataset import SIZE
from operia.extraction import ALIASES

MAX_BYTES=15*1024*1024
MAX_SOURCE_PIXELS=20_000_000
MAX_SIDE=2200
MAX_PDF_POINTS=2880
MAX_CHARS=16000
FORMATS={"PNG","JPEG","TIFF"}


class DocumentError(ValueError):
    """Invalid, too large, or unsupported invoice input."""


def bounded_bytes(content):
    if isinstance(content,(bytes,bytearray)):
        data=bytes(content)
    else:
        try:
            with Path(content).open("rb") as f:
                data=f.read(MAX_BYTES+1)
        except OSError as exc:
            raise DocumentError("Cannot read input document") from exc
    if not 0<len(data)<=MAX_BYTES:
        raise DocumentError("Input exceeds the byte limit or is empty")
    return data


def image_page(data):
    try:
        with Image.open(BytesIO(data),formats=sorted(FORMATS)) as im:
            if im.width*im.height>MAX_SOURCE_PIXELS:
                raise DocumentError("Image exceeds pixel limit")
            if getattr(im,"n_frames",1)!=1:
                raise DocumentError("Exactly one image page is required")
            im.load()
            raster=ImageOps.exif_transpose(im).convert("L")
    except (UnidentifiedImageError,OSError,Image.DecompressionBombError,ValueError) as exc:
        if isinstance(exc,DocumentError):
            raise
        raise DocumentError("Corrupt or unsupported image") from exc
    raster.thumbnail((MAX_SIDE,MAX_SIDE),Image.Resampling.LANCZOS)
    return raster


def clamp_box(points,width,height):
    xs,ys=zip(*points)
    l,t,r,b=max(0,min(xs)),max(0,min(ys)),min(width,max(xs)),min(height,max(ys))
    if l>=r or t>=b:
        return None
    return [l,t,r,b]


def extract_words(textpage,position,width,height):
    size=textpage.count_chars()
    if size>MAX_CHARS:
        return [],"native_character_limit"
    tokens=[]
    word=[]
    boxes=[]
    bad=0
    missing=0

    def flush():
        if word and boxes:
            tokens.append(dict(text="".join(word),confidence=50.,box=[
                min(b[0] for b in boxes),min(b[1] for b in boxes),
                max(b[2] for b in boxes),max(b[3] for b in boxes)]))
        word.clear()
        boxes.clear()

    for i in range(size):
        value=raw.FPDFText_GetUnicode(textpage,i)
        ch=chr(value) if 0<value<=0x10ffff else "\ufffd"
        if ch.isspace():
            flush()
            continue
        if ch=="\ufffd" or unicodedata.category(ch).startswith("C"):
            bad+=1
            flush()
            continue
        try:
            x,y,r,b=textpage.get_charbox(i,loose=True)
        except pdf.PdfiumError:
            missing+=1
            flush()
            continue
        coords=clamp_box([position.to_bitmap(s,u) for s,u in ((x,y),(x,b),(r,y),(r,b))],width,height)
        if coords is None:
            missing+=1
            flush()
            continue
        if boxes:
            q=boxes[-1]
            h=max(1,q[3]-q[1])
            if abs((q[1]+q[3]-coords[1]-coords[3])/2)>.65*h or coords[0]-q[2]>.6*h or coords[2]<q[0]-h:
                flush()
        word.append(ch)
        boxes.append(coords)
    flush()
    if not tokens:
        return tokens,"missing_text_layer"
    if (bad+missing)/max(1,size)>.08:
        return tokens,"invalid_or_unboxed_characters"
    joined=" ".join(t["text"].casefold().strip(":;") for t in tokens)
    anchors=sum(label in joined for label in ALIASES)
    if len(tokens)<8 or anchors<2:
        return tokens,"sparse_or_unrecognized_text"
    return tokens,None


@contextmanager
def pdf_page(data, *, inspect_text=True):
    try:
        doc=pdf.PdfDocument(data)
    except (pdf.PdfiumError,ValueError) as exc:
        raise DocumentError("Corrupt, encrypted or unsupported PDF") from exc
    try:
        if len(doc)!=1:
            raise DocumentError("Exactly one PDF page is required")
        page=doc[0]
        w,h=page.get_size()
        if not all(math.isfinite(v) and 0<v<=MAX_PDF_POINTS for v in (w,h)):
            raise DocumentError("PDF page dimensions exceed limits")
        bmp=page.render(scale=min(2.5,MAX_SIDE/max(w,h)))
        raster=bmp.to_pil().convert("L").copy()
        if not inspect_text:
            yield raster, [], None
            return
        # A hidden OCR overlay can be useful for search but is not verified against visible evidence.
        hidden=any(raw.FPDFTextObj_GetTextRenderMode(obj) in (3,7)
                   for obj in page.get_objects(filter=[raw.FPDF_PAGEOBJ_TEXT]))
        txt=page.get_textpage()
        try:
            tokens,reason=extract_words(txt,bmp.get_posconv(page),raster.width,raster.height)
        finally:
            txt.close()
        yield raster,tokens,"hidden_text_overlay" if hidden else reason
    except (pdf.PdfiumError,OverflowError) as exc:
        raise DocumentError("PDF page cannot be rendered safely") from exc
    finally:
        doc.close()


def canonical_box(box,width,height):
    return clamp_box([(box[i]*SIZE[0]/width,box[i+1]*SIZE[1]/height) for i in (0,2)],*SIZE)


def canonical(tokens,width,height):
    output=[]
    for token in tokens:
        box=canonical_box(token["box"],width,height)
        region=canonical_box(token.get("image_box",token["box"]),width,height)
        if box and region:
            output.append({**token,"box":box,"image_box":region})
    return output


def raster_ocr(raster):
    with tempfile.TemporaryDirectory() as temp:
        path=Path(temp)/"page.png"
        raster.save(path)
        try:
            output=subprocess.run([sys.executable,"-m","operia.invoice_io","--ocr-worker",str(path)],
                                  capture_output=True,text=True,timeout=35,check=True,cwd=Path(__file__).resolve().parents[1])
        except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as exc:
            raise DocumentError("OCR failed or exceeded its deadline") from exc
        return json.loads(output.stdout)


def route(content,mode="auto",ocr=raster_ocr,*,inspect_text=True):
    if mode not in ("auto","ocr","native"):
        raise ValueError("Unknown document route")
    data=bounded_bytes(content)
    is_pdf=data.startswith(b"%PDF-")
    if is_pdf:
        with pdf_page(data,inspect_text=inspect_text) as (raster,tokens,reason):
            if reason is None and mode!="ocr":
                return dict(kind="pdf",engine="pdf_native",reason=None,raster=raster,
                            tokens=canonical(tokens,*raster.size),
                            text=" ".join(t["text"] for t in tokens))
            if mode=="native":
                return dict(kind="pdf",engine=None,reason=reason,raster=raster,tokens=[],text="")
            began=perf_counter()
            result=ocr(raster)
            return dict(kind="pdf",engine="tesseract",reason=reason,raster=raster,
                        tokens=canonical(result["tokens"],*raster.size),text=result["text"],ocr_ms=(perf_counter()-began)*1000)
    if mode=="native":
        raise DocumentError("Native extraction requires PDF")
    raster=image_page(data)
    began=perf_counter()
    result=ocr(raster)
    return dict(kind="image",engine="tesseract",reason=None,raster=raster,
                tokens=canonical(result["tokens"],*raster.size),text=result["text"],ocr_ms=(perf_counter()-began)*1000,
                ocr_angle=result.get("angle",0),ocr_matrix=result.get("matrix"))


if __name__=="__main__" and sys.argv[1:2]==["--ocr-worker"]:
    from operia.audit_ocr import Configuration,read
    config_path=Path(__file__).resolve().parents[1]/"reports/session13/ocr.json"
    config=Configuration(**json.loads(config_path.read_text()))
    print(json.dumps(read(Path(sys.argv[2]),config)))
