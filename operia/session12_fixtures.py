"""Synthetic format fixtures only. Never used as real evaluation evidence."""
import argparse
from io import BytesIO

from reportlab.lib.utils import ImageReader
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen.canvas import Canvas

from operia.dataset import SIZE,write_json
from operia.invoice_inference import MODELS_ALLOWED,inference
from operia.invoice_io import pdf_page
from operia.real_evaluation import OUT,summary

VALUES={"supplier":"Alder Office Supply","invoice_number":"INV-1001","date":"2026-01-01",
        "currency":"USD","subtotal":"25.00","tax":"2.00","total":"27.00"}
LABELS=("Supplier:","Invoice Number:","Invoice Date:","Currency:","Subtotal:","Sales Tax:","Amount Due:")


def digital(overlay=False,second=False,sparse=False):
    b=BytesIO()
    c=Canvas(b,pagesize=(760,510),invariant=1)
    c.setFont("Helvetica",18)
    for i,(field,label) in enumerate(zip(VALUES,LABELS,strict=True)):
        if sparse and i:
            break
        y=445-i*48
        if overlay:
            word=c.beginText(370,y)
            word.setTextRenderMode(3)
            word.textOut(VALUES[field])
            c.drawText(word)
        else:
            c.drawString(48,y,label)
            c.drawString(370,y,VALUES[field])
    if second:
        c.showPage()
        c.drawString(50,400,"Another page")
    c.save()
    return b.getvalue()


def scanned(native):
    with pdf_page(native) as (image,_,_):
        b=BytesIO()
        c=Canvas(b,pagesize=SIZE,invariant=1)
        c.drawImage(ImageReader(image),0,0,width=SIZE[0],height=SIZE[1])
        c.save()
        return b.getvalue()


def reference():
    fields={}
    for i,(field,value) in enumerate(VALUES.items()):
        y=510-(445-i*48)
        fields[field]=dict(status="present",value=value,
                           evidence=[[370,y-14,370+stringWidth(value,"Helvetica",18),y+4]],legibility="clear")
    return dict(supplier_group="synthetic",family_group="fixture",fields=fields)


def run(paddle=False):
    doc=digital()
    scan=scanned(doc)
    truth=reference()
    outputs={}
    for method in MODELS_ALLOWED:
        for kind,data,mode in (("digital_native",doc,"native"),("digital_ocr",doc,"ocr"),("scan_auto",scan,"auto")):
            result=inference(data,model=method,mode=mode,paddle=paddle and method=="logistic" and kind=="scan_auto")
            outputs[f"{method}/{kind}"]=dict(route=result["route"],route_reason=result["route_reason"],
                 predictions={k:f["value"] for k,f in result["fields"].items()},metrics=summary([(truth,result)]),
                 shadow_status=result["shadow"]["status"] if result["shadow"] else None)
    write_json(OUT/"fixture_routes.json",dict(scope="programmatically authored synthetic format fixtures",routes=outputs))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--paddle",action="store_true")
    run(parser.parse_args().paddle)
