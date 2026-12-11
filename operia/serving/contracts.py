"""Public API models. Document traces are internal to the inference pipeline."""
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Money = Annotated[str, StringConstraints(pattern=r"^-?\d+\.\d{2}$")]
Score = Annotated[float, Field(ge=0, le=1)]
Engine = Literal["tesseract", "pdf_native"]


class ExtractOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    route: Literal["ocr", "native"] = "ocr"
    shadow: bool = False


class Coordinates(BaseModel):
    origin: Literal["top_left"]
    width: Literal[760]
    height: Literal[510]


class ExtractedField[Value](BaseModel):
    value: Value | None
    evidence_box: tuple[float, float, float, float] | None
    engine: Engine
    model_version: str
    confidence: Score | None
    confidence_kind: Literal["uncalibrated_model_score"] | None
    decision_source: Literal["rule", "model"] | None
    state: Literal["review_required", "abstained"]
    abstention_reason: str | None

    @model_validator(mode="after")
    def validate_review(self):
        if self.state == "abstained":
            if self.value is not None or self.evidence_box is not None or not self.abstention_reason:
                raise ValueError("Invalid abstention")
        elif self.value is None or self.evidence_box is None or self.abstention_reason is not None:
            raise ValueError("Review requires value and evidence")
        if self.evidence_box is not None:
            x0, y0, x1, y1 = self.evidence_box
            if not (0 <= x0 < x1 <= 760 and 0 <= y0 < y1 <= 510):
                raise ValueError("Evidence outside page")
        if (self.confidence is None) != (self.confidence_kind is None):
            raise ValueError("Missing confidence semantics")
        return self


class InvoiceFields(BaseModel):
    supplier: ExtractedField[str]
    invoice_number: ExtractedField[str]
    date: ExtractedField[Annotated[str, StringConstraints(pattern=r"^\d{4}-\d{2}-\d{2}$")]]
    currency: ExtractedField[Literal["USD", "EUR"]]
    subtotal: ExtractedField[Money]
    tax: ExtractedField[Money]
    total: ExtractedField[Money]


class Extraction(BaseModel):
    request_id: str
    contract_version: Literal[1] = 1
    document_kind: Literal["pdf", "image"]
    coordinates: Coordinates
    engine: Engine
    model_version: str
    review_required: Literal[True]
    fields: InvoiceFields
