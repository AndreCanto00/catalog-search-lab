"""Public request, response and error schemas."""

from typing import Annotated, Literal, Self

from pydantic import Base64Bytes, BaseModel, ConfigDict, Field, StringConstraints, model_validator

ErrorCode = Literal[
    "invalid_request",
    "invalid_image",
    "payload_too_large",
    "model_unavailable",
    "overloaded",
    "index_unavailable",
    "not_found",
    "internal_error",
]

EXAMPLE_PNG = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
)


class SearchRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {"text": "blue ceramic table lamp", "top_k": 5},
                {"image_base64": EXAMPLE_PNG, "top_k": 5},
                {"text": "same shape in oak", "image_base64": EXAMPLE_PNG, "top_k": 5},
            ]
        },
    )

    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)] | None = None
    image_base64: Base64Bytes | None = Field(default=None, description="JPEG, PNG or WebP bytes")
    top_k: Annotated[int, Field(strict=True, ge=1, le=50)] = 10

    @model_validator(mode="after")
    def check_input(self) -> Self:
        if self.text is None and not self.image_base64:
            raise ValueError("provide text, image_base64 or both")
        return self


class ScoreComponents(BaseModel):
    vector: float = Field(description="Cosine between the fused query and the product photo")
    lexical: float = Field(description="TF-IDF cosine between the text and the description")
    rerank: float | None = Field(
        description="Orders the first 10 results of a search with text and image, if the release "
        "has a re-ranker. Null for other results. Not a probability"
    )


class Result(BaseModel):
    product_id: str
    score: float = Field(
        description="Search score. Orders the results of one request that have no rerank value; "
        "not a probability"
    )
    components: ScoreComponents
    title: str | None = Field(description="Null when product metadata is unavailable")
    product_type: str | None
    image_path: str | None


class SearchResponse(BaseModel):
    request_id: str
    model_version: str
    index_version: str
    results: list[Result]
    degraded: list[Literal["product_metadata"]] = Field(
        description="Parts of the response that are missing because a dependency failed"
    )


class ErrorDetail(BaseModel):
    code: ErrorCode
    message: str
    request_id: str


class ErrorResponse(BaseModel):
    error: ErrorDetail


class Readiness(BaseModel):
    ready: bool
    model: Literal["ready", "loading"]
    index_version: str | None
    database: Literal["ok", "unavailable"]
    refresh_error: str | None = Field(description="Why the newest activation is not being served")
