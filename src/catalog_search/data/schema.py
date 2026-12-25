"""Typed records for the benchmark manifest and its queries."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, StringConstraints

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
Split = Literal["train", "validation", "test"]
QuerySet = Literal["text", "image", "fusion", "text_multilingual", "fusion_incomplete"]


class Record(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ImageRef(Record):
    image_id: Text
    path: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{2}/[0-9a-f]+\.(jpg|png)$")]
    sha256: Sha256
    dhash: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{16}$")]


class Product(Record):
    """One catalog product. Query-side and gallery-side fields never overlap."""

    product_id: Annotated[str, StringConstraints(pattern=r"^[A-Z0-9]{10}$")]
    domain: Text
    product_type: Text
    split: Split
    title: Text  # query side
    title_other: Text | None  # query side, non-English title when the listing has one
    title_other_language: Text | None
    description: Text  # gallery side: English bullet points
    query_image: ImageRef
    gallery_image: ImageRef


class GalleryPhotos(Record):
    """All catalog photos of one product in protocol v3. The first one is its v1 main photo."""

    product_id: Text
    photos: tuple[ImageRef, ...]


class PhotoProduct(Record):
    """One product of protocol v4: a title in any language, no description, all its photos."""

    product_id: Annotated[str, StringConstraints(pattern=r"^[A-Z0-9]{10}$")]
    domain: Text
    product_type: Text
    title: Text
    title_language: Text
    query_image: ImageRef
    gallery_image: ImageRef  # the main photo
    other_photos: tuple[ImageRef, ...] = ()  # more gallery photos, never the query photo


class Query(Record):
    query_id: Text
    query_set: QuerySet
    split: Split
    product_id: Text  # the single relevant product
    text: Text | None = None
    image_path: Text | None = None
    slices: tuple[str, ...] = ()
