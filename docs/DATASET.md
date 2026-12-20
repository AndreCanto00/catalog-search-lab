# Dataset

## Source and license

[Amazon Berkeley Objects (ABO)](https://registry.opendata.aws/amazon-berkeley-objects/), read from
`https://amazon-berkeley-objects.s3.us-east-1.amazonaws.com` on 2026-12-20. The bucket's `README.md`
and `LICENSE-CC-BY-4.0.txt` state the Creative Commons Attribution 4.0 International license
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).

Required credit:

- Data, including all images: Amazon.com.
- Dataset, archives and benchmark sets: Matthieu Guillaumin, Thomas Dideriksen, Kenan Deng,
  Himanshu Arora (Amazon.com), Jasmine Collins and Jitendra Malik (UC Berkeley).

Changes made here: products were filtered, variants were collapsed, bullet points were joined and
cut to 1,000 characters. Amazon.com and UC Berkeley do not endorse this project.

## What may be stored where

| Artifact | Location | Reason |
| --- | --- | --- |
| Manifest and queries (titles, bullet points, IDs, hashes) | Git, `benchmark/` | Allowed by CC BY 4.0 with the credit above; 3 MB compressed. |
| Images and raw metadata | `data/`, ignored by Git | Size. Recreated and verified by the download command. |
| Embeddings and indexes | `artifacts/`, ignored by Git | Derived data. Private bucket in the cloud. |

## Selection

`src/catalog_search/data/abo.py` applies these rules to all 147,702 listings:

1. Skip phone cases, which are 44% of listings and share one product shape.
2. Require an English title, English bullet points, a main photo and a second photo.
3. Join listings that share a product ID, a photo or an English title, and keep one per group.
   Size and color variants often share photos, so keeping several would mark correct answers wrong.
4. Order by a seeded hash and keep the first 10,000 products whose photos all differ in SHA-256.

`benchmark/data_report.json` has the count for each rejection reason. Products with only one photo
are rejected, because they cannot supply distinct query and gallery photos.

## Protocol v1

| Side | Fields |
| --- | --- |
| Query | Title, first secondary photo, non-English title when present |
| Gallery | Main photo, English bullet points |

No field is on both sides. Titles are repeated verbatim in the bullet points of 85 products; the
`title_in_description` slice reports them separately. Splits are disjoint by product: 2,009 train,
3,001 validation, 4,990 test. Each split is searched only against its own gallery. Each query has
exactly one relevant product, so a near-identical product from another brand counts as an error.

Query sets: `text`, `image`, `fusion`, `text_multilingual`, and `fusion_incomplete`, where one input
is missing. Slices were fixed before any result was computed: `lookalike`,
`color_or_shape_variant`, `sparse_title`, `near_identical_photo`, `title_in_description`.

## Protocol v2: a second, untouched test split

The v1 test split has been used to report results, so it cannot judge a new model choice fairly.
`src/catalog_search/data/holdout.py` continues the same fixed product order with the same rules, over
listings that v1 never used: 5,000 test products and 6,237 more training products. No product, photo
or title is shared with v1, and a test checks this. The files are in `benchmark/v2/`.

Model choices use v1 train and validation. The v2 test split is embedded once, after the model and its
settings are committed. It was frozen before any other encoder was compared.

## Protocol v3: several catalog photos

`benchmark/v3` keeps the products and queries of v1 and lists every other photo of each listing for the gallery: 45,674
photos for 10,000 products. It leaves out the query photo, 203 photos that look almost the same as it, and photos that
two products share. A test checks this. It served one experiment, which
[did not help](../experiments/gallery_photos/README.md), so the service does not use it.

## Reproduce

```bash
uv run python -m catalog_search.data.abo   # also part of `make data`
uv run python -m catalog_search.data.holdout   # protocol v2
```

The command downloads about 280 MB. It resumes after an interruption, checks S3 checksums and fails
if its result differs from the committed manifest.
