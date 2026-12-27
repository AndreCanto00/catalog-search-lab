# Plan: a public demo that runs in the browser

**Status: [published](https://andrecanto00.github.io/catalog-search-lab/) on 2026-12-27 with the owner's approval.** Firefox and
phones are still untested. The results are [below](#results).

## Goal

Today, trying the project takes 5 GB and about 10 minutes. A visitor should see the main finding in 10 seconds and search with
their own photo in under a minute, without an installation.

## Decision

A static site on GitHub Pages. The photo model runs in the visitor's browser with ONNX Runtime Web, so there is no server.

| Option | Cost | Own photo | Problem |
| --- | --- | --- | --- |
| **Static site, model in the browser** | 0 | Yes, and it never leaves the device | A download of about 140 MB before the first own photo |
| Hugging Face Docker Space | [Its documentation](https://huggingface.co/docs/hub/spaces-overview) asks for a paid plan | Yes | Sleeps when unused, so the first visitor waits |
| Cloud Run | Within the 20 EUR limit only at low use | Yes | Cold start of 31 s; a public endpoint to protect |
| Static site with stored results only | 0 | No | Looks like a slide show |

The full service, with its database, releases and rollback, stays in the repository and in the README. The demo does not replace it and
must say so.

## Measured before this plan

The 8-bit photo model from [CPU runtimes](../experiments/cpu_runtime/README.md) ran in headless Chrome on an M4 Pro with
`onnxruntime-web` 1.31.1. The 14 photos had the same prepared pixels as in Python:

| Runtime | One photo | Lowest cosine with Python |
| --- | --- | --- |
| WebGPU | 27 ms, first one 685 ms | 0.9995 |
| WebAssembly, one thread | about 700 ms | 0.9995 |
| WebAssembly, several threads | about 197 ms | 0.9995 |

Several threads need two HTTP headers that GitHub Pages does not let a site set. The demo therefore uses WebGPU, and one
thread where WebGPU is missing.

| Download | Size |
| --- | --- |
| Photo model | 114 MB, 108 MB with gzip |
| Runtime | 4 to 7 MB with gzip |
| Vectors of 10,000 products, 16 bits | 15.4 MB, 13.5 MB with gzip |
| Main photos of 10,000 products | 72 MB in total, loaded only when shown |

The first plan stored the vectors in 8 bits: photo MRR on validation changes only from 0.7981 to 0.7975, but the first result
changes for 2.5% of 200 photos, so the site uses 16 bits. Exact search is enough at this size
([ADR 0002](adr/0002-encoder-index-and-fusion.md)).

GitHub Pages [allows](https://docs.github.com/en/pages/getting-started-with-github-pages/github-pages-limits) a site of 1 GB
and has a soft limit of 100 GB of traffic per month. At 140 MB for each visitor who loads the
model, that is about 700 such visitors.

## The page

1. **The finding, without the model.** Real searches from the validation split. A switch changes the index from one photo to all
   photos per product, and the visitor sees the right product lose. The results are computed in advance and the page says so.
   Next to it: the MRR of both settings, so that chosen examples do not suggest a rate.
2. **Your own photo.** A button names the download size, then loads the model with visible progress. Search covers 10,000
   products with one photo each. The page says that a product outside the catalog has no right answer.
3. **How it works.** Links to the README, the plan and the results.

It keeps the look of the [local demo](DEMO_DESIGN.md). Left out: text search, because the title model is 320 MB; accounts, analytics
and stored photos.

## Tasks

- [x] **D1** `demo/build.py` writes the site data: vectors, names, photos and the stored searches. **Accept:** a second run gives
  the same hashes, and the stored ranks equal those of `diagnose.py`.
- [x] **D2** Photo preparation in JavaScript. A browser does not resize like Pillow, so this is the main risk. **Accept:** on 200
  validation photos, the same first result as Python for at least 98%.
- [x] **D3** The page with the switch and the search. **Accept:** keyboard use, 320 px width, reduced motion, and clear messages
  for a failed download and an unreadable file.
- [ ] **D4** Checks in Chrome, Safari and Firefox, and on one phone. **Accept:** time and memory are recorded, and the page
  offers part 1 alone where the model does not run.
- [x] **D5** The owner approves, then the site is published from GitHub Actions and linked from the README. **Accept:** the public page
  works in a private window, and its photos carry the CC BY 4.0 credit.

The model file is above GitHub's limit of 100 MB for one file. The build splits it into parts, and the site data stays out of the Git
history.

## Results

Headless Chrome 159 on an M4 Pro, `demo/check.py`, random validation photos searched among 10,000 products. All values are in
[`results/demo`](../results/demo):

| | WebGPU, 200 photos | WebAssembly, 40 photos |
| --- | --- | --- |
| Same first result as the full model in Python, which the service uses | 98.5% | 97.5% |
| Same first result as the 8-bit model in Python | **97.5%** | 97.5% |
| Lowest cosine with the 8-bit model in Python | 0.9977 | 0.9984 |
| Search, p50 | 45 ms | 791 ms |

- **D2 is met against the full model and narrowly missed against the 8-bit one.** The photo preparation is not the cause: the decoded
  pixels of all 200 photos equal Pillow's, and a test shows the same for the resize. The rest is rounding in the model. The two
  Python versions agree with each other on 96% of the same photos.
- **D3:** no horizontal overflow at 1280, 768, 390 and 320 px, nor at 320 px with 200% text. Keyboard use, an unreadable file, a failed
  download with a second try, and a second visit from stored files work. There is no animation to reduce.
- **D4 is partly done.** Safari 26.5 on the same Mac works, see below. Firefox and phones were not tested.

- **D5:** the public page was tested in Chrome with an empty profile: the stored searches, the model and a search with a photo work,
  without a failed request. Loading the model took 44 s on one home connection. The site is a
  [release file](https://github.com/AndreCanto00/catalog-search-lab/releases/tag/demo-1) that a manual workflow checks and publishes.

**Safari.** The first version refused to start there. After loading, the page checks the model on one known photo, and Safari
decodes JPEG files slightly differently: 0.6 of 255 levels per color on average for that photo. This moved the check below its limit
although the model was right. The check now uses fixed pixels instead of a file.

| Safari 26.5 | WebGPU, 200 photos | WebAssembly, 40 photos |
| --- | --- | --- |
| Same first result as the full model in Python | **89.5%** | 95% |
| Right product first: Safari / full model in Python | 59% / 59% | 65% / 62.5% |
| Search, p50 | 60 ms | 804 ms |

Safari therefore misses the 98% of D2, but finds the right product as often as Python on these photos. A JPEG decoder inside the page could
close the gap; it is not worth its size here.

## Risks

- **Phones** may not have the memory for the model. Part 1 works without it.
- **Customer photos were never measured.** The search may be much worse on them than on catalog photos. The page says this,
  and the demo gives no accuracy for own photos.
- **Traffic above the limit** can make GitHub stop the site. The model loads only on request, and could move to another host.
