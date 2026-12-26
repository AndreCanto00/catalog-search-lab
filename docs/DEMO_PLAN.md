# Plan: a public demo that runs in the browser

**Status: proposed on 2026-12-26. Nothing is published.** Publishing needs the owner's approval.

## Goal

Today, trying the project takes 5 GB and about 10 minutes. A visitor should see the main finding in 10 seconds and search with
their own photo in under a minute, without an installation.

## Decision

A static site on GitHub Pages. The photo model runs in the visitor's browser with ONNX Runtime Web, so there is no server.

| Option | Cost | Own photo | Problem |
| --- | --- | --- | --- |
| **Static site, model in the browser** | 0 | Yes, and it never leaves the device | A download of about 130 MB before the first own photo |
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
| Vectors of 10,000 products, 8 bits | 7.7 MB, computed from their shape |
| Main photos of 10,000 products | 72 MB in total, loaded only when shown |

Vectors in 8 bits change photo MRR on validation from 0.7981 to 0.7975 with exact search. Exact search is enough at this size
([ADR 0002](adr/0002-encoder-index-and-fusion.md)).

GitHub Pages [allows](https://docs.github.com/en/pages/getting-started-with-github-pages/github-pages-limits) a site of 1 GB
and has a soft limit of 100 GB of traffic per month. At 130 MB for each visitor who loads the
model, that is about 750 such visitors.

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

- [ ] **D1** `export_demo.py` writes the site data: vectors, names, photos and the stored searches. **Accept:** a second run gives
  the same hashes, and the stored ranks equal those of `diagnose.py`.
- [ ] **D2** Photo preparation in JavaScript. A browser does not resize like Pillow, so this is the main risk. **Accept:** on 200
  validation photos, the same first result as Python for at least 98%.
- [ ] **D3** The page with the switch and the search. **Accept:** keyboard use, 320 px width, reduced motion, and clear messages
  for a failed download and an unreadable file.
- [ ] **D4** Checks in Chrome, Safari and Firefox, and on one phone. **Accept:** time and memory are recorded, and the page
  offers part 1 alone where the model does not run.
- [ ] **D5** The owner approves, then the site is published from GitHub Actions and linked from the README. **Accept:** the public page
  works in a private window, and its photos carry the CC BY 4.0 credit.

The model file is above GitHub's limit of 100 MB for one file. The build splits it into parts, and the site data stays out of the Git
history.

## Risks

- **Phones** may not have the memory for the model. Part 1 works without it.
- **Customer photos were never measured.** The search may be much worse on them than on catalog photos. The page says this,
  and the demo gives no accuracy for own photos.
- **Traffic above the limit** can make GitHub stop the site. The model loads only on request, and could move to another host.
