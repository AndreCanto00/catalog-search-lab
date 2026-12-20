# Walkthrough script, about 2.5 minutes

Before recording: run `make demo`, do one search to warm up, and open a terminal beside the browser.

| Time | Show | Say |
| --- | --- | --- |
| 0:00 | Demo start page | "This finds the same product from a photo, words, or both. It searches 10,000 real products." |
| 0:15 | Example "Only the back of a chair" | "The query is a detail. The catalog photo shows two whole chairs from the front, and it ranks first." |
| 0:35 | Select the second match | "I can compare any match side by side. The scores show how much came from appearance and how much from shared words." |
| 0:50 | Spanish example | "The descriptions are in English. The model handles other languages, but this is the weakest case: 36% recall at 1." |
| 1:05 | "Show each step" | "Nearly all the time is model inference. Vector search takes a third of a millisecond, so I did not write it in C++. In the cloud, the same stages are spans in Cloud Trace." |
| 1:25 | README table | "On held-out products, recall at 1 for photo plus text goes from 40 to 84 percent. Weights were locked before I used the test split." |
| 1:35 | `docs/EXPERIMENTS.md` | "Then I trained it on the catalog: 88 percent on a new test split, same speed. Two of my training ideas failed, and they are in the table." |
| 1:45 | Test `test_activation_and_rollback_under_concurrent_reads` running | "Four threads search while I activate a new index and roll back. Every response comes from exactly one version." |
| 2:05 | Failure table in the design document | "If the database goes down, search continues without names. If the model hangs, its process is replaced." |
| 2:20 | Limitations in the benchmark report | "The query photos come from the same listings, and the model may have seen some of them. The report says so." |
