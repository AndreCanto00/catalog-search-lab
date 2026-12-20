# Cloud cost estimate

Ceiling: 20 EUR per month. Budget alerts are set on 15 EUR, at 25, 50, 90 and 100 percent. Alerts do
not stop spending, so the plan below keeps billable resources alive only during tests.

Prices are in USD, read on 2026-12-20 from the Cloud Billing catalog API for europe-west1. The Gemini
price comes from its pricing page.

| Resource | Assumed price | One test day | Left running for a month |
| --- | --- | --- | --- |
| Cloud SQL `db-f1-micro` | $0.0105 per hour, plus up to $0.01 per hour for its IP address | $0.16 for 8 hours | $15 |
| Cloud SQL disk, 10 GB HDD | $0.09 per GiB-month | $0.03 | $1 |
| Cloud Run, 4 vCPU and 4 GiB, billed per request, at most 1 instance | $0.000024 per vCPU-second, $0.0000025 per GiB-second | $0.38 for 1 busy hour | $0 when idle |
| Artifact Registry, about 3 GB | $0.10 per GiB-month after 0.5 GiB | $0.01 | $0.25 |
| Cloud Storage, under 0.1 GB | Under $0.01 | $0 | $0.01 |
| Secret Manager, 1 version | 6 versions free, then $0.06 each per month | $0 | $0 |
| Cloud Build, 6 minutes per image on 2 vCPUs | 2,500 minutes free per month, then $0.006 | $0 | $0 |
| Cloud Trace, at most 9 spans per search | 2.5 million spans free per month, then $0.20 per million | $0 | $0 |
| Cloud Monitoring, OTLP metrics | $0.06 per million samples | $0 | Under $0.10 |
| Cloud Logging | 50 GiB free per month, then $0.50 per GiB | $0 | $0 |
| Gemini 3.8 Flash | $0.825 input and $4.125 output per million tokens, outside the global endpoint, until 2026-12-31 | $0.11 for all runs, from reported tokens | $0 |

Estimate for one test day: under $2. Estimate if everything stays up and idle for a month: about
$17, most of it Cloud SQL. That is close to the ceiling, so remove it after the tests. The worst case for Cloud Run is one instance busy all month, about $275.
IAM keeps the service private, but this case shows why it must be removed after the tests.

## Cleanup

```bash
infra/gcp/deploy.sh destroy-plan   # read the plan
infra/gcp/deploy.sh apply
infra/gcp/deploy.sh inventory      # shows what remains
```

Cloud Build creates two buckets outside Terraform, `PROJECT_cloudbuild` and one ending in
`cloudbuild-logs`. Remove them with `gcloud storage rm -r`. The plan also removes the budget and its
alerts. On 2026-12-20 all of this was done twice, and only the state bucket remained. The second test ran from 19:33
to 21:27 UTC: base plan with the budget, three image builds, Cloud SQL, the service and a temporary job for
`experiments/batching/threads.py`, removed with `gcloud run jobs delete`. Estimated from the prices above: under $1.
The spend that billing reports is read in the console later.

The state bucket `PROJECT-tfstate` is created outside Terraform and costs under $0.01 per month.
Deleting the project removes it as well.
