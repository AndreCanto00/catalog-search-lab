# Cloud cost estimate

Ceiling: 20 EUR per month. Budget alerts are set on 15 EUR, at 25, 50, 90 and 100 percent. Alerts do
not stop spending, so the plan below keeps billable resources alive only during tests.

Prices were read on 2026-12-20 and are in USD. Those marked *unconfirmed* come from search results or
third-party lists, because the official page did not show the regional value. Check them in the
pricing calculator before leaving anything running.

| Resource | Assumed price | One test day | Left running for a month |
| --- | --- | --- | --- |
| Cloud SQL `db-f1-micro`, europe-west1 | $0.018 per hour (*unconfirmed*; another list says about $8 per month) | $0.14 for 8 hours | $13 |
| Cloud SQL disk, 10 GB HDD | About $0.10 per GB-month (*assumption*) | $0.03 | $1 |
| Cloud Run, 4 vCPU and 4 GiB, billed per request, at most 1 instance | $0.000024 per vCPU-second, $0.0000025 per GiB-second (*unconfirmed for this region*) | $0.38 for 1 busy hour, before the free tier | $0 when idle |
| Artifact Registry, about 3 GB | $0.10 per GB-month (*assumption*) | $0.01 | $0.30 |
| Cloud Storage, under 0.1 GB | Under $0.01 | $0 | $0.01 |
| Secret Manager, 1 version | Under $0.10 | $0 | $0.10 |
| Cloud Build, about 15 minutes per image | Free tier expected (*assumption*) | $0 | $0 |
| Gemini 3.8 Flash, 300 calls | $0.825 input and $4.125 output per million tokens, outside the global endpoint, until 2026-12-31 | Under $1 at 400 input and 500 output tokens per call | $0 |

Estimate for one test day: under $2. Estimate if everything stays up and idle for a month: about
$15, most of it Cloud SQL. The worst case for Cloud Run is one instance busy all month, about $275.
IAM keeps the service private, but this case shows why it must be removed after the tests.

## Cleanup

```bash
infra/gcp/deploy.sh destroy-plan   # read the plan
infra/gcp/deploy.sh apply
infra/gcp/deploy.sh inventory      # only the Terraform state bucket should remain
```

The state bucket `PROJECT-tfstate` is created outside Terraform and costs under $0.01 per month.
Deleting the project removes it as well.
