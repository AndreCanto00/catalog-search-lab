# Keyless deployment from one GitHub repository. Disabled until a repository exists.
locals {
  federated = var.github_repository != "" ? 1 : 0
}

resource "google_iam_workload_identity_pool" "github" {
  count                     = local.federated
  workload_identity_pool_id = "github"
}

resource "google_iam_workload_identity_pool_provider" "github" {
  count                              = local.federated
  workload_identity_pool_id          = google_iam_workload_identity_pool.github[0].workload_identity_pool_id
  workload_identity_pool_provider_id = "github"
  attribute_mapping = {
    "google.subject"       = "assertion.sub"
    "attribute.repository" = "assertion.repository"
  }
  attribute_condition = "assertion.repository == '${var.github_repository}' && assertion.ref == 'refs/heads/main'"
  oidc {
    issuer_uri = "https://token.actions.githubusercontent.com"
  }
}

resource "google_service_account" "deployer" {
  count        = local.federated
  account_id   = "catalog-search-deploy"
  display_name = "GitHub Actions deployment"
}

resource "google_service_account_iam_member" "github_is_deployer" {
  count              = local.federated
  service_account_id = google_service_account.deployer[0].name
  role               = "roles/iam.workloadIdentityUser"
  member             = "principalSet://iam.googleapis.com/${google_iam_workload_identity_pool.github[0].name}/attribute.repository/${var.github_repository}"
}

# Enough to push an image and release a new revision. Infrastructure changes stay with the owner.
resource "google_project_iam_member" "deployer" {
  for_each = local.federated == 1 ? toset([
    "roles/artifactregistry.writer",
    "roles/run.developer",
  ]) : toset([])
  project = var.project_id
  role    = each.value
  member  = google_service_account.deployer[0].member
}

resource "google_service_account_iam_member" "deployer_uses_runtime" {
  count              = local.federated
  service_account_id = google_service_account.runtime.name
  role               = "roles/iam.serviceAccountUser"
  member             = google_service_account.deployer[0].member
}
