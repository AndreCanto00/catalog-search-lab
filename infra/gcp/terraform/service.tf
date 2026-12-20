locals {
  deployed = var.image != "" ? 1 : 0
}

resource "google_service_account" "runtime" {
  account_id   = "catalog-search-run"
  display_name = "Catalog search service"
  depends_on   = [google_project_service.enabled]
}

resource "google_storage_bucket_iam_member" "runtime_reads_artifacts" {
  bucket = google_storage_bucket.artifacts.name
  role   = "roles/storage.objectViewer"
  member = google_service_account.runtime.member
}

resource "google_project_iam_member" "runtime_connects_to_sql" {
  project = var.project_id
  role    = "roles/cloudsql.client"
  member  = google_service_account.runtime.member
}

resource "google_project_iam_member" "runtime_writes_telemetry" {
  project = var.project_id
  role    = "roles/telemetry.writer"
  member  = google_service_account.runtime.member
}

resource "google_sql_database_instance" "registry" {
  count               = local.deployed
  name                = "catalog-search"
  region              = var.region
  database_version    = "POSTGRES_16"
  deletion_protection = false

  settings {
    tier                        = "db-f1-micro"
    edition                     = "ENTERPRISE"
    availability_type           = "ZONAL"
    disk_size                   = 10
    disk_type                   = "PD_HDD"
    disk_autoresize             = false
    connector_enforcement       = "REQUIRED"
    deletion_protection_enabled = false
    backup_configuration {
      enabled = false # the registry can be rebuilt from the artifacts
    }
    ip_configuration {
      ipv4_enabled = true # reachable only through the IAM-checked connector: no networks listed
      ssl_mode     = "ENCRYPTED_ONLY"
    }
  }
  depends_on = [google_project_service.enabled]
}

resource "google_sql_database" "catalog" {
  count    = local.deployed
  name     = "catalog"
  instance = google_sql_database_instance.registry[0].name
  # PostgreSQL refuses to drop a database or role in use; deleting the instance removes both.
  deletion_policy = "ABANDON"
}

# Ephemeral and write-only values never reach the Terraform state.
ephemeral "random_password" "database" {
  length  = 32
  special = false
}

resource "google_sql_user" "service" {
  count               = local.deployed
  name                = "catalog"
  instance            = google_sql_database_instance.registry[0].name
  password_wo         = ephemeral.random_password.database.result
  password_wo_version = 1
  deletion_policy     = "ABANDON"
}

resource "google_secret_manager_secret" "database_url" {
  count     = local.deployed
  secret_id = "catalog-database-url"
  replication {
    auto {}
  }
  depends_on = [google_project_service.enabled]
}

resource "google_secret_manager_secret_version" "database_url" {
  count  = local.deployed
  secret = google_secret_manager_secret.database_url[0].id
  secret_data_wo = join("", [
    "postgresql://catalog:${ephemeral.random_password.database.result}@localhost/catalog",
    "?host=/cloudsql/${google_sql_database_instance.registry[0].connection_name}",
  ])
  secret_data_wo_version = 1
}

resource "google_secret_manager_secret_iam_member" "runtime_reads_database_url" {
  count     = local.deployed
  secret_id = google_secret_manager_secret.database_url[0].id
  role      = "roles/secretmanager.secretAccessor"
  member    = google_service_account.runtime.member
}

resource "google_cloud_run_v2_service" "search" {
  count               = local.deployed
  name                = "catalog-search"
  location            = var.region
  deletion_protection = false
  ingress             = "INGRESS_TRAFFIC_ALL" # every request still needs IAM permission

  template {
    service_account                  = google_service_account.runtime.email
    timeout                          = "60s"
    max_instance_request_concurrency = 8
    scaling {
      min_instance_count = 0
      max_instance_count = 1 # cost limit
    }
    containers {
      image = var.image
      resources {
        limits            = { cpu = "4", memory = "4Gi" }
        cpu_idle          = true
        startup_cpu_boost = true
      }
      dynamic "env" {
        for_each = local.environment
        content {
          name  = env.key
          value = env.value
        }
      }
      env {
        name = "CATALOG_DATABASE_URL"
        value_source {
          secret_key_ref {
            secret  = google_secret_manager_secret.database_url[0].secret_id
            version = "latest"
          }
        }
      }
      startup_probe {
        http_get {
          path = "/startupz" # ready, or nothing has been activated yet
        }
        period_seconds    = 2
        failure_threshold = 60
      }
      volume_mounts {
        name       = "artifacts"
        mount_path = "/artifacts"
      }
      volume_mounts {
        name       = "cloudsql"
        mount_path = "/cloudsql"
      }
    }
    volumes {
      name = "artifacts"
      gcs {
        bucket    = google_storage_bucket.artifacts.name
        read_only = true
      }
    }
    volumes {
      name = "cloudsql"
      cloud_sql_instance {
        instances = [google_sql_database_instance.registry[0].connection_name]
      }
    }
  }
  depends_on = [
    google_secret_manager_secret_iam_member.runtime_reads_database_url,
    google_secret_manager_secret_version.database_url,
    google_sql_user.service,
  ]
}

resource "google_cloud_run_v2_service_iam_member" "invoker" {
  count    = local.deployed
  name     = google_cloud_run_v2_service.search[0].name
  location = var.region
  role     = "roles/run.invoker"
  member   = "user:${var.invoker}"
}

# Operator commands: migrate, promote VERSION, rollback, status.
resource "google_cloud_run_v2_job" "operator" {
  count               = local.deployed
  name                = "catalog-operator"
  location            = var.region
  deletion_protection = false

  template {
    template {
      service_account = google_service_account.runtime.email
      timeout         = "600s"
      max_retries     = 0
      containers {
        image   = var.image
        command = ["catalog-search"]
        args    = ["status"]
        resources {
          limits = { cpu = "1", memory = "1Gi" }
        }
        dynamic "env" {
          for_each = local.environment
          content {
            name  = env.key
            value = env.value
          }
        }
        env {
          name = "CATALOG_DATABASE_URL"
          value_source {
            secret_key_ref {
              secret  = google_secret_manager_secret.database_url[0].secret_id
              version = "latest"
            }
          }
        }
        volume_mounts {
          name       = "artifacts"
          mount_path = "/artifacts"
        }
        volume_mounts {
          name       = "cloudsql"
          mount_path = "/cloudsql"
        }
      }
      volumes {
        name = "artifacts"
        gcs {
          bucket    = google_storage_bucket.artifacts.name
          read_only = true
        }
      }
      volumes {
        name = "cloudsql"
        cloud_sql_instance {
          instances = [google_sql_database_instance.registry[0].connection_name]
        }
      }
    }
  }
  depends_on = [
    google_secret_manager_secret_iam_member.runtime_reads_database_url,
    google_secret_manager_secret_version.database_url,
    google_sql_user.service,
  ]
}

locals {
  environment = {
    CATALOG_ENVIRONMENT      = "cloud"
    CATALOG_GCP_PROJECT      = var.project_id
    CATALOG_GCP_REGION       = var.region
    CATALOG_TELEMETRY_EXPORT = "true"
    CATALOG_ARTIFACT_DIR     = "/artifacts"
    CATALOG_MODEL_DEVICE     = "cpu"
    CATALOG_MODEL_THREADS    = "4" # the container sees more cores than its limit of 4
  }
}

output "registry" {
  value = local.registry
}

output "artifact_bucket" {
  value = google_storage_bucket.artifacts.name
}

output "service_url" {
  value = one(google_cloud_run_v2_service.search[*].uri)
}
