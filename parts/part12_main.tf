# Example only, not applied. See Part 12.
terraform {
  required_providers {
    google = { source = "hashicorp/google", version = "~> 8.0" }
  }
  backend "gcs" { prefix = "taxi-duration" } # shared state; the bucket is given at `init`
}

variable "project" { type = string }
variable "repository_id" { type = string } # GitHub's numeric id: a name can be re-registered
variable "region" {
  type    = string
  default = "us-central1"
}

provider "google" {
  project = var.project
  region  = var.region
}

resource "google_artifact_registry_repository" "ml" {
  repository_id = "ml"
  location      = var.region
  format        = "DOCKER"
}

resource "google_service_account" "runtime" { # who the service runs as: no roles at all
  account_id = "taxi-duration-run"
}

resource "google_service_account" "deployer" { # who GitHub Actions becomes
  account_id = "taxi-duration-deploy"
}

resource "google_cloud_run_v2_service" "api" {
  name     = "taxi-duration"
  location = var.region

  template {
    service_account = google_service_account.runtime.email
    scaling {
      min_instance_count = 0
      max_instance_count = 5
    }
    containers {
      image = "us-docker.pkg.dev/cloudrun/container/hello" # a placeholder, for the first apply
    }
  }

  lifecycle { # the deploy workflow owns these; without this, `apply` would undo a release
    ignore_changes = [template[0].containers[0].image, traffic, client, client_version]
  }
}

resource "google_iam_workload_identity_pool" "github" {
  workload_identity_pool_id = "github"
}

resource "google_iam_workload_identity_pool_provider" "github" {
  workload_identity_pool_id          = google_iam_workload_identity_pool.github.workload_identity_pool_id
  workload_identity_pool_provider_id = "taxi-repo"
  attribute_mapping = {
    "google.subject"          = "assertion.sub"
    "attribute.repository_id" = "assertion.repository_id"
  }
  attribute_condition = "assertion.repository_id == '${var.repository_id}' && assertion.ref == 'refs/heads/main'"
  oidc { issuer_uri = "https://token.actions.githubusercontent.com" }
}

resource "google_service_account_iam_member" "github_is_deployer" {
  service_account_id = google_service_account.deployer.name
  role               = "roles/iam.workloadIdentityUser"
  member             = "principalSet://iam.googleapis.com/${google_iam_workload_identity_pool.github.name}/attribute.repository_id/${var.repository_id}"
}

resource "google_cloud_run_v2_service_iam_member" "deployer" {
  for_each = toset(["roles/run.developer", "roles/run.invoker"]) # deploy, and call for smoke tests
  name     = google_cloud_run_v2_service.api.name
  location = var.region
  role     = each.value
  member   = google_service_account.deployer.member
}

resource "google_artifact_registry_repository_iam_member" "push" {
  repository = google_artifact_registry_repository.ml.name
  location   = var.region
  role       = "roles/artifactregistry.writer"
  member     = google_service_account.deployer.member
}

resource "google_service_account_iam_member" "act_as_runtime" {
  service_account_id = google_service_account.runtime.name
  role               = "roles/iam.serviceAccountUser"
  member             = google_service_account.deployer.member
}
# Not shown: the model bucket and the deployer's read access to it.
