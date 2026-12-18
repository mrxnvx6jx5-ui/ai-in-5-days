terraform {
  required_version = ">= 1.5.0"

  required_providers {
    google = {
      source  = "hashicorp/google"
      version = ">= 5.30.0"
    }
  }
}

provider "google" {
  project = var.project_id
  region  = var.region
}

locals {
  required_apis = toset([
    "aiplatform.googleapis.com",
    "secretmanager.googleapis.com",
    "cloudtrace.googleapis.com",
    "logging.googleapis.com",
    "run.googleapis.com",
  ])

  runner_project_roles = toset([
    "roles/aiplatform.user",
    "roles/cloudtrace.agent",
    "roles/logging.logWriter",
  ])
}

resource "google_project_service" "required_apis" {
  for_each           = local.required_apis
  project            = var.project_id
  service            = each.value
  disable_on_destroy = false
}

resource "google_secret_manager_secret" "fitness_agent_secret" {
  project   = var.project_id
  secret_id = var.secret_id

  replication {
    auto {}
  }

  labels = {
    app       = "fitness-program-creator"
    track     = "concierge-agents"
    data_tier = "synthetic"
  }

  depends_on = [google_project_service.required_apis]
}

resource "google_service_account" "fitness_agent_runner" {
  project      = var.project_id
  account_id   = var.service_account_id
  display_name = "Personal Fitness Program Creator Runner"
  description  = "Least-privilege runtime identity for the ADK fitness agent."
}

resource "google_project_iam_member" "runner_roles" {
  for_each = local.runner_project_roles
  project  = var.project_id
  role     = each.value
  member   = "serviceAccount:${google_service_account.fitness_agent_runner.email}"

  depends_on = [google_project_service.required_apis]
}

resource "google_secret_manager_secret_iam_member" "runner_secret_accessor" {
  project   = var.project_id
  secret_id = google_secret_manager_secret.fitness_agent_secret.secret_id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.fitness_agent_runner.email}"
}
