output "secret_resource_name" {
  description = "Full resource name of the provisioned Secret Manager secret."
  value       = google_secret_manager_secret.fitness_agent_secret.name
}

output "service_account_email" {
  description = "Email address of the least-privilege fitness agent runner service account."
  value       = google_service_account.fitness_agent_runner.email
}

output "enabled_apis" {
  description = "GCP APIs enabled for Vertex AI, Secret Manager, Cloud Trace, and Cloud Run."
  value       = sort(keys(google_project_service.required_apis))
}

output "adk_deploy_hint" {
  description = "Example ADK CLI deploy command targeting Cloud Run with the provisioned service account."
  value       = "adk deploy cloud_run --project=${var.project_id} --region=${var.region} ./agent"
}
