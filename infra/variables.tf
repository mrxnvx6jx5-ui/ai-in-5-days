variable "project_id" {
  description = "Personal GCP project ID for the AI in 5 Days Fitness Program Creator."
  type        = string
}

variable "region" {
  description = "Primary GCP region for Vertex AI and Cloud Run resources."
  type        = string
  default     = "us-central1"
}

variable "secret_id" {
  description = "Secret Manager secret identifier storing runtime API credentials."
  type        = string
  default     = "fitness-agent-api-key"
}

variable "service_account_id" {
  description = "Least-privilege service account ID for running the fitness agent."
  type        = string
  default     = "fitness-agent-runner"
}
