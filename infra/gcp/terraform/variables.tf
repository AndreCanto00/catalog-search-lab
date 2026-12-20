variable "project_id" {
  type = string
}

variable "billing_account" {
  type = string
}

variable "region" {
  type = string
}

variable "budget_eur" {
  type = number
  validation {
    condition     = var.budget_eur > 0 && var.budget_eur < 20
    error_message = "The budget must stay below the project ceiling of 20 EUR per month."
  }
}

variable "image" {
  description = "Image digest to run. Empty until the first image is built; then the service, its job and the database are created."
  type        = string
  default     = ""
}

variable "invoker" {
  description = "Account that may call the private service."
  type        = string
}

variable "github_repository" {
  description = "owner/name allowed to deploy through workload identity federation. Empty disables it."
  type        = string
  default     = ""
}
