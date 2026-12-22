# Deploying to Cloud Run (not run for this repo; it creates billable resources)

```bash
PROJECT=your-project REGION=us-east1
# Read-only identity for the service
gcloud iam service-accounts create copilot-ro --project $PROJECT
bq add-iam-policy-binding --member=serviceAccount:copilot-ro@$PROJECT.iam.gserviceaccount.com \
  --role=roles/bigquery.dataViewer $PROJECT:project_data
gcloud projects add-iam-policy-binding $PROJECT \
  --member=serviceAccount:copilot-ro@$PROJECT.iam.gserviceaccount.com --role=roles/bigquery.jobUser

gcloud run deploy copilot --source . --region $REGION --project $PROJECT \
  --service-account copilot-ro@$PROJECT.iam.gserviceaccount.com \
  --no-allow-unauthenticated --set-secrets ANTHROPIC_API_KEY=anthropic-key:latest \
  --max-instances 2
```

Swap `DuckDBWarehouse` for `BigQueryWarehouse(project, "project_data", max_bytes=1_000_000_000)` in `copilot/cli.py`.
Specs can be mounted from a Cloud Storage bucket as a Cloud Run volume at `/app/data/docs`.
The run store and audit log should move to a persistent volume or Cloud SQL / Firestore. On Cloud Run, local disk is lost when the instance stops.
