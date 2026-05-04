@"
# n8n Automation Setup

The real estate automation workflows (Analyze Deal, Make Offer, Book Tour)
run through n8n — a self-hosted workflow automation platform.

---

## Prerequisites

- Docker Desktop installed and running
- A Google account (Gmail, Google Calendar, Google Drive, Google Docs, Google Sheets)

---

## Step 1 — Start n8n via Docker

Run this in terminal:

    docker run -it --rm --name n8n -p 5678:5678 -v n8n_data:/home/node/.n8n n8nio/n8n

Then open http://localhost:5678 in your browser and create an account.

---

## Step 2 — Import the Workflow

1. In n8n, go to Workflows
2. Click Import
3. Select the file: n8n/real_estate_workflow.json
4. Save the workflow

---

## Step 3 — Set Up Google Credentials

The workflow uses 4 Google services. You need to connect each one.

In n8n go to Settings → Credentials → Add Credential for each:

1. Gmail OAuth2
2. Google Calendar OAuth2
3. Google Drive OAuth2
4. Google Docs OAuth2
5. Google Sheets OAuth2

For each one, click Sign in with Google and authorize access.

To set up OAuth credentials in Google Cloud:
1. Go to console.cloud.google.com
2. Create a new project
3. Enable these APIs: Gmail, Google Calendar, Google Drive, Google Docs, Google Sheets
4. Go to APIs and Services → Credentials → Create OAuth Client ID
5. Application type: Web application
6. Add authorized redirect URI: http://localhost:5678/rest/oauth2-credential/callback
7. Copy Client ID and Client Secret into n8n when creating each credential

Important: Go to APIs and Services → OAuth consent screen → Publish App
This prevents tokens from expiring every 7 days.

---

## Step 4 — Configure the Workflow

After importing, open the workflow and update these nodes:

Send a message1 (Make Offer email):
- Change the To field to your agent email address

Append row in sheet (Make Offer CRM):
- Connect to your own Google Sheet
- Create a sheet with columns: Timestamp, User Email, Property Address, City, Offer Amount

---

## Step 5 — Activate the Workflow

1. Open the workflow in n8n
2. Toggle Active switch to ON (top right)
3. The webhook URL will be: http://localhost:5678/webhook/real-estate-action

This matches the n8n_webhook_url in backend/config/realestate.yaml.

---

## How It Works

When a user clicks Analyze, Tour, or Offer in EstateAI:

1. Frontend collects user input
2. FastAPI validates and enriches the data
3. FastAPI sends POST to http://localhost:5678/webhook/real-estate-action
4. n8n receives the payload and reads the action field
5. Switch node routes to the correct workflow branch:
   - analyze_deal → Creates Google Doc → Downloads as PDF → Sends via Gmail
   - make_offer → Logs to Google Sheets → Sends notification email
   - book_tour → Creates Google Calendar event → Sends confirmation email

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| Webhook not receiving | Make sure workflow is Active and Docker is running |
| Google auth error | Reconnect credentials in Settings → Credentials |
| Token expired | Publish your OAuth app (see Step 3) |
| Wrong email received | Update Send a message1 node with your email |
"@ | Out-File -FilePath "C:\Users\HP\Desktop\agentic-rag-platform-github\n8n\README.md" -Encoding utf8