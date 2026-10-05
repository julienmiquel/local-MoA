#!/bin/bash

ENDPOINT="aiplatform.googleapis.com"
LOCATION_ID="global"
PROJECT_ID="${GOOGLE_CLOUD_PROJECT:-your-gcp-project}"
MODEL_ID="claude-fable-5"
METHOD="streamRawPredict"

cat << 'REQ' > request.json
{
    "anthropic_version": "vertex-2023-10-16",
    "stream": true,
    "max_tokens": 512,
    "messages": [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "Hello! Introduce yourself briefly and tell me what you are capable of."
                }
            ]
        }
    ]
}
REQ

TOKEN=$(gcloud auth print-access-token 2>/dev/null)

echo "Sending request to: https://${ENDPOINT}/v1/projects/${PROJECT_ID}/locations/${LOCATION_ID}/publishers/anthropic/models/${MODEL_ID}:${METHOD}"

curl -s -X POST \
  -H "Authorization: Bearer ${TOKEN}" \
  -H "Content-Type: application/json; charset=utf-8" \
  -d @request.json \
  "https://${ENDPOINT}/v1/projects/${PROJECT_ID}/locations/${LOCATION_ID}/publishers/anthropic/models/${MODEL_ID}:${METHOD}"

echo ""
