import os
import sys
from pyngrok import ngrok, conf

# Start ngrok first (optional but nice UX)
token = os.environ.get("NGROK_AUTHTOKEN")
region = os.environ.get("NGROK_REGION", "au")
port = int(os.environ.get("PORT", "8080"))

if token:
    ngrok.set_auth_token(token)
conf.get_default().region = region

public_url = ngrok.connect(port, "http").public_url if token else None
if public_url:
    print(f"\n🌐 Public URL: {public_url}\n")

# Run the Flask app via waitress
from app import app  # noqa: E402
from waitress import serve

print(f"➡️  Serving on 0.0.0.0:{port}")
serve(app, host="0.0.0.0", port=port)
