import os
import base64
from dotenv import load_dotenv


load_dotenv()

ngrok_username = os.getenv("NGROK_USERNAME")
ngrok_password = os.getenv("NGROK_PASSWORD")
ngrok_baseurl = os.getenv("NGROK_BASE_URL")

credentials = base64.b64encode(
    f"{ngrok_username}:{ngrok_password}".encode()
).decode()
auth_header = {"Authorization": f"Basic {credentials}"}
