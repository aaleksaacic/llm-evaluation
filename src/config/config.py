import os
from dotenv import load_dotenv


load_dotenv()


class Config:
    def __init__(self):
        self.username = os.getenv("NGROK_USERNAME")
        self.password = os.getenv("NGROK_PASSWORD")
        self.base_url = os.getenv("NGROK_BASE_URL")


cfg = Config()