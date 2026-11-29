import os
from dotenv import load_dotenv


load_dotenv()


class Config:
    def __init__(self):
        self.username = os.getenv("USERNAME")
        self.password = os.getenv("PASSWORD")
        self.base_url = os.getenv("BASE_URL")


config = Config()