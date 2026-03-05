import os
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()

print(os.getenv("GOOGLE_API_KEY"))

genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

print([m.name for m in genai.list_models()])