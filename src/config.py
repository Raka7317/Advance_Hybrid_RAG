
import os
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

# Read OpenAI API key
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Check whether API key exists
if not OPENAI_API_KEY:
    raise ValueError(
        "OPENAI_API_KEY is missing. Please check your .env file."
    )

print("Configuration loaded successfully!")
