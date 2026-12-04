import os
from dotenv import load_dotenv
from google import genai

def main():
    # Load environment variables
    load_dotenv()

    # Read API key and model
    api_key = os.getenv("GEMINI_API_KEY")
    model = os.getenv("GEMINI_MODEL")

    if not api_key:
        raise ValueError("Gemini API key not found!")

    # Initialize Gemini
    client = genai.Client(api_key=api_key)

    # Send request
    response = client.models.generate_content(
        model=model,
        contents="Hello Gemini! Introduce yourself."
    )

    print(response.text)


if __name__ == "__main__":
    main()