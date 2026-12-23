"""Configurable LLM service supporting Gemini and Ollama."""

import os

import requests
from dotenv import load_dotenv
from google import genai
from google.genai import types


class GeminiService:
    """Generate answers using Gemini or Ollama."""

    def __init__(self) -> None:
        load_dotenv(override=True)

        self.provider = os.getenv("LLM_PROVIDER", "gemini").lower()

        if self.provider == "gemini":
            api_key = os.getenv("GEMINI_API_KEY")

            if not api_key:
                raise ValueError("GEMINI_API_KEY is missing from .env")

            self.client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(timeout=60000),
            )
            self.model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")

        elif self.provider == "ollama":
            self.ollama_url = os.getenv(
                "OLLAMA_URL", "http://localhost:11434"
            )
            self.model = os.getenv("OLLAMA_MODEL", "llama3.2")

        else:
            raise ValueError(
                "Unsupported LLM_PROVIDER. Choose 'gemini' or 'ollama'."
            )

    def generate_answer(self, prompt: str) -> str:
        """Generate an answer using the selected provider."""

        if self.provider == "gemini":
            gemini_response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
            )

            answer = gemini_response.text

        else:
            ollama_response = requests.post(
                f"{self.ollama_url.rstrip('/')}/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                },
                timeout=120,
            )
            ollama_response.raise_for_status()
            answer = ollama_response.json().get("response", "")

        if not answer:
            return "No answer was generated."

        return answer.strip()