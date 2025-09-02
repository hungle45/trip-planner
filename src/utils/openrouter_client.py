"""
OpenRouter API client for accessing multiple LLM models
"""

import os
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam
from typing import List, Dict, Iterable


class OpenRouterClient:
    """Client for interacting with OpenRouter API"""

    def __init__(self):
        self.api_key = os.getenv("OPENROUTER_API_KEY")
        if not self.api_key:
            raise ValueError("OPENROUTER_API_KEY not found in environment variables")

        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=self.api_key,
            default_headers={
                "HTTP-Referer": os.getenv("YOUR_SITE_URL", "http://localhost:8000"),
                "X-Title": os.getenv("YOUR_SITE_NAME", "Weekend Trip Planner"),
            },
        )

    def test_connection(self) -> bool:
        """Test connection to OpenRouter API"""
        try:
            _ = self.client.chat.completions.create(
                model="openai/gpt-3.5-turbo",
                messages=[{"role": "user", "content": "Hello!"}],
                max_tokens=10,
            )
            return True
        except Exception as e:
            print(f"Connection test failed: {e}")
            return False

    def get_completion(
        self,
        messages: list,
        model: str = "openai/gpt-3.5-turbo",
        temperature: float = 0.3,
        max_tokens: int = 1000,
    ) -> str:
        """Get completion from OpenRouter API"""
        try:
            # print("Messages:", messages, end="\n\n")
            openai_messages = []
            for message in messages:
                if hasattr(message, "type"):
                    # LangChain message object
                    if message.type == "human":
                        role = "user"
                    elif message.type == "ai":
                        role = "assistant"
                    elif message.type == "system":
                        role = "system"
                    else:
                        role = "user"  # default fallback

                    openai_messages.append({"role": role, "content": message.content})
                else:
                    # Already in dict format
                    openai_messages.append(message)

            response = self.client.chat.completions.create(
                model=model,
                messages=openai_messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            content = response.choices[0].message.content
            return (
                content
                if content is not None
                else "I'm sorry, I couldn't generate a response. Please try again."
            )
        except Exception as e:
            print(f"Error getting completion: {e}")
            return f"I'm sorry, I encountered an error while processing your request: {str(e)}. Please try again."

    def get_available_models(self) -> List[Dict]:
        """Get list of available models from OpenRouter"""
        try:
            # Note: OpenRouter doesn't have a models endpoint like OpenAI
            # This is a placeholder for future implementation
            return [
                {"id": "openai/gpt-3.5-turbo", "name": "GPT-3.5 Turbo"},
                {"id": "openai/gpt-4", "name": "GPT-4"},
                {"id": "anthropic/claude-3-haiku", "name": "Claude 3 Haiku"},
                {"id": "google/gemini-pro", "name": "Gemini Pro"},
            ]
        except Exception as e:
            print(f"Error getting models: {e}")
            return []
