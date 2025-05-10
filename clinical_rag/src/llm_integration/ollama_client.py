# clinical_rag/src/llm_integration/ollama_client.py
import logging
import json
from typing import Dict, List, Optional, Any, Union
import httpx
import time

from ..config import config

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class OllamaClient:
    """Client for interacting with Ollama-deployed DeepSeek-r1 model"""

    def __init__(self, api_url: Optional[str] = None, model_name: Optional[str] = None):
        self.api_url = api_url or config.ollama_api_url
        self.model_name = model_name or config.model_name
        self.generation_endpoint = f"{self.api_url}/generate"
        self.embedding_endpoint = f"{self.api_url}/embeddings"

        # Verify connection to Ollama
        self._verify_connection()

    def _verify_connection(self) -> bool:
        """Verify connection to Ollama API"""
        try:
            with httpx.Client(timeout=10.0) as client:
                response = client.get(f"{self.api_url}/tags")

                if response.status_code != 200:
                    logger.error(f"Failed to connect to Ollama API: {response.status_code} {response.text}")
                    raise ConnectionError(f"Failed to connect to Ollama API: {response.status_code}")

                # Check if model is available
                models = response.json().get("models", [])
                available_models = [model.get("name") for model in models]

                if self.model_name not in available_models:
                    logger.warning(f"Model {self.model_name} not found in Ollama. Available models: {available_models}")
                    logger.info(f"You may need to pull the model with: 'ollama pull {self.model_name}'")
                else:
                    logger.info(f"Successfully connected to Ollama API. Model {self.model_name} is available.")

                return True

        except Exception as e:
            logger.error(f"Error connecting to Ollama API: {e}")
            logger.info("Is Ollama running? Start it with 'ollama serve'")
            return False

    def generate(
            self,
            prompt: str,
            system_prompt: Optional[str] = None,
            temperature: float = 0.7,
            max_tokens: int = 1000,
            stop_sequences: Optional[List[str]] = None,
            stream: bool = False,
    ) -> Union[str, Dict]:
        """
        Generate text using the Ollama model

        Args:
            prompt: The user prompt
            system_prompt: Optional system prompt to set context
            temperature: Temperature parameter (0.0 to 1.0)
            max_tokens: Maximum number of tokens to generate
            stop_sequences: Optional list of stop sequences
            stream: Whether to stream the response

        Returns:
            Generated text or dict with response details
        """
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "temperature": temperature,
            "num_predict": max_tokens,
            # "raw": True,  # Return raw response
        }

        if system_prompt:
            payload["system"] = system_prompt

        if stop_sequences:
            payload["stop"] = stop_sequences

        if stream:
            return self._generate_stream(payload)
        else:
            return self._generate_complete(payload)

    def _generate_complete(self, payload: Dict) -> Dict:
        """Generate complete response (non-streaming)"""
        try:
            logger.info("Generating response with payload: %s", payload)
            with httpx.Client(timeout=60.0) as client:
                start_time = time.time()
                response = client.post(self.generation_endpoint, json=payload)
                end_time = time.time()

                if response.status_code != 200:
                    logger.error(f"Error from Ollama API: {response.status_code} {response.text}")
                    return {"error": f"API error: {response.status_code}", "text": ""}

                # result = response.json()
                # Split response by newlines and take the last complete JSON object
                json_responses = [json.loads(line) for line in response.text.strip().split('\n') if line.strip()]

                # Get the final response (last object)
                if json_responses:
                    result = json_responses[-1]
                else:
                    raise ValueError("No valid JSON response received")

                # Calculate tokens per second
                elapsed = end_time - start_time
                prompt_tokens = result.get("prompt_tokens", 0)
                completion_tokens = result.get("eval_count", 0)
                tokens_per_second = completion_tokens / elapsed if elapsed > 0 else 0

                # Combine all response text if there are multiple objects
                full_response = "".join(obj.get("response", "") for obj in json_responses)

                return {
                    "text": full_response,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                    "elapsed_time": elapsed,
                    "tokens_per_second": tokens_per_second,
                }

        except json.JSONDecodeError as e:
            logger.error(f"Error parsing JSON response: {e}")
            return {"error": "Invalid JSON response", "text": ""}
        except Exception as e:
            logger.error(f"Error generating text: {e}")
            return {"error": str(e), "text": ""}

    def _generate_stream(self, payload: Dict) -> Dict:
        """Generate streaming response"""
        try:
            full_text = ""

            with httpx.Client(timeout=60.0) as client:
                start_time = time.time()
                with client.stream("POST", self.generation_endpoint, json=payload, timeout=60.0) as response:
                    if response.status_code != 200:
                        logger.error(f"Error from Ollama API: {response.status_code}")
                        return {"error": f"API error: {response.status_code}", "text": ""}

                    for chunk in response.iter_lines():
                        if not chunk:
                            continue

                        try:
                            chunk_data = json.loads(chunk)
                            chunk_text = chunk_data.get("response", "")
                            full_text += chunk_text

                            # If done, return stats
                            if chunk_data.get("done", False):
                                end_time = time.time()
                                elapsed = end_time - start_time
                                prompt_tokens = chunk_data.get("prompt_tokens", 0)
                                completion_tokens = chunk_data.get("eval_count", 0)
                                tokens_per_second = completion_tokens / elapsed if elapsed > 0 else 0

                                return {
                                    "text": full_text,
                                    "prompt_tokens": prompt_tokens,
                                    "completion_tokens": completion_tokens,
                                    "total_tokens": prompt_tokens + completion_tokens,
                                    "elapsed_time": elapsed,
                                    "tokens_per_second": tokens_per_second,
                                }

                        except json.JSONDecodeError:
                            logger.warning(f"Failed to parse chunk: {chunk}")

            # If we got here, streaming ended without a done signal
            return {"text": full_text, "error": "Streaming ended unexpectedly"}

        except Exception as e:
            logger.error(f"Error in streaming generation: {e}")
            return {"error": str(e), "text": ""}

    def get_embedding(self, text: str) -> List[float]:
        """
        Get embeddings for a text using Ollama

        Args:
            text: The text to embed

        Returns:
            List of embedding values
        """
        payload = {
            "model": self.model_name,
            "prompt": text,
        }

        try:
            with httpx.Client(timeout=30.0) as client:
                response = client.post(self.embedding_endpoint, json=payload)

                if response.status_code != 200:
                    logger.error(f"Error from Ollama API: {response.status_code} {response.text}")
                    return []

                result = response.json()
                embedding = result.get("embedding", [])

                return embedding

        except Exception as e:
            logger.error(f"Error getting embedding: {e}")
            return []
