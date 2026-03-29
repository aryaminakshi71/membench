"""
Ollama LLM integration for local inference.
Provides Chain-of-Thought reasoning and explanation generation.
"""

import requests
import json
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
import time


@dataclass
class LLMResponse:
    """Response from LLM."""
    text: str
    tokens: int
    latency_ms: float
    success: bool
    error: Optional[str] = None


class OllamaClient:
    """
    Local LLM client using Ollama API.

    Usage:
        client = OllamaClient(model="llama3")
        response = client.generate("What is machine learning?")
    """

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "llama3",
        timeout: int = 120
    ):
        """
        Initialize Ollama client.

        Args:
            base_url: Ollama server URL
            model: Model name (llama3, mistral, codellama, etc.)
            timeout: Request timeout in seconds
        """
        self.base_url = base_url
        self.model = model
        self.timeout = timeout

    def is_available(self) -> bool:
        """Check if Ollama server is running."""
        try:
            response = requests.get(
                f"{self.base_url}/api/tags",
                timeout=5
            )
            return response.status_code == 200
        except (requests.RequestException, ConnectionError, TimeoutError):
            return False

    def generate(
        self,
        prompt: str,
        max_tokens: int = 512,
        temperature: float = 0.7,
        system_prompt: Optional[str] = None
    ) -> LLMResponse:
        """
        Generate text from LLM.

        Args:
            prompt: User prompt
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature (0-1)
            system_prompt: Optional system instructions

        Returns:
            LLMResponse with generated text
        """
        start_time = time.time()

        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "num_predict": max_tokens,
                "temperature": temperature
            }
        }

        if system_prompt:
            payload["system"] = system_prompt

        try:
            response = requests.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=self.timeout
            )

            latency_ms = (time.time() - start_time) * 1000

            if response.status_code == 200:
                data = response.json()
                return LLMResponse(
                    text=data.get("response", "").strip(),
                    tokens=data.get("eval_count", 0),
                    latency_ms=latency_ms,
                    success=True
                )
            else:
                return LLMResponse(
                    text="",
                    tokens=0,
                    latency_ms=latency_ms,
                    success=False,
                    error=f"HTTP {response.status_code}"
                )

        except requests.exceptions.Timeout:
            return LLMResponse(
                text="",
                tokens=0,
                latency_ms=(time.time() - start_time) * 1000,
                success=False,
                error="Request timeout"
            )
        except Exception as e:
            return LLMResponse(
                text="",
                tokens=0,
                latency_ms=(time.time() - start_time) * 1000,
                success=False,
                error=str(e)
            )

    def chat(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int = 512,
        temperature: float = 0.7
    ) -> LLMResponse:
        """
        Chat conversation with LLM.

        Args:
            messages: List of {"role": "user"|"assistant", "content": "..."}
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature

        Returns:
            LLMResponse with assistant reply
        """
        start_time = time.time()

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "num_predict": max_tokens,
                "temperature": temperature
            }
        }

        try:
            response = requests.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=self.timeout
            )

            latency_ms = (time.time() - start_time) * 1000

            if response.status_code == 200:
                data = response.json()
                return LLMResponse(
                    text=data.get("message", {}).get("content", "").strip(),
                    tokens=data.get("eval_count", 0),
                    latency_ms=latency_ms,
                    success=True
                )
            else:
                return LLMResponse(
                    text="",
                    tokens=0,
                    latency_ms=latency_ms,
                    success=False,
                    error=f"HTTP {response.status_code}"
                )

        except Exception as e:
            return LLMResponse(
                text="",
                tokens=0,
                latency_ms=(time.time() - start_time) * 1000,
                success=False,
                error=str(e)
            )


class CoTReasoningEngine:
    """
    Chain-of-Thought reasoning using local LLM.

    Generates step-by-step reasoning for memory retrieval.
    """

    SYSTEM_PROMPT = """You are an explainable AI assistant that helps users understand memory retrieval.
For each query, provide a clear Chain-of-Thought explanation:
1. What memories were retrieved
2. Why they are relevant
3. How they relate to each other
4. The final answer

Keep explanations concise but informative."""

    def __init__(
        self,
        ollama_client: OllamaClient,
        max_reasoning_tokens: int = 256
    ):
        self.llm = ollama_client
        self.max_tokens = max_reasoning_tokens

    def generate_explanation(
        self,
        query: str,
        retrieved_memories: List[Tuple[str, str, float]],
        context: str = ""
    ) -> Tuple[str, Dict]:
        """
        Generate CoT explanation for retrieved memories.

        Args:
            query: User query
            retrieved_memories: List of (id, text, similarity)
            context: Additional context

        Returns:
            Tuple of (explanation, metadata)
        """
        # Build prompt
        memories_text = "\n".join([
            f"- [{mid}] {text[:100]}... (similarity: {sim:.3f})"
            for mid, text, sim in retrieved_memories[:5]
        ])

        prompt = f"""Query: {query}

Retrieved Memories:
{memories_text}

{context}

Provide a Chain-of-Thought explanation of how these memories relate to the query and what the answer would be:"""

        response = self.llm.generate(
            prompt=prompt,
            max_tokens=self.max_tokens,
            temperature=0.3,  # Lower for more consistent explanations
            system_prompt=self.SYSTEM_PROMPT
        )

        metadata = {
            "success": response.success,
            "latency_ms": response.latency_ms,
            "tokens": response.tokens,
            "error": response.error
        }

        return response.text, metadata

    def generate_memory_explanation(
        self,
        memory_id: str,
        memory_text: str,
        query: str,
        attention_score: float
    ) -> str:
        """Generate explanation for why a specific memory was retrieved."""
        prompt = f"""Explain why this memory was retrieved for the query.

Memory: {memory_text}
Query: {query}
Attention Score: {attention_score:.3f}

Provide a 1-2 sentence explanation:"""

        response = self.llm.generate(
            prompt=prompt,
            max_tokens=64,
            temperature=0.3
        )

        return response.text if response.success else f"Memory retrieved (attention: {attention_score:.2f})"

    def resolve_conflict(
        self,
        query: str,
        conflicting_memories: List[Tuple[str, str, float]]
    ) -> Tuple[str, str]:
        """
        Use LLM to resolve conflicting memories.

        Returns:
            Tuple of (resolution, explanation)
        """
        prompt = f"""Given these conflicting memories about "{query}":

{chr(10).join([f"- {text} (confidence: {conf:.2f})" for _, text, conf in conflicting_memories])}

Resolve the conflict and explain which is more likely correct:"""

        response = self.llm.generate(
            prompt=prompt,
            max_tokens=128,
            temperature=0.4
        )

        explanation = response.text if response.success else "Unable to resolve conflict"

        # Extract the resolution (first sentence)
        resolution = explanation.split('.')[0] + '.' if '.' in explanation else explanation

        return resolution, explanation


class OllamaExplanationGenerator:
    """
    High-level wrapper for LLM-powered explanations.
    """

    def __init__(
        self,
        model: str = "llama3.2:1b",
        base_url: str = "http://localhost:11434"
    ):
        self.ollama = OllamaClient(base_url=base_url, model=model)
        self.cot = CoTReasoningEngine(self.ollama)

    def is_ready(self) -> bool:
        """Check if Ollama is running."""
        return self.ollama.is_available()

    def explain_retrieval(
        self,
        query: str,
        memories: List[Dict],
        top_k: int = 3
    ) -> Dict:
        """
        Generate explanation for memory retrieval.

        Args:
            query: User query
            memories: List of memory dicts with id, text, similarity
            top_k: Number of memories to explain

        Returns:
            Dict with explanation and metadata
        """
        if not self.is_ready():
            return {
                "explanation": "Ollama not available",
                "available": False,
                "memories_explained": 0
            }

        # Prepare memories for CoT
        memory_tuples = [
            (m["id"], m["text"], m.get("similarity", 0.0))
            for m in memories[:top_k]
        ]

        explanation, metadata = self.cot.generate_explanation(
            query=query,
            retrieved_memories=memory_tuples
        )

        return {
            "explanation": explanation,
            "available": True,
            "memories_explained": len(memory_tuples),
            "latency_ms": metadata["latency_ms"],
            "tokens": metadata["tokens"]
        }

    def explain_memory_selection(
        self,
        memory_id: str,
        memory_text: str,
        query: str,
        attention: float
    ) -> str:
        """Explain why a specific memory was selected."""
        return self.cot.generate_memory_explanation(
            memory_id=memory_id,
            memory_text=memory_text,
            query=query,
            attention_score=attention
        )

    def demo(self):
        """Run a quick demo."""
        print("=== Ollama LLM Integration Demo ===\n")

        if not self.is_ready():
            print("❌ Ollama not available at http://localhost:11434")
            print("   To install Ollama:")
            print("   1. Visit https://ollama.com")
            print("   2. Install Ollama")
            print("   3. Run: ollama pull llama3")
            print("   4. Run: ollama serve")
            return False

        print(f"✅ Connected to Ollama ({self.ollama.model})")
        print("\n--- Test Generation ---")

        response = self.llm.generate(
            prompt="Explain what machine learning is in 2 sentences.",
            max_tokens=100
        )

        print(f"Response: {response.text}")
        print(f"Tokens: {response.tokens}, Latency: {response.latency_ms:.1f}ms")

        return True
