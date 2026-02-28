"""Translation module using Ollama with translategemma:12b."""

import logging
import requests

logger = logging.getLogger(__name__)

# Full language names and codes for translategemma prompt format
LANGUAGE_INFO = {
    "ja": {"name": "Japanese", "code": "ja"},
    "en": {"name": "English", "code": "en"},
    "zh": {"name": "Chinese", "code": "zh-Hans"},
    "ko": {"name": "Korean", "code": "ko"},
    "fr": {"name": "French", "code": "fr"},
    "de": {"name": "German", "code": "de"},
    "es": {"name": "Spanish", "code": "es"},
    "pt": {"name": "Portuguese", "code": "pt"},
    "ru": {"name": "Russian", "code": "ru"},
    "ar": {"name": "Arabic", "code": "ar"},
    "hi": {"name": "Hindi", "code": "hi"},
    "it": {"name": "Italian", "code": "it"},
    "nl": {"name": "Dutch", "code": "nl"},
    "pl": {"name": "Polish", "code": "pl"},
    "tr": {"name": "Turkish", "code": "tr"},
    "vi": {"name": "Vietnamese", "code": "vi"},
    "th": {"name": "Thai", "code": "th"},
    "id": {"name": "Indonesian", "code": "id"},
}


class OllamaTranslator:
    """Translate text using Ollama with translategemma:12b model."""

    def __init__(self, ollama_host: str = "http://ollama:11434", model: str = "translategemma:12b"):
        """Initialize the translator.

        Args:
            ollama_host: Ollama API host URL
            model: Ollama model name
        """
        self.ollama_host = ollama_host.rstrip("/")
        self.model = model
        self.api_url = f"{self.ollama_host}/api/generate"
        logger.info(f"Translator initialized: model={model}, host={ollama_host}")

    def _build_prompt(self, text: str, source_lang: str, target_lang: str) -> str:
        """Build the translategemma-specific prompt.

        Args:
            text: Text to translate
            source_lang: Source language code (e.g., 'ja')
            target_lang: Target language code (e.g., 'en')

        Returns:
            Formatted prompt string for translategemma
        """
        source = LANGUAGE_INFO.get(source_lang, {"name": source_lang, "code": source_lang})
        target = LANGUAGE_INFO.get(target_lang, {"name": target_lang, "code": target_lang})

        source_name = source["name"]
        source_code = source["code"]
        target_name = target["name"]
        target_code = target["code"]

        prompt = (
            f"You are a professional {source_name} ({source_code}) to {target_name} ({target_code}) translator. "
            f"Your goal is to accurately convey the meaning and nuances of the original {source_name} text "
            f"while adhering to {target_name} grammar, vocabulary, and cultural sensitivities.\n"
            f"Produce only the {target_name} translation, without any additional explanations or commentary. "
            f"Please translate the following {source_name} text into {target_name}:\n"
            f"\n\n{text}"
        )

        return prompt

    def translate(self, text: str, source_lang: str, target_lang: str) -> str:
        """Translate text from source language to target language.

        Args:
            text: Text to translate
            source_lang: Source language code
            target_lang: Target language code

        Returns:
            Translated text
        """
        if not text or not text.strip():
            return ""

        # Skip translation if source and target are the same
        if source_lang == target_lang:
            return text

        prompt = self._build_prompt(text, source_lang, target_lang)

        try:
            response = requests.post(
                self.api_url,
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.1,
                        "num_predict": 1024,
                    },
                },
                timeout=30,
            )
            response.raise_for_status()
            result = response.json()
            translated = result.get("response", "").strip()
            logger.debug(f"Translated [{source_lang}->{target_lang}]: {text} -> {translated}")
            return translated

        except requests.exceptions.ConnectionError:
            logger.error(f"Cannot connect to Ollama at {self.ollama_host}")
            return f"[翻訳エラー: Ollamaに接続できません]"
        except requests.exceptions.Timeout:
            logger.error("Ollama translation timed out")
            return f"[翻訳エラー: タイムアウト]"
        except Exception as e:
            logger.error(f"Translation error: {e}")
            return f"[翻訳エラー: {str(e)}]"

    def translate_stream(self, text: str, source_lang: str, target_lang: str):
        """Translate text with streaming response.

        Args:
            text: Text to translate
            source_lang: Source language code
            target_lang: Target language code

        Yields:
            Chunks of translated text
        """
        if not text or not text.strip():
            return

        if source_lang == target_lang:
            yield text
            return

        prompt = self._build_prompt(text, source_lang, target_lang)

        try:
            response = requests.post(
                self.api_url,
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": True,
                    "options": {
                        "temperature": 0.1,
                        "num_predict": 1024,
                    },
                },
                timeout=30,
                stream=True,
            )
            response.raise_for_status()

            for line in response.iter_lines():
                if line:
                    import json
                    chunk = json.loads(line)
                    token = chunk.get("response", "")
                    if token:
                        yield token
                    if chunk.get("done", False):
                        break

        except Exception as e:
            logger.error(f"Streaming translation error: {e}")
            yield f"[翻訳エラー: {str(e)}]"

    def check_connection(self) -> bool:
        """Check if Ollama is reachable.

        Returns:
            True if Ollama is accessible
        """
        try:
            response = requests.get(f"{self.ollama_host}/api/tags", timeout=5)
            return response.status_code == 200
        except Exception:
            return False
