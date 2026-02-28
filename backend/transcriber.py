"""Whisper-based real-time speech transcription module."""

import logging
import re
import numpy as np
from faster_whisper import WhisperModel

logger = logging.getLogger(__name__)

# Language name mappings
LANGUAGE_NAMES = {
    "ja": "Japanese",
    "en": "English",
    "zh": "Chinese",
    "ko": "Korean",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
    "pt": "Portuguese",
    "ru": "Russian",
    "ar": "Arabic",
    "hi": "Hindi",
    "it": "Italian",
    "nl": "Dutch",
    "pl": "Polish",
    "tr": "Turkish",
    "vi": "Vietnamese",
    "th": "Thai",
    "id": "Indonesian",
}

# Known Whisper hallucination phrases (noise/silence triggers these)
HALLUCINATION_PATTERNS = [
    # Japanese hallucinations
    "ご視聴ありがとうございました",
    "ご視聴いただきありがとうございます",
    "チャンネル登録",
    "高評価",
    "お願いします。",
    "ありがとうございました。",
    "おやすみなさい",
    "それでは、また",
    "字幕",
    "次の動画",
    "コメント欄",
    # English hallucinations
    "thank you for watching",
    "thanks for watching",
    "please subscribe",
    "like and subscribe",
    "see you next time",
    "bye bye",
    "subtitles by",
    "translated by",
    # Chinese hallucinations
    "谢谢观看",
    "请订阅",
    "字幕",
]


class WhisperTranscriber:
    """Real-time speech transcription using faster-whisper."""

    def __init__(self, model_size: str = "large-v3-turbo", device: str = "cuda", compute_type: str = "float16"):
        """Initialize the Whisper model.

        Args:
            model_size: Whisper model size (e.g., 'large-v3', 'medium', 'small')
            device: Device to use ('cuda' or 'cpu')
            compute_type: Compute type ('float16', 'int8', 'float32')
        """
        logger.info(f"Loading Whisper model: {model_size} on {device} ({compute_type})")
        self.model = WhisperModel(model_size, device=device, compute_type=compute_type)
        self.sample_rate = 16000
        logger.info("Whisper model loaded successfully")

    @staticmethod
    def _is_hallucination(text: str) -> bool:
        """Check if text matches known hallucination patterns.

        Args:
            text: Text to check

        Returns:
            True if text is likely a hallucination
        """
        text_lower = text.strip().lower()
        text_clean = text.strip()

        # Check against known patterns
        for pattern in HALLUCINATION_PATTERNS:
            if pattern.lower() in text_lower:
                logger.info(f"Hallucination filtered: '{text_clean}' (matched: '{pattern}')")
                return True

        # Filter very short or repetitive text
        if len(text_clean) <= 1:
            return True

        # Filter text that is just punctuation
        if re.match(r'^[\s。、！？\.,:;\-\u3000]+$', text_clean):
            return True

        return False

    def transcribe(self, audio_data: np.ndarray, language: str = "ja") -> str:
        """Transcribe audio data to text.

        Args:
            audio_data: Float32 audio data at 16kHz
            language: Language code for transcription

        Returns:
            Transcribed text string
        """
        if len(audio_data) == 0:
            return ""

        # Ensure audio is float32
        if audio_data.dtype != np.float32:
            audio_data = audio_data.astype(np.float32)

        # Normalize audio if needed
        max_val = np.max(np.abs(audio_data))
        if max_val > 1.0:
            audio_data = audio_data / max_val

        # Skip very quiet audio (likely just noise)
        rms = np.sqrt(np.mean(audio_data ** 2))
        if rms < 0.005:
            logger.debug(f"Audio too quiet (RMS={rms:.4f}), skipping")
            return ""

        try:
            segments, info = self.model.transcribe(
                audio_data,
                language=language,
                beam_size=1,
                vad_filter=True,
                vad_parameters=dict(
                    min_silence_duration_ms=500,
                    speech_pad_ms=200,
                ),
                condition_on_previous_text=False,  # Prevent hallucination propagation
                no_speech_threshold=0.5,            # Stricter no-speech detection
                log_prob_threshold=-0.8,            # Reject low-confidence outputs
            )

            text_parts = []
            for segment in segments:
                # Skip segments with high no-speech probability
                if segment.no_speech_prob > 0.5:
                    logger.debug(f"Segment skipped (no_speech_prob={segment.no_speech_prob:.2f}): {segment.text}")
                    continue

                # Skip segments with poor compression ratio (repetitive hallucinations)
                if hasattr(segment, 'compression_ratio') and segment.compression_ratio > 2.4:
                    logger.debug(f"Segment skipped (compression_ratio={segment.compression_ratio:.2f}): {segment.text}")
                    continue

                text = segment.text.strip()
                if text and not self._is_hallucination(text):
                    text_parts.append(text)

            result = " ".join(text_parts)
            if result:
                logger.debug(f"Transcribed [{language}]: {result}")
            return result

        except Exception as e:
            logger.error(f"Transcription error: {e}")
            return ""

    @staticmethod
    def get_supported_languages() -> list[dict]:
        """Get list of supported languages.

        Returns:
            List of dicts with 'code' and 'name' keys
        """
        return [{"code": code, "name": name} for code, name in LANGUAGE_NAMES.items()]

