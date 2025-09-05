import os
import torch
from parler_tts import ParlerTTSForConditionalGeneration
from openai import OpenAI, OpenAIError
from dotenv import load_dotenv
import soundfile as sf
from transformers import AutoTokenizer
import io

load_dotenv()

class OpenAIClient:
    def __init__(self):
        self.indic_tts_model = None
        self.indic_tts_tokenizer = None
        self.indic_tts_description_tokenizer = None
        self.indic_tts_device = "cuda:0" if torch.cuda.is_available() else "cpu"
        api_key = os.environ.get('OPENAI_API_KEY')
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable is not set")
        try:
            self.client = OpenAI(api_key=api_key)
        except OpenAIError as e:
            raise ValueError(f"Failed to initialize OpenAI client: {str(e)}")

    def chat_with_gpt(self, prompt: str):
        response = self.client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": prompt}]
        )
        return response.choices[0].message.content.strip()

    def text_to_speech(self, text: str):
        response = self.client.audio.speech.create(
            model="tts-1",
            voice="alloy",
            input=text
        )
        return response.content
    
    def _load_indic_tts(self):
        """Load Indic-Parler-TTS model and tokenizers"""
        if self.indic_tts_model is None:
            try:
                print("Loading Indic-Parler-TTS model...")
                self.indic_tts_model = ParlerTTSForConditionalGeneration.from_pretrained(
                    "ai4bharat/indic-parler-tts"
                ).to(self.indic_tts_device)
                self.indic_tts_tokenizer = AutoTokenizer.from_pretrained(
                    "ai4bharat/indic-parler-tts"
                )
                self.indic_tts_description_tokenizer = AutoTokenizer.from_pretrained(
                    self.indic_tts_model.config.text_encoder._name_or_path
                )
                print("Indic-Parler-TTS model loaded successfully")
            except Exception as e:
                print(f"Error loading Indic-Parler-TTS model: {e}")
                # Fallback to existing TTS
                return False
        return True
    
    def text_to_speech_indic(self, text: str, language_code: str, 
                           speaker_name: str = None, style_description: str = None) -> bytes:
        """
        Convert text to speech using Indic-Parler-TTS for regional Indian accents
        
        Args:
            text: Text to convert to speech
            language_code: Language code (e.g., 'hi', 'ta', 'te', 'bn')
            speaker_name: Optional specific speaker name from available voices
            style_description: Optional custom style description
        
        Returns:
            bytes: Audio data in WAV format
        """
        if not self._load_indic_tts():
            # Fallback to existing TTS if Indic model fails
            return self.text_to_speech(text)
        
        try:
            
            print(f"Model Already Loaded")
            # Map language codes to language names if needed
            lang_map = {
                'hi': 'Hindi', 'ta': 'Tamil', 'te': 'Telugu', 'bn': 'Bengali',
                'mr': 'Marathi', 'gu': 'Gujarati', 'kn': 'Kannada', 'ml': 'Malayalam',
                'or': 'Odia', 'pa': 'Punjabi', 'as': 'Assamese', 'ne': 'Nepali',
                'ur': 'Urdu', 'sd': 'Sindhi', 'sa': 'Sanskrit'
            }
            
            language_name = lang_map.get(language_code, 'Hindi')
            print(f"Selected language: {language_name}")

            # Create appropriate description based on language and preferences
            if style_description:
                description = style_description
            elif speaker_name:
                description = f"{speaker_name}'s voice speaks in a clear, natural {language_name} accent. The recording is high quality with no background noise."
            else:
                description = f"A {language_name} speaker delivers natural, clear speech with appropriate pacing and expression. The recording is high quality."
            
            # Tokenize inputs
            description_input_ids = self.indic_tts_description_tokenizer(
                description, return_tensors="pt"
            ).to(self.indic_tts_device)
            
            prompt_input_ids = self.indic_tts_tokenizer(
                text, return_tensors="pt"
            ).to(self.indic_tts_device)
            
            # Generate speech
            with torch.no_grad():
                generation = self.indic_tts_model.generate(
                    input_ids=description_input_ids.input_ids,
                    attention_mask=description_input_ids.attention_mask,
                    prompt_input_ids=prompt_input_ids.input_ids,
                    prompt_attention_mask=prompt_input_ids.attention_mask
                )
            
            # Convert to audio bytes
            audio_arr = generation.cpu().numpy().squeeze()
            print(f"Generated audio array of shape: {audio_arr.shape}")

            # Convert to bytes
            with io.BytesIO() as buffer:
                sf.write(buffer, audio_arr, self.indic_tts_model.config.sampling_rate, format='WAV')
                print(f"Generated audio of length {buffer.tell()} bytes")
                return buffer.getvalue()
                
        except Exception as e:
            print(f"Error in Indic-TTS generation: {e}")
            # Fallback to standard TTS
            return self.text_to_speech(text)
