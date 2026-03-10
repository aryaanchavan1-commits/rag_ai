import os
import tempfile
import threading
from gtts import gTTS
try:
    from playsound import playsound
    PLAYSOUND_AVAILABLE = True
except ImportError:
    PLAYSOUND_AVAILABLE = False

# Try to import pyttsx3 as fallback
try:
    import pyttsx3
    PYTTSX3_AVAILABLE = True
except ImportError:
    PYTTSX3_AVAILABLE = False


class VoiceAdvocate:
    def __init__(self):
        self._initialized = False
        self._use_gtts = False
        self._pyttsx3_engine = None
        self._temp_dir = tempfile.gettempdir()
        
        # Try gTTS first (more reliable on Windows)
        if PLAYSOUND_AVAILABLE:
            self._use_gtts = True
            self._initialized = True
            print("Voice engine initialized (gTTS - Google Speech)")
        elif PYTTSX3_AVAILABLE:
            # Fallback to pyttsx3
            try:
                self._pyttsx3_engine = pyttsx3.init()
                self._pyttsx3_engine.setProperty('rate', 180)
                self._pyttsx3_engine.setProperty('volume', 1.0)
                self._initialized = True
                print("Voice engine initialized (pyttsx3)")
            except Exception as e:
                print(f"Warning: Could not initialize pyttsx3: {e}")
        else:
            print("Warning: No TTS engine available (gTTS or pyttsx3)")
    
    def speak(self, text):
        """Speak the given text"""
        if not self._initialized:
            print(f"[Voice]: {text}")
            return
        
        # Clean the text
        clean_text = self._clean_text(text)
        
        print(f"\n[Advocate]: {text}")
        
        if self._use_gtts:
            self._speak_gtts(clean_text)
        elif self._pyttsx3_engine:
            self._speak_pyttsx3(clean_text)
        else:
            print(f"[Voice]: {clean_text}")
    
    def _clean_text(self, text):
        """Clean text for speech"""
        # Remove markdown and normalize
        text = text.replace("*", "")
        text = text.replace("#", "")
        text = text.replace("_", " ")
        text = text.replace("\n", " ")
        text = text.replace("\r", " ")
        # Remove extra spaces
        text = " ".join(text.split())
        return text
    
    def _speak_gtts(self, text):
        """Speak using Google TTS (gTTS)"""
        try:
            # Create gTTS object
            tts = gTTS(text=text, lang='en', slow=False)
            
            # Save to temp file
            temp_file = os.path.join(self._temp_dir, "voice_response.mp3")
            tts.save(temp_file)
            
            # Play the audio
            playsound(temp_file)
            
            # Clean up temp file
            try:
                os.remove(temp_file)
            except:
                pass
                
        except Exception as e:
            print(f"gTTS error: {e}")
            # Try pyttsx3 as fallback
            if self._pyttsx3_engine:
                self._speak_pyttsx3(text)
            else:
                print(f"[Voice]: {text}")
    
    def _speak_pyttsx3(self, text):
        """Speak using pyttsx3"""
        try:
            self._pyttsx3_engine.say(text)
            self._pyttsx3_engine.runAndWait()
        except Exception as e:
            print(f"pyttsx3 error: {e}")
            print(f"[Voice]: {text}")
    
    def speak_and_wait(self, text):
        """Speak and wait for completion - blocking"""
        self.speak(text)
    
    def cleanup(self):
        """Clean up resources"""
        pass
