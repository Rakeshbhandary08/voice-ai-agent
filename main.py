import sounddevice as sd
from scipy.io.wavfile import write
import speech_recognition as sr

def main():
    fs = 16000
    seconds = 5

    print("Speak now (5 seconds)...")
    audio = sd.rec(int(seconds * fs), samplerate=fs, channels=1, dtype="int16")
    sd.wait()
    write("temp.wav", fs, audio)

    print("Processing audio... (STT)")
    r = sr.Recognizer()
    with sr.AudioFile("temp.wav") as source:
        data = r.record(source)

    try:
        print("You said:", r.recognize_google(data))
    except sr.UnknownValueError:
        print("Couldn't understand that.")
    except sr.RequestError as e:
        print("Speech service error:", e)

main()