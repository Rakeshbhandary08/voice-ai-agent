from dotenv import load_dotenv;
import sounddevice as sd
from scipy.io.wavfile import write,read
import speech_recognition as sr
from langchain_groq import ChatGroq
from groq import Groq;

load_dotenv();

llm=ChatGroq(model="openai/gpt-oss-20b")
groq_client=Groq()

#System Prompt
SYSTEM_PROMPT=""" 
You are an expert voice agent. You are given the transcript of what
the user has said using voice.
Your reply will be converted to audio and played back to the user,
so speak naturally in short, plain sentences.
Do not use markdown, tables, bullet points, or emojis.
"""

def listen():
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
        return r.recognize_google(data)
    except sr.UnknownValueError:
        return None;
    except sr.RequestError as e:
        print("Speech service error:", e)
        return None;

#Text to Speech Logic
def speak(text:str):
    response=groq_client.audio.speech.create(
        model="canopylabs/orpheus-v1-english",
        voice="hannah",
        input=f"[cheerful] {text}",
        response_format="wav"
    )

    response.write_to_file("reply.wav")

    fs,data=read("reply.wav")
    sd.play(data,fs)
    sd.wait()


    
def main():
    stt=listen();

    if not stt:
        print("Could not understand that")
        return;

    print("You said ",stt)

    #Invoke the llm with same user question
    response=llm.invoke([("system",SYSTEM_PROMPT),("human",stt)])

    print("AI REPONSE: ",response.content)
    speak(response.content)

    
main()