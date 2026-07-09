import os
import time
import asyncio
import io
import sounddevice as sd
import numpy as np
import scipy.io.wavfile as wav
from groq import Groq
import edge_tts
import pygame
from dotenv import load_dotenv
import re

load_dotenv()
GROQ_API_KEY = os.getenv('GROQ_API_KEY')

cliente_groq = Groq(api_key=GROQ_API_KEY)
MODELO_TEXTO = "llama-3.3-70b-versatile"

historico_conversa = []

# === VARIAÇÕES FONÉTICAS DA WAKE WORD ===
WAKE_WORDS = [
    "nova", "novas", "novaz", "novax", "novaquis", "novakis",
    "nov", "novez", "novex", "nóva", "nóvax", "nôva", "nove",
    "ova", "nave"
]

def contem_wake_word(texto: str) -> bool:
    """Verifica se o texto contém alguma variação da wake word."""
    texto_lower = texto.lower().strip()
    # Remove pontuação para evitar falsos negativos
    texto_limpo = re.sub(r'[^\w\s]', '', texto_lower)
    palavras = texto_limpo.split()
    for palavra in palavras:
        for ww in WAKE_WORDS:
            if palavra == ww or palavra.startswith(ww[:4]):
                return True
    return False

# === FUNÇÃO DE FALA (TTS) ===
def falar(texto):
    async def _gerar_audio():
        communicate = edge_tts.Communicate(texto, voice="pt-BR-FranciscaNeural")
        audio_data = b""
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio_data += chunk["data"]
        return audio_data

    try:
        audio_bytes = asyncio.run(_gerar_audio())
        if audio_bytes:
            pygame.mixer.init(frequency=24000, size=-16, channels=1, buffer=512)
            fp = io.BytesIO(audio_bytes)
            pygame.mixer.music.load(fp)
            pygame.mixer.music.play()
            while pygame.mixer.music.get_busy():
                time.sleep(0.05)
            pygame.mixer.quit()
    except Exception as e:
        print(f"[ERRO TTS] {e}")

def saudacao_inicial():
    hora = time.localtime().tm_hour
    if hora < 12: cumprimento = "Bom dia!"
    elif hora < 18: cumprimento = "Boa tarde!"
    else: cumprimento = "Boa noite!"
    frase = f"{cumprimento} Sistema Nova ativado."
    print(f"\n[Nova] {frase}")
    falar(frase)

def analisar_com_ia(prompt_da_voz):
    global historico_conversa
    print(f"\n[SISTEMA] Enviando para o Groq ({MODELO_TEXTO})...")

    historico_conversa.append({'role': 'user', 'content': prompt_da_voz})

    if len(historico_conversa) > 20:
        historico_conversa = historico_conversa[-20:]

    try:
        response = cliente_groq.chat.completions.create(
            model=MODELO_TEXTO,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Você é a Nova, assistente virtual e braço direito do usuário. "
                        "Responda SEMPRE em português brasileiro de forma natural. "
                        "Seja extremamente direta, curta e objetiva. Use texto corrido e simples, "
                        "pois sua resposta será lida em voz alta. "
                        "Nunca use listas, bullet points, markdown, símbolos ou formatações especiais."
                        "Se for uma pergunta simples, devolva uma resposta curta de no máximo duas frases."
                    )
                },
                *historico_conversa
            ]
        )
        resposta = response.choices[0].message.content

        historico_conversa.append({'role': 'assistant', 'content': resposta})

        print(f"\n=== Nova ===\n{resposta}\n==============\n")
        falar(resposta)

    except Exception as e:
        print(f"[ERRO GROQ LLM] {e}")

        historico_conversa.pop()

# === TRANSCRIÇÃO DE ÁUDIO HELPER ===
def transcrever_audio(audio_array, fs):
    buffer = io.BytesIO()
    wav.write(buffer, fs, audio_array)

    transcription = cliente_groq.audio.transcriptions.create(
        file=("audio.wav", buffer.getvalue()),
        model="whisper-large-v3-turbo",
        language="pt",
        response_format="text"
    )

    return transcription.strip()

# === GRAVAÇÃO DE BLOCOS DE ÁUDIO ===
def gravar_bloco(fs, duracao):
    bloco = sd.rec(int(fs * duracao), samplerate=fs, channels=1, dtype='int16')
    sd.wait()
    return bloco

# === LOOP PRINCIPAL ===
def escutar_continuo():
    fs = 16000
    LIMIAR_ATIVACAO = 40

    # Parâmetros de wake word: blocos mais curtos para resposta rápida
    DURACAO_WAKE = 1.3       # segundos por janela de detecção
    LIMIAR_VOLUME_WAKE = 25  # pode ser um pouco mais sensível aqui

    # Parâmetros de comando: igual ao original
    BLOCO_COMANDO = 0.3
    TEMPO_SILENCIO_LIMITE = 2

    saudacao_inicial()
    print("\n[Nova] Aguardando wake word 'Nova'...")

    while True:
        try:
            # ── FASE 1: AGUARDAR WAKE WORD ─────────────────────────────
            wake_detectado = False
            while not wake_detectado:
                bloco_wake = gravar_bloco(fs, DURACAO_WAKE)
                volume = np.abs(bloco_wake).mean()

                if volume < LIMIAR_VOLUME_WAKE:
                    continue  # Silêncio total — nem transcreve

                texto_wake = transcrever_audio(bloco_wake, fs)

                if not texto_wake:
                    continue

                print(f"[WAKE SCAN] '{texto_wake}'")

                if contem_wake_word(texto_wake):
                    print("[Nova] Wake word detectada! Ouvindo comando...")
                    falar("Diga.")
                    wake_detectado = True

            # ── FASE 2: CAPTURAR COMANDO COMPLETO ──────────────────────
            audio_buffer = []
            falando = False
            tempo_silencio_acumulado = 0.0
            amostras_bloco = int(fs * BLOCO_COMANDO)

            while True:
                bloco = sd.rec(amostras_bloco, samplerate=fs, channels=1, dtype='int16')
                sd.wait()
                volume = np.abs(bloco).mean()

                if volume > LIMIAR_ATIVACAO:
                    if not falando:
                        falando = True
                    tempo_silencio_acumulado = 0.0
                    audio_buffer.append(bloco.copy())
                else:
                    if falando:
                        audio_buffer.append(bloco.copy())
                        tempo_silencio_acumulado += BLOCO_COMANDO
                        if tempo_silencio_acumulado >= TEMPO_SILENCIO_LIMITE:
                            break

            # ── FASE 3: TRANSCREVER E PROCESSAR COMANDO ────────────────
            if audio_buffer:
                audio_completo = np.concatenate(audio_buffer, axis=0)
                texto_prompt = transcrever_audio(audio_completo, fs)

                if not texto_prompt or len(texto_prompt.split()) < 2:
                    print("[Nova] Não entendi. Diga Nova novamente.")
                    continue

                # Remove a própria wake word do comando se vier junto
                for ww in WAKE_WORDS:
                    texto_prompt = re.sub(rf'\b{ww}\b', '', texto_prompt, flags=re.IGNORECASE).strip()

                print(f"[VOCÊ]: {texto_prompt}")

                analisar_com_ia(texto_prompt)
                print("\n[Nova] Aguardando wake word 'Nova'...")

        except KeyboardInterrupt:
            print("\n[SISTEMA] Sistema Nova Desativado.")
            falar("Até logo.")
            break
        except Exception as e:
            print(f"\n[ERRO LOOP]: {e}")
            time.sleep(1)

if __name__ == "__main__":
    escutar_continuo()
