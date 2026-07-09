import sounddevice as sd
import numpy as np

fs = 16000
bloco_duracao = 0.3
amostras_bloco = int(fs * bloco_duracao)

print("=== CALIBRAÇÃO DE ÁUDIO DO JARVIS ===")
print("Fique em silêncio por 3 segundos e veja o volume de fundo.")
print("Depois, fale normalmente o seu comando e veja até onde o volume sobe.\n")
print("Pressione CTRL+C para encerrar.\n")

try:
    while True:
        bloco = sd.rec(amostras_bloco, samplerate=fs, channels=1, dtype='int16')
        sd.wait()

        volume = np.abs(bloco).mean()

        barra = "#" * int(min(volume / 10, 50))
        print(f"Volume Atual: {volume:4.0f} | {barra}")

except KeyboardInterrupt:
    print("\nCalibração encerrada.")