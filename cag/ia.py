import torch
import cv2
from ultralytics import YOLO
import os

# --- 1. CONFIG ---
device = "cuda" if torch.cuda.is_available() else "cpu"

model = YOLO("yolov8n.pt")  # pode trocar por yolov8s.pt se quiser mais precisão

OUTPUT_DIR = "resultados"
os.makedirs(OUTPUT_DIR, exist_ok=True)

CONF_THRESHOLD = 0.4

# Classes de interesse
INTERESSANTES = {
    "person": "👤 HUMANO",
    "dog": "🐶 CACHORRO",
    "cat": "🐱 GATO"
}

# Cores (BGR)
CORES = {
    "👤 HUMANO": (255, 0, 0),
    "🐶 CACHORRO": (0, 165, 255),
    "🐱 GATO": (0, 165, 255),
    "OUTRO": (0, 255, 0)
}

# --- 2. PROCESSAMENTO ---
def processar_frame(frame):
    results = model(frame, verbose=False)[0]

    contagem = {"👤 HUMANO": 0, "🐶 CACHORRO": 0, "🐱 GATO": 0}

    for box in results.boxes:
        conf = box.conf[0].item()
        if conf < CONF_THRESHOLD:
            continue

        cls_id = int(box.cls[0])
        nome = model.names[cls_id]

        label = INTERESSANTES.get(nome, "OUTRO")
        cor = CORES[label]

        x1, y1, x2, y2 = map(int, box.xyxy[0])

        # Contagem
        if label in contagem:
            contagem[label] += 1

        # Desenho
        cv2.rectangle(frame, (x1, y1), (x2, y2), cor, 2)
        texto = f"{label} {conf*100:.1f}%"
        cv2.putText(frame, texto, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, cor, 2)

    return frame, contagem

# --- 3. IMAGEM ---
def analisar_imagem(path):
    frame = cv2.imread(path)

    if frame is None:
        print("❌ Erro ao carregar imagem")
        return

    frame, contagem = processar_frame(frame)

    saida = os.path.join(OUTPUT_DIR, "proc_" + os.path.basename(path))
    cv2.imwrite(saida, frame)

    print(f"\n✅ Salvo em: {saida}")
    print(f"📊 {contagem}")

# --- 4. WEBCAM (TEMPO REAL) ---
def modo_camera():
    cap = cv2.VideoCapture(0)

    print("🎥 Pressione 'q' para sair")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame, _ = processar_frame(frame)

        cv2.imshow("IA - Tempo Real", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# --- 5. LOOP ---
if __name__ == "__main__":
    print(f"🚀 Sistema rodando em: {device.upper()}")

    while True:
        modo = input("\n1=Imagem | 2=Camera | s=Sair: ")

        if modo == "s":
            break
        elif modo == "1":
            path = input("Caminho da imagem: ").strip().replace('"', '')
            if os.path.exists(path):
                analisar_imagem(path)
            else:
                print("❌ Caminho inválido")
        elif modo == "2":
            modo_camera()