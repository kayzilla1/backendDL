import io

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from transformers import MobileViTForImageClassification, MobileViTImageProcessor

# Rutas locales del modelo y su procesador
MODEL_DIR = "modelo"
PROCESSOR_DIR = "procesador_modelo"

# Inicializar la aplicación de FastAPI
app = FastAPI(
    title="API de Reconocimiento de Imágenes",
    description=(
        "API para clasificar imágenes utilizando un modelo MobileViT"
        " entrenado con 10 clases."
    ),
    version="2.0",
)

# Configurar CORS (Permite que aplicaciones web externas o frontends se conecten sin problemas)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Puedes restringirlo si lo necesitas
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Variables globales para el modelo, el procesador y las clases
model = None
processor = None
id2label = {}
class_names = []


@app.on_event("startup")
async def load_model_and_processor():
  global model, processor, id2label, class_names
  try:
    # Cargar el procesador de imágenes desde /procesador_modelo
    processor = MobileViTImageProcessor.from_pretrained(PROCESSOR_DIR)

    # Cargar el modelo MobileViT desde /modelo (pesos en model.safetensors)
    model = MobileViTForImageClassification.from_pretrained(MODEL_DIR)
    model.eval()

    # Las etiquetas vienen definidas en modelo/config.json
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    class_names = [id2label[i] for i in sorted(id2label)]

    print(
        "¡Modelo y procesador cargados con éxito! Clases totales:"
        f" {len(class_names)}"
    )
  except Exception as e:
    print(f"Error al cargar el modelo o el procesador: {e}")


@app.get("/")
def home():
  return {
      "estado": "activo",
      "mensaje": "La API de reconocimiento de 10 clases está funcionando.",
  }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
  # 1. Validar que el archivo sea una imagen
  if not file.content_type.startswith("image/"):
    raise HTTPException(
        status_code=400,
        detail=(
            "El archivo proporcionado no es una imagen válida (debe ser JPEG,"
            " PNG, etc.)."
        ),
    )

  if model is None or processor is None or not class_names:
    raise HTTPException(
        status_code=500,
        detail=(
            "El modelo o el procesador no se cargaron correctamente en el"
            " servidor."
        ),
    )

  try:
    # 2. Leer la imagen enviada y convertirla a RGB (3 canales)
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    # 3. Preprocesar con el mismo procesador usado en el entrenamiento
    #    (redimensiona, recorta a 256x256, reescala y normaliza)
    inputs = processor(images=image, return_tensors="pt")

    # 4. Realizar la predicción
    with torch.inference_mode():
      outputs = model(**inputs)

    # 5. Convertir logits a probabilidades con softmax
    probabilities = torch.softmax(outputs.logits, dim=-1)[0]
    predicted_index = int(torch.argmax(probabilities).item())
    confidence = float(probabilities[predicted_index].item())

    # 6. Buscar el nombre real de la clase
    predicted_class_name = id2label[predicted_index]

    return {
        "clase_predicha": predicted_class_name,
        "probabilidad": round(confidence * 100, 2),  # Porcentaje de confianza
    }

  except Exception as e:
    raise HTTPException(
        status_code=500, detail=f"Ocurrió un error al procesar la imagen: {str(e)}"
    )
