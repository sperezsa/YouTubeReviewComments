import os
import json
import time
from collections import Counter
from typing import Literal, List
from pydantic import BaseModel, Field

from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from google import genai
from google.genai import types

# ==============================================================================
# 1. CONFIGURACIÓN DEL PROYECTO Y PARÁMETROS
# ==============================================================================
YOUTUBE_API_KEY = os.environ.get("YOUTUBE_API_KEY", "TU_YOUTUBE_API_KEY")
GCP_PROJECT_ID = os.environ.get("GOOGLE_CLOUD_PROJECT", "tu-proyecto-gcp")
GCP_LOCATION = "global"  # Región recomendada en Europa

VIDEO_ID = "1bRDiUwDLyQ"
BATCH_SIZE = 50                # Tamaño de lote óptimo para evitar truncamientos
MODEL_ID = "gemini-3-flash-preview"  # Rápido, económico y ideal para clasificación masiva
OUTPUT_FILE = f"analisis_comentarios_{VIDEO_ID}.json"


# ==============================================================================
# 2. DEFINICIÓN DEL ESQUEMA ESTRICTO (STRUCTURED OUTPUTS CON PYDANTIC)
# ==============================================================================
class ComentarioAnalizado(BaseModel):
    comment_id: str = Field(description="ID original exacto del comentario")
    sentimiento: Literal["positivo", "negativo", "neutro"] = Field(
        description="Clasificación de sentimiento dominante"
    )
    confianza: float = Field(
        description="Nivel de confianza entre 0.0 y 1.0"
    )
    entidades_detectadas: List[str] = Field(
        description="Lista de entidades o conceptos técnicos normalizados mencionados"
    )
    motivo_breve: str = Field(
        description="Justificación concisa en una frase (máx. 15 palabras)"
    )


class LoteAnalisisResponse(BaseModel):
    total_comentarios_lote: int = Field(
        description="Número exacto de comentarios procesados en este lote"
    )
    analisis_comentarios: List[ComentarioAnalizado] = Field(
        description="Lista con el análisis individual de cada comentario recibido"
    )


# ==============================================================================
# 3. INSTRUCCIÓN DE SISTEMA (SYSTEM INSTRUCTION)
# ==============================================================================
SYSTEM_INSTRUCTION = """
<ROL>
Eres un analista de datos y procesamiento del lenguaje natural (NLP) especializado en automoción, motociclismo y análisis de opinión en redes sociales. Tu trabajo es procesar lotes de comentarios de YouTube y devolver resultados estructurados, objetivos y auditables.
</ROL>

<OBJETIVO>
Analizar el listado de comentarios proporcionado sobre la prueba de la motocicleta "Voge 900 DSX" del canal "Majes en Moto" y extraer exclusivamente:
1. El conteo exacto de comentarios analizados en el lote.
2. La clasificación de sentimiento individual de cada comentario en tres únicas categorías: "positivo", "negativo" o "neutro".
3. Las entidades y conceptos técnicos normalizados mencionados en cada comentario.
</OBJETIVO>

<CRITERIOS_DE_CLASIFICACION>
- "positivo": Elogios a la moto, al vídeo, al presentador, satisfacción de propietarios, valoración favorable de la relación calidad-precio o prestaciones.
- "negativo": Quejas sobre la moto (ej. fallo de la maneta de freno, origen chino, fiabilidad, servicio posventa), críticas al vídeo o experiencias negativas. Si un comentario elogia la moto pero critica con fuerza un fallo concreto, clasifícalo según el tono dominante.
- "neutro": Preguntas técnicas sin carga emocional, dudas de compra, comparativas objetivas sin juicio de valor, bromas internas sin valoración del producto o comentarios irrelevantes.
</CRITERIOS_DE_CLASIFICACION>

<RESTRICCIONES>
1. FIDELIDAD AL DATO: No inventes, resumas ni omitas ningún comentario del lote recibido. La longitud de "analisis_comentarios" debe coincidir exactamente con los comentarios de entrada.
2. NORMALIZACIÓN DE ENTIDADES: Agrupa variantes ortográficas bajo un mismo concepto canónico:
   - "Voge", "Boge", "900DSX" -> "Voge 900 DSX"
   - "freno delantero", "bomba de freno", "recorrido muerto", "maneta" -> "Freno delantero / Maneta"
   - "reprogramación", "repro", "centralita" -> "Reprogramación (Repro)"
   - "BMW", "F900GS", "F850GS" -> "BMW (Motor/Comparativa)"
   - "calidad precio", "9000 euros", "9.000€", "barata" -> "Relación calidad-precio"
   - "modo enduro", "offroad", "campo" -> "Modo Enduro / Off-road"
   - "Majes", "Javi", "suscriptor" -> "Presentador / Prueba real"
3. CONSERVACIÓN DE ID: Mantén intacto el "comment_id" original de cada comentario.
</RESTRICCIONES>
"""


# ==============================================================================
# 4. EXTRACCIÓN DE COMENTARIOS CON YOUTUBE DATA API V3
# ==============================================================================
def extraer_comentarios_youtube(video_id: str, api_key: str) -> List[dict]:
    """Descarga todos los comentarios principales (top-level) de un vídeo."""
    youtube = build("youtube", "v3", developerKey=api_key)
    comentarios = []
    next_page_token = None

    print(f"Iniciando extracción de comentarios para el vídeo: {video_id}...")

    while True:
        try:
            request = youtube.commentThreads().list(
                part="snippet",
                videoId=video_id,
                maxResults=100,  # Máximo permitido por petición en YouTube API
                textFormat="plainText",
                pageToken=next_page_token
            )
            response = request.execute()

            for item in response.get("items", []):
                snippet = item["snippet"]["topLevelComment"]["snippet"]
                comentarios.append({
                    "comment_id": item["id"],
                    "autor": snippet.get("authorDisplayName", ""),
                    "fecha": snippet.get("publishedAt", ""),
                    "likes": snippet.get("likeCount", 0),
                    "texto": snippet.get("textDisplay", "").strip()
                })

            next_page_token = response.get("nextPageToken")
            print(f"  -> Descargados {len(comentarios)} comentarios hasta el momento...")

            if not next_page_token:
                break

        except HttpError as e:
            print(f"Error en la API de YouTube: {e}")
            break

    print(f"Extracción completada. Total descargados: {len(comentarios)}\n")
    return comentarios


# ==============================================================================
# 5. PROCESAMIENTO EN LOTES CON VERTEX AI (GEMINI + STRUCTURED OUTPUTS)
# ==============================================================================
def analizar_lote_vertex_ai(
    client: genai.Client,
    lote: List[dict],
    num_lote: int,
    total_lotes: int
) -> LoteAnalisisResponse:
    """Envía un lote de comentarios a Vertex AI aplicando el esquema Pydantic."""
    # Reducimos el payload al mínimo necesario para ahorrar tokens de entrada
    payload_reducido = [
        {"comment_id": c["comment_id"], "texto": c["texto"]}
        for c in lote
    ]

    prompt = (
        f"Analiza el siguiente lote ({num_lote}/{total_lotes}) con {len(lote)} "
        f"comentarios extraídos del vídeo ID {VIDEO_ID}:\n\n"
        f"<COMENTARIOS_INPUT>\n"
        f"{json.dumps(payload_reducido, ensure_ascii=False)}\n"
        f"</COMENTARIOS_INPUT>"
    )

    response = client.models.generate_content(
        model=MODEL_ID,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            response_mime_type="application/json",
            response_schema=LoteAnalisisResponse,
            temperature=0.1,  # Baja temperatura para máxima consistencia analítica
        ),
    )

    # Validamos y parseamos directamente contra el modelo Pydantic
    return LoteAnalisisResponse.model_validate_json(response.text)


# ==============================================================================
# 6. ORQUESTACIÓN PRINCIPAL Y AGREGACIÓN DE MÉTRICAS
# ==============================================================================
def main():
    # Paso 1: Extraer comentarios
    comentarios_crudos = extraer_comentarios_youtube(VIDEO_ID, YOUTUBE_API_KEY)
    if not comentarios_crudos:
        print("No se encontraron comentarios para analizar.")
        return

    # Mapa rápido para enriquecer luego con metadatos originales (likes, fecha, texto)
    mapa_metadatos = {c["comment_id"]: c for c in comentarios_crudos}

    # Paso 2: Inicializar cliente de Vertex AI
    client = genai.Client(
        vertexai=True,
        project=GCP_PROJECT_ID,
        location=GCP_LOCATION
    )

    # Dividir en lotes de BATCH_SIZE
    lotes = [
        comentarios_crudos[i:i + BATCH_SIZE]
        for i in range(0, len(comentarios_crudos), BATCH_SIZE)
    ]

    todos_los_analisis = []
    contador_sentimientos = Counter()
    contador_entidades = Counter()

    print(f"Procesando {len(comentarios_crudos)} comentarios en {len(lotes)} lotes en Vertex AI...")

    for idx, lote in enumerate(lotes, start=1):
        print(f"  -> Analizando lote {idx}/{len(lotes)} ({len(lote)} comentarios)...")
        try:
            resultado_lote = analizar_lote_vertex_ai(client, lote, idx, len(lotes))

            for item in resultado_lote.analisis_comentarios:
                meta = mapa_metadatos.get(item.comment_id, {})
                registro_completo = {
                    "comment_id": item.comment_id,
                    "fecha": meta.get("fecha"),
                    "likes": meta.get("likes"),
                    "texto_original": meta.get("texto"),
                    "sentimiento": item.sentimiento,
                    "confianza": item.confianza,
                    "entidades_detectadas": item.entidades_detectadas,
                    "motivo_breve": item.motivo_breve,
                }
                todos_los_analisis.append(registro_completo)
                contador_sentimientos[item.sentimiento] += 1
                contador_entidades.update(item.entidades_detectadas)

            # Pausa breve para respetar cuotas (RPM) de Vertex AI
            time.sleep(0.5)

        except Exception as e:
            print(f"  [ERROR] Fallo procesando el lote {idx}: {e}")

    # Paso 3: Consolidar el resultado final
    total_procesados = len(todos_los_analisis)
    resultado_final = {
        "video_id": VIDEO_ID,
        "total_comentarios_extraidos": len(comentarios_crudos),
        "total_comentarios_analizados": total_procesados,
        "resumen_sentimiento": {
            "positivo": contador_sentimientos["positivo"],
            "negativo": contador_sentimientos["negativo"],
            "neutro": contador_sentimientos["neutro"],
            "porcentajes": {
                k: round((v / total_procesados) * 100, 2) if total_procesados else 0
                for k, v in contador_sentimientos.items()
            }
        },
        "top_20_entidades_recurrentes": [
            {"entidad": entidad, "menciones": conteo}
            for entidad, conteo in contador_entidades.most_common(20)
        ],
        "detalle_comentarios": todos_los_analisis
    }

    # Guardar salida en JSON
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(resultado_final, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 60)
    print("ANÁLISIS FINALIZADO CON ÉXITO")
    print("=" * 60)
    print(f"Archivo generado : {OUTPUT_FILE}")
    print(f"Total analizados : {total_procesados}")
    print(f"Sentimientos     : {dict(contador_sentimientos)}")
    print("Top 5 Entidades  :")
    for ent, count in contador_entidades.most_common(5):
        print(f"  - {ent}: {count} menciones")


if __name__ == "__main__":
    main()

