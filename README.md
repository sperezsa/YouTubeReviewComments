# Analisis de comentarios de YouTube con Gemini

Script en Python que descarga los comentarios principales de un video de YouTube,
los clasifica por sentimiento mediante Gemini en Vertex AI y genera un informe
JSON con las entidades recurrentes.

Los comentarios y el fichero de resultados se mantienen en local. Este
repositorio incluye el codigo fuente y el resumen de uso; no incluye datasets,
comentarios descargados ni resultados generados.

## Flujo del proceso

1. Obtiene los comentarios principales de YouTube Data API v3.
2. Los agrupa en lotes de 50 comentarios.
3. Envia cada lote a Gemini en Vertex AI.
4. Clasifica el sentimiento como `positivo`, `negativo` o `neutro`.
5. Extrae entidades normalizadas y una breve justificacion.
6. Guarda resumenes y detalle en `analisis_comentarios_<VIDEO_ID>.json`.

## Requisitos

- Python 3.10 o posterior.
- Un proyecto de Google Cloud con Vertex AI habilitado.
- Una API key de YouTube Data API v3.
- Facturacion habilitada en Google Cloud.

Instalacion de dependencias:

```powershell
python -m pip install google-api-python-client google-genai pydantic
```

## Configuracion

En Windows PowerShell, configura las variables antes de ejecutar el script:

```powershell
$env:YOUTUBE_API_KEY = "TU_API_KEY_DE_YOUTUBE"
$env:GOOGLE_CLOUD_PROJECT = "TU_PROJECT_ID_DE_GOOGLE_CLOUD"
gcloud auth application-default login
```

El script utiliza estas variables:

| Variable | Uso |
|---|---|
| `YOUTUBE_API_KEY` | Autenticacion de YouTube Data API v3 |
| `GOOGLE_CLOUD_PROJECT` | Proyecto de Google Cloud usado por Vertex AI |

Si no se encuentran, el script utiliza los marcadores de ejemplo incluidos en el
codigo. Debes configurar valores reales antes de ejecutarlo.

El identificador del video, el modelo, el lote y la region se encuentran en la
seccion de configuracion inicial del script.

## Ejecucion

Desde la raiz del proyecto:

```powershell
python analizar_comentarios_yt.py
```

La ejecucion muestra el progreso en consola y crea localmente:

```text
analisis_comentarios_<VIDEO_ID>.json
```

El JSON incluye el numero de comentarios extraidos y analizados, porcentajes de
sentimiento, entidades recurrentes y el detalle de cada comentario procesado.

## Credenciales y datos

- No se deben incluir API keys ni tokens en el repositorio.
- Las variables de entorno son locales a la terminal o al sistema.
- Los comentarios descargados pueden contener datos personales aportados por
  sus usuarios. Mantenlos fuera del control de versiones.
- El texto completo, los identificadores de comentarios y los resultados
  generados no deben subirse a GitHub sin una revision expresa y una base legal
  o permisiva para su uso.
- El uso de YouTube Data API y Vertex AI esta sujeto a cuotas, facturacion y
  condiciones propias de Google.

## Limitaciones

- Solo analiza comentarios principales de nivel superior, y no descarga respuestas a comentarios.
- Los resultados de sentimiento y entidades son inferencias del modelo y pueden contener errores.
- Los lotes que fallen se omiten del JSON final y se informan por consola.
- El modelo y el video estan configurados directamente en el codigo y pueden modificarse antes de ejecutar el analisis.
