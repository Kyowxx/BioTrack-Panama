# BioAlerta Panamá (BioTrack)

Panel de alerta temprana para el monitoreo y auditoría de cobertura de fauna amenazada en Panamá (2000–2025), desarrollado como proyecto final del módulo de Python en **Samsung Innovation Campus 2026**.

## Descripción del problema

Los registros abiertos de biodiversidad suelen concentrarse en áreas de fácil acceso o con alta actividad turística, generando sesgos de muestreo y "zonas ciegas" en provincias y comarcas clave. **BioAlerta Panamá** descarga, limpia y analiza avistamientos reales desde la API abierta de **GBIF** (*Global Biodiversity Information Facility*) para identificar dónde está cayendo la cobertura de monitoreo y priorizar esfuerzos de conservación.

## Especies monitoreadas

El sistema analiza 8 especies emblemáticas y amenazadas de Panamá:
* **Águila Harpía** (*Harpia harpyja*)
* **Rana Dorada** (*Atelopus zeteki*)
* **Jaguar** (*Panthera onca*)
* **Tortuga Carey** (*Eretmochelys imbricata*)
* **Tapir Centroamericano** (*Tapirus bairdii*)
* **Quetzal Resplandeciente** (*Pharomachrus mocinno*)
* **Manatí Antillano** (*Trichechus manatus*)
* **Guacamaya Verde** (*Ara ambiguus*)

## Metodología y Modelos de IA

En lugar de comparar conteos brutos (que aumentan artificialmente por el crecimiento global de la ciencia ciudadana), el motor calcula la **cuota relativa nacional** de cada provincia o comarca por año:

1. **Limpieza y Estandarización (Pandas):** Normaliza variantes ortográficas de las 10 provincias y 3 comarcas de Panamá, filtra coordenadas válidas dentro del territorio nacional (`-83.5` a `-77.0` lon, `7.0` a `9.9` lat) y elimina registros duplicados por `gbifID`.
2. **Detección de Anomalías (Isolation Forest):** Identifica años con variaciones porcentuales atípicas en el volumen de registros nacionales.
3. **Tendencia Temporal (Regresión Lineal):** Evalúa la pendiente de la cuota de registros de cada provincia entre la primera mitad (2000–2012) y la segunda mitad (2013–2025) del período.
4. **Clasificación de Prioridad (K-Means + Reglas de Cobertura):** Combina la caída de cuota relativa (60%), la escasez de registros en los últimos 5 años (25%) y la irregularidad interanual (15%) para clasificar cada territorio en `ZONA CIEGA`, `ALTA`, `MEDIA`, `BAJA` o `SIN DATOS`.

## Estructura del proyecto

BioTrack_Panama_Samsung/
├── app_streamlit.py               # Interfaz web interactiva en Streamlit
├── bioalerta_dashboard.py         # Motor de integración y generador del dashboard HTML/Leaflet
├── avistamientos_fauna_panama.py  # Pipeline ETL (API GBIF), limpieza Pandas y modelos scikit-learn
├── resultados_gbif/
│   └── datos_gbif_guardados.csv   # Caché local de registros descargados de GBIF
├── requirements.txt               # Dependencias del proyecto
├── .gitignore                     # Exclusión de archivos temporales y caché
└── README.md                      # Documentación del proyecto

