"""
TENDENCIA DE AVISTAMIENTOS DE FAUNA AMENAZADA EN PANAMA
"""

import re
import time
import unicodedata
from pathlib import Path
import matplotlib

matplotlib.use("Agg")  # guarda los graficos como imagen sin abrir ventanas
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LinearRegression


# ============================================================
# CONFIGURACION DEL PROYECTO 
# ============================================================

ESPECIES = {
    "Águila Harpía": "Harpia harpyja",
    "Rana Dorada": "Atelopus zeteki",
    "Jaguar": "Panthera onca",
    "Tortuga Carey": "Eretmochelys imbricata",
    "Tapir Centroamericano": "Tapirus bairdii",
    "Quetzal Resplandeciente": "Pharomachrus mocinno",
    "Manatí Antillano": "Trichechus manatus",
    "Guacamaya Verde": "Ara ambiguus",
}

URL_GBIF = "https://api.gbif.org/v1/occurrence/search"
ANIO_INICIAL = 2000
# Se usa el ultimo anio COMPLETO: un anio en curso tiene pocos registros y
# haria parecer que hay una "caida" que en realidad no existe.
ANIO_FINAL = 2025
TAMANO_PAGINA = 300            # maximo permitido por GBIF
LIMITE_POR_ESPECIE = None      # None = todos; o un numero (ej. 5000)
PAUSA_ENTRE_CONSULTAS = 0.2    # segundos, para ser amables con la API

MIN_REGISTROS_PROVINCIA = 30   # menos que esto = "datos insuficientes"
PESOS_PRIORIDAD = {"caida": 0.6, "pocos_recientes": 0.25, "irregular": 0.15}
ANIOS_RECIENTES = 5

# Las 13 provincias y comarcas: todas aparecen siempre en la tabla, aunque
# tengan 0 registros (esas son las "zonas ciegas").
PROVINCIAS_PANAMA = [
    "Bocas del Toro", "Coclé", "Colón", "Chiriquí", "Darién", "Herrera",
    "Los Santos", "Panamá", "Panamá Oeste", "Veraguas",
    "Emberá-Wounaan", "Guna Yala", "Ngäbe-Buglé",
]
UMBRAL_SILENCIO = 20           # menos de esto y sin registros recientes
UMBRAL_SUBREPORTADO = 50       # menos de esto = pocos datos

# Tipo de registro de GBIF -> nombre entendible
TIPO_HUMANO = "Observación humana (incluye ciencia ciudadana)"
TIPOS_REGISTRO = {
    "HUMAN_OBSERVATION": TIPO_HUMANO,
    "PRESERVED_SPECIMEN": "Espécimen de museo o colección",
    "MACHINE_OBSERVATION": "Sensores / cámaras trampa",
    "OBSERVATION": "Observación general",
}

CARPETA_RESULTADOS = Path(__file__).resolve().parent / "resultados_gbif"

# Colores (paleta sobria, un tono principal y uno de alerta)
AZUL = "#257de0"
NARANJA = "#f47230"
AMARILLO = "#f2a600"
GRIS = "#666666"
COLOR_NIVEL = {"ALTA": NARANJA, "MEDIA": AMARILLO, "BAJA": AZUL}
FONDO_NIVEL = {
    "ZONA CIEGA": "#f6c9c9",
    "ALTA": "#fde3d6",
    "MEDIA": "#fdf0cc",
    "BAJA": "#dcebfb",
    "SIN DATOS": "#eeeeee",
}


# ============================================================
# 1. DESCARGA DE DATOS DESDE LA API DE GBIF
# ============================================================

def descargar_datos_gbif(especies, limite_por_especie=None):
    """Consulta la API de GBIF pagina por pagina y devuelve un DataFrame."""
    registros = []
    sesion = requests.Session()

    for nombre_comun, nombre_cientifico in especies.items():
        print(f"\nConsultando {nombre_comun} ({nombre_cientifico})...")
        offset = 0
        descargados = 0

        while True:
            limite_pagina = TAMANO_PAGINA
            if limite_por_especie is not None:
                restantes = limite_por_especie - descargados
                if restantes <= 0:
                    break
                limite_pagina = min(TAMANO_PAGINA, restantes)

            params = {
                "country": "PA",
                "scientificName": nombre_cientifico,
                "hasCoordinate": "true",
                "year": f"{ANIO_INICIAL},{ANIO_FINAL}",
                "limit": limite_pagina,
                "offset": offset,
            }

            try:
                respuesta = sesion.get(URL_GBIF, params=params, timeout=30)
                respuesta.raise_for_status()
                datos = respuesta.json()
            except requests.RequestException as error:
                print(f"  -> No se pudo completar la consulta: {error}")
                break
            except ValueError:
                print("  -> La API devolvió algo que no es JSON válido.")
                break

            resultados = datos.get("results", [])
            if not resultados:
                break

            for fila in resultados:
                fila["nombre_comun"] = nombre_comun
                fila["nombre_cientifico_consultado"] = nombre_cientifico

            registros.extend(resultados)
            descargados += len(resultados)
            offset += len(resultados)

            if datos.get("endOfRecords", False):
                break
            if offset >= 100000:  # limite de paginacion de GBIF
                print("  -> Se alcanzó el límite de paginación de GBIF.")
                break
            time.sleep(PAUSA_ENTRE_CONSULTAS)

        print(f"  -> Descargados: {descargados} registros.")

    sesion.close()
    return pd.DataFrame(registros)


# ============================================================
# 2. LIMPIEZA Y ESTANDARIZACION
# ============================================================

# Clave = nombre sin tildes y en minusculas; valor = nombre oficial.
PROVINCIAS_OFICIALES = {
    "darien": "Darién",
    "veraguas": "Veraguas",
    "veraquas": "Veraguas",
    "cocle": "Coclé",
    "panama": "Panamá",
    "panama oeste": "Panamá Oeste",
    "colon": "Colón",
    "chiriqui": "Chiriquí",
    "bocas del toro": "Bocas del Toro",
    "los santos": "Los Santos",
    "herrera": "Herrera",
    "embera": "Emberá-Wounaan",
    "embera-wounaan": "Emberá-Wounaan",
    "embera wounaan": "Emberá-Wounaan",
    "kuna yala": "Guna Yala",
    "guna yala": "Guna Yala",
    "san blas": "Guna Yala",
    "ngabe-bugle": "Ngäbe-Buglé",
    "ngobe-bugle": "Ngäbe-Buglé",
    "ngabe bugle": "Ngäbe-Buglé",
    "ngobe bugle": "Ngäbe-Buglé",
}


def _sin_tildes(texto):
    descompuesto = unicodedata.normalize("NFKD", texto)
    return "".join(c for c in descompuesto if not unicodedata.combining(c))


def normalizar_provincia(valor):
    """Unifica escrituras distintas ('Panama', 'Panamá province', ...)."""
    if pd.isna(valor) or not str(valor).strip():
        return "Sin provincia"
    texto = _sin_tildes(str(valor)).lower().strip()
    texto = re.sub(r"\b(province|provincia|prov\.?|comarca)\b", "", texto)
    texto = re.sub(r"\s+", " ", texto).strip(" ,.-")
    return PROVINCIAS_OFICIALES.get(texto, str(valor).strip().title())


def limpiar_datos(df):
    if df.empty:
        return pd.DataFrame()

    columnas = [
        "gbifID", "nombre_comun", "nombre_cientifico_consultado",
        "scientificName", "year", "month", "stateProvince", "basisOfRecord",
        "decimalLatitude", "decimalLongitude",
    ]
    df_limpio = df[[c for c in columnas if c in df.columns]].copy()

    # Garantizar que existan las columnas opcionales
    for col in ("stateProvince", "basisOfRecord"):
        if col not in df_limpio.columns:
            df_limpio[col] = np.nan

    # Anio numerico dentro del rango pedido
    df_limpio["year"] = pd.to_numeric(df_limpio["year"], errors="coerce")
    df_limpio = df_limpio.dropna(subset=["year"]).copy()
    df_limpio["year"] = df_limpio["year"].astype(int)
    df_limpio = df_limpio[df_limpio["year"].between(ANIO_INICIAL, ANIO_FINAL)]

    for col in ("decimalLatitude", "decimalLongitude"):
        if col in df_limpio.columns:
            df_limpio[col] = pd.to_numeric(df_limpio[col], errors="coerce")

    df_limpio["provincia_limpia"] = df_limpio["stateProvince"].apply(
        normalizar_provincia
    )
    df_limpio["basisOfRecord"] = (
        df_limpio["basisOfRecord"].fillna("NO_ESPECIFICADO").astype(str).str.strip()
    )
    df_limpio["tipo_monitoreo"] = (
        df_limpio["basisOfRecord"].map(TIPOS_REGISTRO).fillna("Otro tipo de registro")
    )

    if "gbifID" in df_limpio.columns:
        df_limpio = df_limpio.drop_duplicates(subset=["gbifID"], keep="first")

    return df_limpio.reset_index(drop=True)


# ============================================================
# 3. ANALISIS CON PANDAS
# ============================================================

def _contar(df, columna):
    return (
        df.groupby(columna).size().reset_index(name="cantidad_registros")
        .sort_values("cantidad_registros", ascending=False)
        .reset_index(drop=True)
    )


def analizar_datos(df):
    """Agrupaciones basicas: por anio, especie, provincia y tipo."""
    anios = list(range(ANIO_INICIAL, ANIO_FINAL + 1))

    por_anio = (
        df.groupby("year").size().reindex(anios, fill_value=0)
        .rename_axis("year").reset_index(name="cantidad_registros")
    )

    con_provincia = df[df["provincia_limpia"] != "Sin provincia"]
    if con_provincia.empty:
        provincia_anio = pd.DataFrame(0, index=PROVINCIAS_PANAMA, columns=anios)
    else:
        provincia_anio = pd.pivot_table(
            con_provincia, index="provincia_limpia", columns="year",
            values="nombre_comun", aggfunc="count", fill_value=0,
        ).reindex(columns=anios, fill_value=0)
    # Siempre las 13 provincias (las que no tienen datos quedan en 0)
    todas = list(dict.fromkeys(list(provincia_anio.index) + PROVINCIAS_PANAMA))
    provincia_anio = provincia_anio.reindex(index=todas, fill_value=0)
    provincia_anio = provincia_anio.loc[
        provincia_anio.sum(axis=1).sort_values(ascending=False, kind="stable").index
    ]

    # Concentracion: que porcentaje de los registros esta en pocas provincias
    por_provincia = _contar(df, "provincia_limpia")
    conocidas = por_provincia[por_provincia["provincia_limpia"] != "Sin provincia"]
    total_conocido = conocidas["cantidad_registros"].sum()
    top3 = conocidas.head(3)
    concentracion = {
        "top3_nombres": list(top3["provincia_limpia"]),
        "top3_porcentaje": (
            100 * top3["cantidad_registros"].sum() / total_conocido
            if total_conocido else 0.0
        ),
        "sin_provincia_pct": 100 * (
            1 - total_conocido / max(len(df), 1)
        ),
        "pct_humana": 100 * float((df["tipo_monitoreo"] == TIPO_HUMANO).mean()),
    }

    return {
        "por_anio": por_anio,
        "por_especie": _contar(df, "nombre_comun"),
        "por_provincia": por_provincia,
        "por_tipo": _contar(df, "tipo_monitoreo"),
        "provincia_anio": provincia_anio,
        "concentracion": concentracion,
    }


# ============================================================
# 4. INTELIGENCIA ARTIFICIAL 
# ============================================================

def _normalizar_0_1(serie):
    """Escala una serie al rango 0-1 (0 = minimo, 1 = maximo)."""
    rango = serie.max() - serie.min()
    if rango == 0:
        return serie * 0.0
    return (serie - serie.min()) / rango


def detectar_anios_atipicos(por_anio):
    """Isolation Forest sobre el cambio porcentual anual de registros."""
    datos = por_anio.copy()
    datos["cambio_pct"] = (
        datos["cantidad_registros"].pct_change().replace([np.inf, -np.inf], np.nan)
    )
    validos = datos.dropna(subset=["cambio_pct"]).copy()
    datos["atipico"] = False
    if len(validos) >= 8:
        modelo = IsolationForest(contamination=0.1, random_state=42)
        validos["atipico"] = modelo.fit_predict(validos[["cambio_pct"]]) == -1
        datos.loc[validos.index, "atipico"] = validos["atipico"]
    return datos


def diagnosticar_provincia(fila):
    """Estado de vigilancia y accion recomendada (reglas + resultado de la IA)."""
    total = fila["registros"]
    recientes = fila["registros_recientes"]
    nivel = fila["prioridad"]
    if total == 0:
        return ("ZONA CIEGA CRÍTICA",
                "Sin ningún registro en GBIF. Digitalizar inventarios locales y "
                "organizar brigadas de muestreo.")
    if total < UMBRAL_SILENCIO and recientes == 0:
        return ("ALERTA DE SILENCIO",
                "Hubo registros pasados pero ninguno reciente. Verificar pérdida "
                "de hábitat o abandono del monitoreo.")
    if total < UMBRAL_SUBREPORTADO:
        return ("SUB-REPORTADA",
                "Pocos datos para su extensión. Instalar cámaras trampa y "
                "capacitar a guardaparques.")
    if nivel == "ALTA":
        return ("PÉRDIDA DE REGISTROS",
                "Su peso en los registros del país cae con los años. Reforzar "
                "patrullajes y la recolección de reportes locales.")
    if nivel == "MEDIA":
        return ("VIGILAR",
                "Señales moderadas. Dar seguimiento cada año y comparar con "
                "las provincias vecinas.")
    if nivel == "BAJA":
        return ("MONITOREO ACTIVO",
                "Buena cobertura. Formalizar un muestreo científico para no "
                "depender solo de observadores ocasionales.")
    return ("DATOS INSUFICIENTES",
            "Pocos registros para evaluar la tendencia. Aumentar el monitoreo.")


def modelo_prioridad_provincias(provincia_anio):
    """
    Para cada provincia calcula:
      - su CUOTA: % de los registros nacionales de cada anio que le
        corresponden. Usar la cuota (y no el conteo bruto) evita confundir
        'mas observadores en todo el pais' con 'mas animales'.
      - su TENDENCIA con una regresion lineal de la cuota contra el anio.
      - un PUNTAJE de prioridad (caida + pocos registros recientes +
        anios sin registros) y lo agrupa con K-Means en ALTA/MEDIA/BAJA.
    """
    anios = np.array(provincia_anio.columns, dtype=int)
    total_anio = provincia_anio.sum(axis=0)
    cuota = provincia_anio.div(total_anio.replace(0, np.nan), axis=1) * 100

    mitad = (ANIO_INICIAL + ANIO_FINAL) // 2
    periodo_a = [a for a in anios if a <= mitad]
    periodo_b = [a for a in anios if a > mitad]
    recientes = [a for a in anios if a > ANIO_FINAL - ANIOS_RECIENTES]
    validos = total_anio.to_numpy() > 0

    filas = []
    for provincia, fila in provincia_anio.iterrows():
        total = int(fila.sum())
        base = {
            "provincia": provincia,
            "registros": total,
            "anios_con_registros": int((fila > 0).sum()),
            "registros_recientes": int(fila[recientes].sum()),
        }
        if total < MIN_REGISTROS_PROVINCIA:
            base["modelado"] = False
            filas.append(base)
            continue

        cuota_a = 100 * fila[periodo_a].sum() / max(total_anio[periodo_a].sum(), 1)
        cuota_b = 100 * fila[periodo_b].sum() / max(total_anio[periodo_b].sum(), 1)
        if cuota_a > 0:
            cambio_rel = float(np.clip((cuota_b - cuota_a) / cuota_a * 100, -100, 200))
        else:
            cambio_rel = 200.0 if cuota_b > 0 else 0.0

        reg = LinearRegression().fit(
            anios[validos].reshape(-1, 1), cuota.loc[provincia].to_numpy()[validos]
        )
        proyeccion = float(np.clip(reg.predict([[ANIO_FINAL + 3]])[0], 0, 100))

        base.update({
            "modelado": True,
            "cuota_inicial": cuota_a,
            "cuota_reciente": cuota_b,
            "cambio_cuota_pp": cuota_b - cuota_a,
            "cambio_relativo_pct": cambio_rel,
            "pendiente_pp_anio": float(reg.coef_[0]),
            f"cuota_proyectada_{ANIO_FINAL + 3}": proyeccion,
        })
        filas.append(base)

    tabla = pd.DataFrame(filas)
    modelables = tabla[tabla["modelado"]].copy()

    if not modelables.empty:
        # Tres componentes entre 0 y 1 (1 = mas preocupante)
        modelables["c_caida"] = _normalizar_0_1(-modelables["cambio_relativo_pct"])
        modelables["c_recientes"] = 1 - _normalizar_0_1(
            np.log1p(modelables["registros_recientes"])
        )
        modelables["c_irregular"] = 1 - _normalizar_0_1(
            modelables["anios_con_registros"]
        )
        w = PESOS_PRIORIDAD
        modelables["puntaje"] = 100 * (
            w["caida"] * modelables["c_caida"]
            + w["pocos_recientes"] * modelables["c_recientes"]
            + w["irregular"] * modelables["c_irregular"]
        )

        # K-Means agrupa las provincias con puntajes parecidos; el grupo con
        # mayor puntaje promedio es el de prioridad ALTA.
        componentes = modelables[["puntaje"]]
        k = min(3, len(modelables))
        if k >= 2:
            grupos = KMeans(n_clusters=k, n_init=10, random_state=42)
            modelables["grupo"] = grupos.fit_predict(componentes)
            orden = (
                modelables.groupby("grupo")["puntaje"].mean()
                .sort_values(ascending=False).index.tolist()
            )
            nombres = {2: ["ALTA", "BAJA"], 3: ["ALTA", "MEDIA", "BAJA"]}[k]
            modelables["prioridad"] = modelables["grupo"].map(
                {g: nombres[i] for i, g in enumerate(orden)}
            )
        else:
            modelables["prioridad"] = "MEDIA"

        motivos = ["Cae su cuota de registros", "Pocos registros recientes",
                   "Monitoreo irregular (años sin datos)"]
        contrib = pd.DataFrame({
            0: w["caida"] * modelables["c_caida"],
            1: w["pocos_recientes"] * modelables["c_recientes"],
            2: w["irregular"] * modelables["c_irregular"],
        })
        modelables["motivo"] = contrib.idxmax(axis=1).map(dict(enumerate(motivos)))
        modelables.loc[modelables["prioridad"] == "BAJA", "motivo"] = "Sin señales de alerta"

        tabla = tabla.merge(
            modelables[["provincia", "puntaje", "prioridad", "motivo",
                        "c_caida", "c_recientes", "c_irregular"]],
            on="provincia", how="left",
        )
    else:
        for col in ("puntaje", "prioridad", "motivo"):
            tabla[col] = np.nan

    for col in ("cuota_inicial", "cuota_reciente", "cambio_cuota_pp",
                "cambio_relativo_pct"):
        if col not in tabla.columns:
            tabla[col] = np.nan
    tabla["prioridad"] = tabla["prioridad"].fillna("SIN DATOS")
    tabla["motivo"] = tabla["motivo"].fillna("Menos de "
                                             f"{MIN_REGISTROS_PROVINCIA} registros")
    ciegas = tabla["registros"] == 0
    tabla.loc[ciegas, "prioridad"] = "ZONA CIEGA"
    tabla.loc[ciegas, "motivo"] = "Sin ningún registro en GBIF"
    diagnostico = tabla.apply(diagnosticar_provincia, axis=1)
    tabla["estado_vigilancia"] = [d[0] for d in diagnostico]
    tabla["accion_recomendada"] = [d[1] for d in diagnostico]
    tabla["_orden"] = tabla["prioridad"].map(
        {"ZONA CIEGA": 0, "ALTA": 1, "MEDIA": 2, "BAJA": 3, "SIN DATOS": 4}
    )
    tabla = tabla.sort_values(
        ["_orden", "puntaje"], ascending=[True, False]
    ).drop(columns="_orden").reset_index(drop=True)
    return tabla, cuota


def tabla_presentable(tabla, con_accion=False):
    """Version limpia y legible de la tabla de prioridad."""
    t = tabla.copy()
    fmt = pd.DataFrame({
        "Provincia / comarca": t["provincia"],
        "Registros": t["registros"].map("{:,}".format),
        "Cuota 1.ª mitad": t["cuota_inicial"].map(
            lambda v: "-" if pd.isna(v) else f"{v:.1f}%"),
        "Cuota 2.ª mitad": t["cuota_reciente"].map(
            lambda v: "-" if pd.isna(v) else f"{v:.1f}%"),
        "Cambio": t["cambio_relativo_pct"].map(
            lambda v: "-" if pd.isna(v) else f"{v:+.0f}%"),
        f"Últimos {ANIOS_RECIENTES} años": t["registros_recientes"].map("{:,}".format),
        "Puntaje": t["puntaje"].map(lambda v: "-" if pd.isna(v) else f"{v:.0f}"),
        "Prioridad": t["prioridad"],
        "Estado de vigilancia": t["estado_vigilancia"],
    })
    if con_accion:
        fmt["Acción recomendada"] = t["accion_recomendada"]
    return fmt


# ============================================================
# 5. GRAFICOS
# ============================================================

def _estilo():
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#bbbbbb", "axes.labelcolor": "#333333",
        "xtick.color": "#555555", "ytick.color": "#555555",
        "axes.titlesize": 13, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "font.size": 10,
        "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
    })


def _guardar(nombre):
    plt.tight_layout()
    plt.savefig(CARPETA_RESULTADOS / nombre, dpi=150)
    plt.close()


def _barras_horizontales(datos, etiqueta, titulo, xlabel, archivo,
                         alto=5.5, color=AZUL):
    datos = datos.sort_values("cantidad_registros")
    plt.figure(figsize=(9, alto))
    barras = plt.barh(datos[etiqueta], datos["cantidad_registros"], color=color)
    plt.gca().grid(axis="y", visible=False)
    maximo = datos["cantidad_registros"].max()
    for barra, valor in zip(barras, datos["cantidad_registros"]):
        plt.text(valor + maximo * 0.01, barra.get_y() + barra.get_height() / 2,
                 f"{valor:,}", va="center", fontsize=9, color="#333333")
    plt.xlim(0, maximo * 1.12)
    plt.title(titulo)
    plt.xlabel(xlabel)
    _guardar(archivo)


def grafico_anual(anual):
    plt.figure(figsize=(10, 5))
    plt.plot(anual["year"], anual["cantidad_registros"], color=AZUL,
             linewidth=2, marker="o", markersize=5)
    atipicos = anual[anual["atipico"]]
    if not atipicos.empty:
        plt.scatter(atipicos["year"], atipicos["cantidad_registros"],
                    s=110, color=NARANJA, zorder=5, edgecolor="white",
                    linewidth=1.5, label="Año atípico (detectado por IA)")
        for _, f in atipicos.iterrows():
            plt.annotate(int(f["year"]), (f["year"], f["cantidad_registros"]),
                         textcoords="offset points", xytext=(0, 9),
                         ha="center", fontsize=9, color="#333333")
        plt.legend(frameon=False, loc="upper left")
    plt.title("Registros de fauna amenazada por año en Panamá")
    plt.xlabel("Año")
    plt.ylabel("Cantidad de registros")
    _guardar("avistamientos_por_anio.png")


def grafico_mapa_calor(matriz):
    if matriz.empty:
        return
    valores = np.log1p(matriz.values)
    plt.figure(figsize=(12, max(4.5, len(matriz) * 0.45)))
    imagen = plt.imshow(valores, aspect="auto", cmap="Blues")
    barra = plt.colorbar(imagen, pad=0.02)
    barra.set_label("Registros (escala logarítmica)")
    plt.yticks(range(len(matriz.index)), matriz.index)
    plt.xticks(range(len(matriz.columns)), matriz.columns, rotation=60)
    plt.gca().grid(False)
    plt.title("Registros por provincia/comarca y año")
    _guardar("provincia_por_anio.png")


def grafico_cambio_cuota(tabla):
    datos = tabla.dropna(subset=["cambio_relativo_pct"]).sort_values(
        "cambio_relativo_pct")
    if datos.empty:
        return
    colores = [NARANJA if v < 0 else AZUL for v in datos["cambio_relativo_pct"]]
    plt.figure(figsize=(9, max(4, len(datos) * 0.5)))
    plt.barh(datos["provincia"], datos["cambio_relativo_pct"], color=colores)
    plt.axvline(0, color="#888888", linewidth=1)
    for y, v in enumerate(datos["cambio_relativo_pct"]):
        plt.text(v + (4 if v >= 0 else -4), y, f"{v:+.0f}%", va="center",
                 ha="left" if v >= 0 else "right", fontsize=9)
    plt.gca().grid(axis="y", visible=False)
    margen = max(abs(datos["cambio_relativo_pct"]).max() * 0.2, 10)
    plt.xlim(datos["cambio_relativo_pct"].min() - margen,
             datos["cambio_relativo_pct"].max() + margen)
    plt.title("Cambio en la cuota de registros (1.ª vs 2.ª mitad del período)")
    plt.xlabel("Naranja = pierde peso en los registros · Azul = gana peso")
    _guardar("cambio_cuota_provincias.png")


def grafico_grupos_ia(tabla):
    datos = tabla[tabla["prioridad"].isin(COLOR_NIVEL)].copy()
    if datos.empty:
        return
    plt.figure(figsize=(10, 6))
    for nivel, color in COLOR_NIVEL.items():
        sub = datos[datos["prioridad"] == nivel]
        if sub.empty:
            continue
        plt.scatter(sub["cambio_relativo_pct"], sub["registros_recientes"] + 1,
                    s=140, color=color, edgecolor="white", linewidth=1.5,
                    label=f"Prioridad {nivel}", zorder=3)
        for _, f in sub.iterrows():
            plt.annotate(f["provincia"],
                         (f["cambio_relativo_pct"], f["registros_recientes"] + 1),
                         textcoords="offset points", xytext=(8, 5), fontsize=9)
    plt.axvline(0, color="#888888", linewidth=1)
    plt.yscale("log")
    plt.xlabel("Cambio relativo de la cuota de registros (%)")
    plt.ylabel(f"Registros en los últimos {ANIOS_RECIENTES} años (escala log)")
    plt.title("Grupos de prioridad de monitoreo (K-Means)")
    plt.legend(frameon=False)
    _guardar("grupos_ia_provincias.png")


def grafico_tabla_prioridad(tabla):
    """La tabla final, ordenada y con colores por nivel de prioridad."""
    pres = tabla_presentable(tabla)
    n = len(pres)
    fig, ax = plt.subplots(figsize=(15, 1.9 + 0.5 * n))
    ax.axis("off")
    ax.text(0, 1.04, "Prioridad de monitoreo por provincia/comarca",
            transform=ax.transAxes, fontsize=15, fontweight="bold", color="#191919")
    ax.text(0, 0.995,
            "Ordenado de mayor a menor prioridad · generado con regresión lineal y K-Means",
            transform=ax.transAxes, fontsize=10, color=GRIS, va="bottom")

    colores = []
    for _, fila in tabla.iterrows():
        base = FONDO_NIVEL.get(fila["prioridad"], "white")
        colores.append(["white"] * (pres.shape[1] - 2) + [base, "white"])

    t = ax.table(cellText=pres.values, colLabels=pres.columns, cellColours=colores,
                 cellLoc="center", loc="upper center", bbox=[0, 0, 1, 0.93])
    t.auto_set_font_size(False)
    t.set_fontsize(10)
    anchos = [0.15, 0.08, 0.09, 0.09, 0.07, 0.10, 0.07, 0.11, 0.24]
    for (r, c), celda in t.get_celld().items():
        celda.set_width(anchos[c])
        celda.set_edgecolor("#dddddd")
        if r == 0:
            celda.set_facecolor(AZUL)
            celda.set_text_props(color="white", fontweight="bold")
        else:
            if c == 0:
                celda.set_text_props(ha="left", fontweight="bold")
                celda._loc = "left"
            if c == pres.shape[1] - 1:
                celda._loc = "left"
            if c == pres.shape[1] - 2:
                celda.set_text_props(fontweight="bold")
    plt.savefig(CARPETA_RESULTADOS / "tabla_prioridad_monitoreo.png",
                dpi=150, bbox_inches="tight")
    plt.close()


# ============================================================
# 6. EXPORTAR RESULTADOS
# ============================================================

def guardar_excel(hojas):
    """Excel con formato: encabezado azul, columnas ajustadas, prioridad en color."""
    ruta = CARPETA_RESULTADOS / "resultados_fauna_panama.xlsx"
    try:
        from openpyxl.styles import Alignment, Font, PatternFill
    except ImportError:
        print("  (Para el Excel con formato instala: pip install openpyxl)")
        return

    with pd.ExcelWriter(ruta, engine="openpyxl") as escritor:
        for nombre, tabla in hojas.items():
            tabla.to_excel(escritor, sheet_name=nombre, index=False)
            hoja = escritor.sheets[nombre]
            for celda in hoja[1]:
                celda.font = Font(bold=True, color="FFFFFF")
                celda.fill = PatternFill("solid", fgColor="257DE0")
                celda.alignment = Alignment(horizontal="center", vertical="center")
            for col in hoja.columns:
                ancho = max(len(str(c.value)) if c.value is not None else 0 for c in col)
                hoja.column_dimensions[col[0].column_letter].width = min(ancho + 3, 45)
            hoja.freeze_panes = "A2"
            encabezados = [c.value for c in hoja[1]]
            if "Prioridad" in encabezados:
                idx = encabezados.index("Prioridad") + 1
                for fila in hoja.iter_rows(min_row=2, min_col=idx, max_col=idx):
                    celda = fila[0]
                    relleno = FONDO_NIVEL.get(celda.value, "FFFFFF").lstrip("#")
                    celda.fill = PatternFill("solid", fgColor=relleno)
                    celda.font = Font(bold=True)
                    celda.alignment = Alignment(horizontal="center")


def guardar_resultados(df, analisis, tabla_ia, anual, cuota):
    CARPETA_RESULTADOS.mkdir(exist_ok=True)
    csv = dict(index=False, encoding="utf-8-sig")

    df.to_csv(CARPETA_RESULTADOS / "registros_limpios.csv", **csv)
    analisis["por_anio"].to_csv(CARPETA_RESULTADOS / "registros_por_anio.csv", **csv)
    analisis["por_especie"].to_csv(CARPETA_RESULTADOS / "registros_por_especie.csv", **csv)
    analisis["por_provincia"].to_csv(CARPETA_RESULTADOS / "registros_por_provincia.csv", **csv)
    analisis["por_tipo"].to_csv(CARPETA_RESULTADOS / "registros_por_tipo.csv", **csv)
    analisis["provincia_anio"].to_csv(CARPETA_RESULTADOS / "provincia_por_anio.csv",
                                      encoding="utf-8-sig")
    presentable = tabla_presentable(tabla_ia, con_accion=True)
    presentable.to_csv(CARPETA_RESULTADOS / "prioridad_monitoreo.csv", **csv)
    tabla_ia.to_csv(CARPETA_RESULTADOS / "modelo_ia_detalle.csv", **csv)

    guardar_excel({
        "Prioridad de monitoreo": presentable,
        "Por provincia": analisis["por_provincia"],
        "Por especie": analisis["por_especie"],
        "Por año": anual[["year", "cantidad_registros", "atipico"]],
        "Por tipo de registro": analisis["por_tipo"],
    })

    _estilo()
    grafico_anual(anual)
    _barras_horizontales(analisis["por_especie"], "nombre_comun",
                         "Registros por especie", "Cantidad de registros",
                         "registros_por_especie.png")
    _barras_horizontales(analisis["por_provincia"], "provincia_limpia",
                         "Registros por provincia o comarca", "Cantidad de registros",
                         "registros_por_provincia.png", alto=6)
    _barras_horizontales(analisis["por_tipo"], "tipo_monitoreo",
                         "Registros según el tipo de observación", "Cantidad de registros",
                         "registros_por_tipo.png", alto=4)
    grafico_mapa_calor(analisis["provincia_anio"])
    grafico_cambio_cuota(tabla_ia)
    grafico_grupos_ia(tabla_ia)
    grafico_tabla_prioridad(tabla_ia)

    print(f"\nArchivos y gráficos guardados en: {CARPETA_RESULTADOS.resolve()}")


# ============================================================
# 7. RESUMEN EN PANTALLA Y CONCLUSION
# ============================================================

def imprimir_tabla(df, titulo):
    """Imprime un DataFrame como tabla alineada con bordes."""
    columnas = [str(c) for c in df.columns]
    filas = [[str(v) for v in fila] for fila in df.itertuples(index=False)]
    anchos = [max(len(c), *(len(f[i]) for f in filas)) if filas else len(c)
              for i, c in enumerate(columnas)]
    linea = "+" + "+".join("-" * (a + 2) for a in anchos) + "+"

    def formatear(celdas):
        return "| " + " | ".join(c.ljust(a) for c, a in zip(celdas, anchos)) + " |"

    print(f"\n{titulo}")
    print(linea)
    print(formatear(columnas))
    print(linea)
    for fila in filas:
        print(formatear(fila))
    print(linea)


def generar_conclusion(analisis, tabla_ia):
    conc = analisis["concentracion"]
    alta = tabla_ia[tabla_ia["prioridad"] == "ALTA"]
    sin_datos = tabla_ia[tabla_ia["prioridad"] == "SIN DATOS"]

    lineas = ["CONCLUSIÓN", "=" * 65]
    lineas.append(
        f"• Concentración: {conc['top3_porcentaje']:.0f}% de los registros con "
        f"provincia están en solo 3 lugares ({', '.join(conc['top3_nombres'])})."
    )
    if conc["sin_provincia_pct"] > 1:
        lineas.append(
            f"• {conc['sin_provincia_pct']:.0f}% de los registros no trae provincia "
            "y no se pudo ubicar."
        )
    modeladas = tabla_ia[~tabla_ia["prioridad"].isin(["SIN DATOS", "ZONA CIEGA"])]
    ciegas = tabla_ia[tabla_ia["prioridad"] == "ZONA CIEGA"]
    caidas = modeladas[modeladas["cambio_relativo_pct"] < 0].nsmallest(
        3, "cambio_relativo_pct")
    if not caidas.empty:
        lineas.append("• Mayor pérdida de peso en los registros (1.ª vs 2.ª mitad): "
                      + "; ".join(f"{f['provincia']} ({f['cambio_relativo_pct']:+.0f}%)"
                                  for _, f in caidas.iterrows()) + ".")
    if not ciegas.empty:
        lineas.append("• Zonas ciegas (ningún registro en GBIF): "
                      + ", ".join(ciegas["provincia"]) + ".")
    humana = conc["pct_humana"]
    texto_humana = (f"• {humana:.0f}% de los registros proviene de observación "
                    "humana (incluye ciencia ciudadana).")
    if humana >= 60:
        texto_humana += (" El monitoreo depende mucho de visitantes y "
                         "voluntarios: conviene formalizar el muestreo científico.")
    lineas.append(texto_humana)
    if alta.empty:
        lineas.append("• Ninguna provincia quedó en prioridad ALTA con estos datos.")
    else:
        lineas.append("• Provincias/comarcas donde se debe reforzar el monitoreo "
                      "(prioridad ALTA):")
        for _, f in alta.iterrows():
            lineas.append(f"    - {f['provincia']}: {f['motivo'].lower()} "
                          f"(cambio de cuota {f['cambio_relativo_pct']:+.0f}%, "
                          f"{f['registros_recientes']} registros en "
                          f"{ANIOS_RECIENTES} años).")
    if not sin_datos.empty:
        lineas.append("• Con muy pocos datos para evaluar: "
                      + ", ".join(sin_datos["provincia"]) + ".")
    lineas += [
        "",
        "NOTA: GBIF mide REGISTROS, no poblaciones. Menos registros pueden",
        "significar menos animales, pero también menos observadores o menos",
        "datos subidos. Por eso se usa la cuota de cada provincia y se",
        "recomienda 'reforzar el monitoreo' en lugar de afirmar que la",
        "especie desaparece.",
    ]
    return "\n".join(lineas)


def mostrar_resumen(df, analisis, tabla_ia, anual):
    print("\n" + "=" * 65)
    print(f"RESUMEN: {len(df):,} REGISTROS LIMPIOS ({ANIO_INICIAL}-{ANIO_FINAL})")
    print("=" * 65)

    imprimir_tabla(analisis["por_especie"].rename(columns={
        "nombre_comun": "Especie", "cantidad_registros": "Registros"}),
        "REGISTROS POR ESPECIE")
    imprimir_tabla(analisis["por_tipo"].rename(columns={
        "tipo_monitoreo": "Tipo de registro", "cantidad_registros": "Registros"}),
        "REGISTROS POR TIPO")

    atipicos = anual[anual["atipico"]]["year"].tolist()
    if atipicos:
        print("\nAños atípicos detectados por la IA (Isolation Forest): "
              + ", ".join(str(a) for a in atipicos))

    imprimir_tabla(tabla_presentable(tabla_ia),
                   "PRIORIDAD DE MONITOREO POR PROVINCIA (IA: regresión + K-Means)")
    print("\nCuota = % de los registros nacionales de esa mitad del período.")
    print("Puntaje = 60% caída de cuota + 25% pocos registros recientes "
          "+ 15% años sin datos.")

    urgentes = tabla_ia[tabla_ia["prioridad"].isin(["ZONA CIEGA", "ALTA"])]
    if not urgentes.empty:
        print("\nACCIONES RECOMENDADAS (zonas ciegas y prioridad alta)")
        for _, f in urgentes.iterrows():
            print(f" - {f['provincia']} [{f['estado_vigilancia']}]: "
                  f"{f['accion_recomendada']}")

    conclusion = generar_conclusion(analisis, tabla_ia)
    print("\n" + conclusion)
    (CARPETA_RESULTADOS / "conclusion.txt").parent.mkdir(exist_ok=True)
    (CARPETA_RESULTADOS / "conclusion.txt").write_text(conclusion, encoding="utf-8")


# ============================================================
# 8. EJECUCION PRINCIPAL
# ============================================================

def ejecutar(df_crudo):
    df = limpiar_datos(df_crudo)
    if df.empty:
        print("No quedaron registros después de la limpieza.")
        return
    analisis = analizar_datos(df)
    anual = detectar_anios_atipicos(analisis["por_anio"])
    tabla_ia, cuota = modelo_prioridad_provincias(analisis["provincia_anio"])
    CARPETA_RESULTADOS.mkdir(exist_ok=True)
    mostrar_resumen(df, analisis, tabla_ia, anual)
    guardar_resultados(df, analisis, tabla_ia, anual, cuota)


if __name__ == "__main__":
    crudo = descargar_datos_gbif(ESPECIES, limite_por_especie=LIMITE_POR_ESPECIE)
    if crudo.empty:
        print("No se obtuvieron datos de la API GBIF.")
    else:
        ejecutar(crudo)