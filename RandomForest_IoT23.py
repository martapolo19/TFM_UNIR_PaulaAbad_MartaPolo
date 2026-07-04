"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
                                  DESPLIEGUE E IMPLEMENTACION DEL MODELO DE IA RANDOM FOREST 
                                              APLICADO AL DATASET IOT-23

"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

import pandas as pd
import numpy as np
import time

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# =========================
# RUTAS
# =========================

RUTA_BASE = r"C:\Users\marta\Desktop\TFM_UNIR\CODE\IoTScenarios"

RUTAS_CAPTURAS = [
    # Benignas
    RUTA_BASE + r"/CTU-Honeypot-Capture-4-1/bro/conn.log.labeled",
    RUTA_BASE + r"/CTU-Honeypot-Capture-5-1/bro/conn.log.labeled",
    RUTA_BASE + r"/CTU-Honeypot-Capture-7-1/Somfy-01/bro/conn.log.labeled",

    # Malware
    RUTA_BASE + r"/CTU-IoT-Malware-Capture-1-1/bro/conn.log.labeled",
    RUTA_BASE + r"/CTU-IoT-Malware-Capture-3-1/bro/conn.log.labeled",
    RUTA_BASE + r"/CTU-IoT-Malware-Capture-8-1/bro/conn.log.labeled",
    RUTA_BASE + r"/CTU-IoT-Malware-Capture-20-1/bro/conn.log.labeled",
    RUTA_BASE + r"/CTU-IoT-Malware-Capture-34-1/bro/conn.log.labeled",
    RUTA_BASE + r"/CTU-IoT-Malware-Capture-44-1/bro/conn.log.labeled",
]


COLUMNAS = [
    'timestamp', 'id_conexion', 'ip_origen', 'puerto_origen',
    'ip_destino', 'puerto_destino', 'protocolo', 'servicio',
    'duracion', 'bytes_origen', 'bytes_destino', 'estado_conexion',
    'origen_local', 'destino_local', 'bytes_perdidos',
    'historial_conexion', 'paquetes_origen', 'bytes_IP_origen',
    'paquetes_destino', 'bytes_IP_destino',
    'tunnel_parents', 'etiqueta', 'etiqueta_detallada'
]


# =========================
# FUNCIÓN PARA CARGAR DATOS
# =========================

def cargar_archivo(ruta):
    filas = []

    with open(ruta, "r", encoding="utf-8", errors="ignore") as f:
        for linea in f:
            if linea.startswith("#") or linea.strip() == "":
                continue

            campos = linea.strip().split("\t")

            if len(campos) < 21:
                continue

            # En IoT-23 la última parte contiene:
            # tunnel_parents etiqueta etiqueta_detallada
            partes_finales = campos[20].strip().split()

            if len(partes_finales) >= 3:
                tunnel = partes_finales[0]
                etiqueta = partes_finales[1]
                etiqueta_detallada = " ".join(partes_finales[2:])
            elif len(partes_finales) == 2:
                tunnel = partes_finales[0]
                etiqueta = partes_finales[1]
                etiqueta_detallada = "-"
            else:
                tunnel = "-"
                etiqueta = partes_finales[0]
                etiqueta_detallada = "-"

            fila = campos[:20] + [tunnel, etiqueta, etiqueta_detallada]
            filas.append(fila)

    df_temp = pd.DataFrame(filas, columns=COLUMNAS)

    return df_temp


# =========================
# CARGAR TODAS LAS CAPTURAS
# =========================

dfs = []

for ruta in RUTAS_CAPTURAS:

    df_temp = cargar_archivo(ruta)

    dfs.append(df_temp)

df = pd.concat(dfs, ignore_index=True)

print("\nDataset completo:")
print(df.shape)

print("\nEtiquetas:")
print(df["etiqueta"].value_counts())



df["etiqueta"] = df["etiqueta"].astype(str).str.lower().str.strip()

df["target"] = df["etiqueta"].apply(
    lambda x: 0 if "benign" in x else 1
)

print("\nDistribución binaria:")
print(df["target"].value_counts())




ejemplo_conexiones = df[
    [
        "ip_origen",
        "puerto_origen",
        "ip_destino",
        "puerto_destino",
        "protocolo",
        "servicio",
        "duracion",
        "bytes_origen",
        "bytes_destino",
        "etiqueta",
        "etiqueta_detallada"
    ]
].sample(10, random_state=42)

print("\nEjemplo de conexiones:")
print(ejemplo_conexiones)


# =========================
# PREPROCESADO
# =========================

columnas_eliminar = [
    "timestamp",
    "id_conexion",
    "ip_origen",
    "ip_destino",
    "tunnel_parents",
    "etiqueta",
    "etiqueta_detallada",
    "target"
]

X = df.drop(columns=columnas_eliminar)
y = df["target"]

# Sustituimos valores vacíos representados como "-"
X = X.replace("-", 0)

# Variables categóricas
categoricas = [
    "protocolo",
    "servicio",
    "estado_conexion",
    "origen_local",
    "destino_local",
    "historial_conexion"
]

# Convertimos las variables numéricas
for columna in X.columns:
    if columna not in categoricas:
        X[columna] = pd.to_numeric(X[columna], errors="coerce")

X = X.fillna(0)

# One-Hot Encoding de variables categóricas
X = pd.get_dummies(X, columns=categoricas)

print("\nDimensión final de X:")
print(X.shape)


##############################################################################
# DIVISION DEL DATAFRAME PARA ENTRENAMIENTO/TEST
##############################################################################

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTrain/Test:")
print(X_train.shape)
print(X_test.shape)


##############################################################################
# ENTRENAMIENTO RANDOM FOREST
##############################################################################

rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)

inicio_entrenamiento = time.time()

rf.fit(X_train, y_train)

fin_entrenamiento = time.time()

print("\nTiempo de entrenamiento:", fin_entrenamiento - inicio_entrenamiento, "segundos")


# =========================
# EVALUACIÓN
# =========================

inicio_inferencia = time.time()

y_pred = rf.predict(X_test)

# Comparación entre valor real y predicción (en binario)
comparacion_BIN = pd.DataFrame({
    "Clase real": y_test.values,
    "Predicción": y_pred
})

print(comparacion_BIN.head(20))


# Comparación entre valor real y predicción (clases)
comparacion = pd.DataFrame({
    "Clase real": ["Benign" if x == 0 else "Malicious" for x in y_test],
    "Predicción": ["Benign" if x == 0 else "Malicious" for x in y_pred]
})

print(comparacion.head(20))


# Probabilidad de elección entre benigno y maligno de cada árbol de decisión
probabilidades = rf.predict_proba(X_test)

print(probabilidades[:10])



fin_inferencia = time.time()

print("\nAccuracy:", accuracy_score(y_test, y_pred))

print("\nMatriz de confusión:")
print(confusion_matrix(y_test, y_pred))

print("\nReporte de clasificación:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Benign", "Malicious"]
))


# =========================
# LATENCIA
# =========================

tiempo_inferencia = fin_inferencia - inicio_inferencia
latencia_media = tiempo_inferencia / len(X_test)

print("\nTiempo total de inferencia:", tiempo_inferencia, "segundos")
print("Latencia media por muestra:", latencia_media * 1000, "ms")











