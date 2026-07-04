"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
                                  DESPLIEGUE E IMPLEMENTACION DEL MODELO DE IA GATED RECURRENT UNITS (GRU) 
                                                      APLICADO AL DATASET IOT-23

"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""


# ============================================================
# GRU (GATED RECURRENT UNIT) PARA DETECCIÓN DE ANOMALÍAS EN IoT-23
# Entrenamiento: CTU-Honeypot-Capture-4-1, 5-1, 7-1 (Somfy-01)
#                + filas Benign de las capturas de malware
# Evaluación:    CTU-IoT-Malware-Capture-1-1, 3-1, 8-1, 20-1, 34-1
#
# Enfoque: cada ventana de 10s se divide en 5 sub-bloques de 2s,
# formando una secuencia temporal de 5 pasos. El GRU aprende a
# reconstruir secuencias de tráfico benigno; un error de
# reconstrucción elevado indica anomalía.
# ============================================================


# ============================================================
# LIBRERÍAS
# ============================================================

import pandas as pd
import numpy as np
import time

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             classification_report)
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, GRU, RepeatVector, TimeDistributed, Dense
from tensorflow.keras.optimizers import Adam


# ============================================================
# RUTAS
# ============================================================

RUTA_BASE = r"E:\TFM\iot_23_datasets_full\opt\Malware-Project\BigDataset\IoTScenarios"

RUTAS_HONEYPOT = [
    RUTA_BASE + r"\CTU-Honeypot-Capture-4-1\bro\conn.log.labeled",
    RUTA_BASE + r"\CTU-Honeypot-Capture-5-1\bro\conn.log.labeled",
    RUTA_BASE + r"\CTU-Honeypot-Capture-7-1\Somfy-01\bro\conn.log.labeled",
]

RUTAS_MALWARE = [
    RUTA_BASE + r"\CTU-IoT-Malware-Capture-1-1\bro\conn.log.labeled",
    RUTA_BASE + r"\CTU-IoT-Malware-Capture-3-1\bro\conn.log.labeled",
    RUTA_BASE + r"\CTU-IoT-Malware-Capture-8-1\bro\conn.log.labeled",
    RUTA_BASE + r"\CTU-IoT-Malware-Capture-20-1\bro\conn.log.labeled",
    RUTA_BASE + r"\CTU-IoT-Malware-Capture-34-1\bro\conn.log.labeled",
]

# Configuración de ventanas y sub-bloques temporales
VENTANA_SEG    = 10   # duración total de la ventana
SUBBLOQUE_SEG  = 2    # duración de cada sub-bloque (paso temporal)
N_PASOS        = VENTANA_SEG // SUBBLOQUE_SEG  # 5 pasos por ventana

COLUMNAS = [
    'ts', 'uid', 'ip_origen', 'puerto_origen',
    'ip_destino', 'puerto_destino', 'protocolo', 'servicio',
    'duracion', 'bytes_origen', 'bytes_destino', 'estado_conexion',
    'origen_local', 'destino_local', 'bytes_perdidos',
    'historial_conexion', 'paquetes_origen', 'bytes_IP_origen',
    'paquetes_destino', 'bytes_IP_destino', 'tunnel_parents',
    'etiqueta', 'etiqueta_detallada'
]

# Features simplificadas por sub-bloque (menos que en el Autoencoder,
# porque cada sub-bloque de 2s contiene muchas menos conexiones)
FEATURES_SUBBLOQUE = ['n_conexiones', 'n_destinos_unicos', 'n_puertos_unicos', 'bytes_totales', 'pct_S0', 'pct_tcp']


# ============================================================
# FUNCIONES
# ============================================================

def cargar_archivo(ruta):
    """Carga un conn.log.labeled manejando separadores mixtos"""
    filas = []
    with open(ruta, 'r', encoding='utf-8', errors='ignore') as f:
        for linea in f:
            if linea.startswith('#') or linea.strip() == '':
                continue
            campos = linea.strip().split('\t')
            if len(campos) < 20:
                continue
            if len(campos) >= 21:
                ultimo = campos[20].strip()
                partes = ultimo.split()
                if len(partes) >= 3:
                    tunnel, etiqueta, detalle = partes[0], partes[1], ' '.join(partes[2:])
                elif len(partes) == 2:
                    tunnel, etiqueta, detalle = partes[0], partes[1], '-'
                elif len(partes) == 1:
                    tunnel, etiqueta, detalle = '-', partes[0], '-'
                else:
                    continue
                fila = campos[:20] + [tunnel, etiqueta, detalle]
            else:
                continue
            filas.append(fila)

    if not filas:
        return pd.DataFrame()

    df = pd.DataFrame(filas, columns=COLUMNAS)
    df['etiqueta'] = df['etiqueta'].astype(str).str.strip().str.lower()
    df['ts'] = pd.to_numeric(df['ts'], errors='coerce')
    df['target'] = df['etiqueta'].apply(lambda x: 0 if 'benign' in x else 1)
    return df


def crear_secuencias(df, ventana_seg=10, subbloque_seg=2):
    """
    Para cada IP origen y cada ventana de 'ventana_seg' segundos,
    construye una secuencia de N_PASOS sub-bloques de 'subbloque_seg'
    segundos, calculando 4 features simples por sub-bloque.

    Devuelve:
        X: array de forma (n_secuencias, n_pasos, n_features)
        y: array de forma (n_secuencias,) con la etiqueta de cada secuencia
    """
    df = df.copy()

    numericas = ['bytes_origen', 'bytes_destino']
    for col in numericas:
        df[col] = pd.to_numeric(df[col].replace('-', 0), errors='coerce').fillna(0)

    n_pasos = ventana_seg // subbloque_seg

    # Asignar cada conexión a su ventana grande y a su sub-bloque dentro de ella
    df['ventana']   = (df['ts'] // ventana_seg).astype(int)
    df['subbloque'] = ((df['ts'] % ventana_seg) // subbloque_seg).astype(int)

    secuencias = []
    etiquetas  = []

    # Agrupar por IP y ventana grande
    for (ip, ventana_id), grupo_ventana in df.groupby(['ip_origen', 'ventana']):
        # Para cada ventana, construir la secuencia de N_PASOS sub-bloques
        pasos = []
        valido = True
        for paso in range(n_pasos):
            sub = grupo_ventana[grupo_ventana['subbloque'] == paso]
            n = len(sub)
            if n == 0:
                # Sub-bloque vacío: se rellena con ceros (ausencia de actividad)
                pasos.append([0, 0, 0, 0, 0, 0])
            else:
                n_destinos = sub['ip_destino'].nunique()
                n_puertos  = sub['puerto_destino'].nunique()
                bytes_tot  = sub['bytes_origen'].sum() + sub['bytes_destino'].sum()
                pct_s0     = (sub['estado_conexion'] == 'S0').mean()
                pct_tcp    = (sub['protocolo'] == 'tcp').mean()
                pasos.append([n, n_destinos, n_puertos, bytes_tot, pct_s0, pct_tcp])

        etiqueta_ventana = 1 if grupo_ventana['target'].max() == 1 else 0
        secuencias.append(pasos)
        etiquetas.append(etiqueta_ventana)

    X = np.array(secuencias, dtype=float)
    y = np.array(etiquetas, dtype=int)
    return X, y


# ============================================================
# CARGA Y CREACIÓN DE SECUENCIAS — ENTRENAMIENTO
# ============================================================

print("=" * 60)
print("CARGANDO Y CREANDO SECUENCIAS DE ENTRENAMIENTO...")
print("=" * 60)

X_train_list = []

for ruta in RUTAS_HONEYPOT:
    nombre = ruta.replace("/", "\\").split("\\")[-3]
    df_temp = cargar_archivo(ruta)
    if df_temp.empty:
        continue
    X_v, y_v = crear_secuencias(df_temp, VENTANA_SEG, SUBBLOQUE_SEG)
    print(f"  {nombre}: {len(X_v)} secuencias | Benign: {(y_v==0).sum()}")
    X_train_list.append(X_v[y_v == 0])

print("\n  Añadiendo secuencias Benign de capturas malware...")
for ruta in RUTAS_MALWARE:
    nombre = ruta.replace("/", "\\").split("\\")[-3]
    df_temp = cargar_archivo(ruta)
    if df_temp.empty:
        continue
    X_v, y_v = crear_secuencias(df_temp, VENTANA_SEG, SUBBLOQUE_SEG)
    X_benign = X_v[y_v == 0]
    print(f"  {nombre}: {len(X_benign)} secuencias Benign (de {len(X_v)} totales)")
    X_train_list.append(X_benign)

X_train = np.concatenate(X_train_list, axis=0)
print(f"\nTotal secuencias entrenamiento (solo Benign): {X_train.shape[0]}")
print(f"Forma: {X_train.shape}  (secuencias, pasos_temporales, features)")


# ============================================================
# CARGA Y CREACIÓN DE SECUENCIAS — EVALUACIÓN
# ============================================================

print("\n" + "=" * 60)
print("CARGANDO Y CREANDO SECUENCIAS DE EVALUACIÓN...")
print("=" * 60)

X_test_list = []
y_test_list = []
for ruta in RUTAS_MALWARE:
    nombre = ruta.replace("/", "\\").split("\\")[-3]
    df_temp = cargar_archivo(ruta)
    if df_temp.empty:
        continue
    X_v, y_v = crear_secuencias(df_temp, VENTANA_SEG, SUBBLOQUE_SEG)
    benign = (y_v == 0).sum()
    malic  = (y_v == 1).sum()
    print(f"  {nombre}: {len(X_v)} secuencias | Benign: {benign} | Malicious: {malic}")
    X_test_list.append(X_v)
    y_test_list.append(y_v)

X_test = np.concatenate(X_test_list, axis=0)
y_test = np.concatenate(y_test_list, axis=0)
print(f"\nTotal secuencias evaluación: {X_test.shape[0]}")
print(f"  Benign:    {(y_test==0).sum()}")
print(f"  Malicious: {(y_test==1).sum()}")


# ============================================================
# ESCALADO
# ============================================================
# Para escalar datos 3D (secuencias, pasos, features) hay que
# aplanar temporalmente, escalar, y volver a dar forma 3D.

n_features = X_train.shape[2]

scaler = StandardScaler()
X_train_2d = X_train.reshape(-1, n_features)
scaler.fit(X_train_2d)

X_train_scaled = scaler.transform(X_train_2d).reshape(X_train.shape)
X_test_scaled  = scaler.transform(X_test.reshape(-1, n_features)).reshape(X_test.shape)

print(f"\nSecuencias benignas para entrenar: {X_train_scaled.shape[0]}")


# ============================================================
# DEFINICIÓN DEL GRU AUTOENCODER (secuencia a secuencia)
# ============================================================

print("\n" + "=" * 60)
print("CONSTRUYENDO GRU AUTOENCODER...")
print("=" * 60)

n_pasos    = X_train_scaled.shape[1]   # 5
n_features = X_train_scaled.shape[2]   # 4

entrada = Input(shape=(n_pasos, n_features))

# Encoder: comprime la secuencia completa en un vector de contexto
encoder = GRU(16, activation='tanh', return_sequences=False)(entrada)

# Vector de contexto repetido para reconstruir cada paso de la secuencia
repetido = RepeatVector(n_pasos)(encoder)

# Decoder: reconstruye la secuencia paso a paso a partir del contexto
decoder = GRU(16, activation='tanh', return_sequences=True)(repetido)

# Capa de salida: una predicción por paso temporal (TimeDistributed)
salida = TimeDistributed(Dense(n_features, activation='linear'))(decoder)

gru_autoencoder = Model(inputs=entrada, outputs=salida)
gru_autoencoder.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
gru_autoencoder.summary()


# ============================================================
# ENTRENAMIENTO
# ============================================================

print("\n" + "=" * 60)
print("ENTRENANDO...")
print("=" * 60)

inicio_entrenamiento = time.time()

gru_autoencoder.fit(
    X_train_scaled, X_train_scaled,
    epochs=50,
    batch_size=32,
    validation_split=0.2,
    shuffle=True,
    verbose=1
)

fin_entrenamiento = time.time()
print(f"\nTiempo de entrenamiento: {fin_entrenamiento - inicio_entrenamiento:.2f} segundos")


# ============================================================
# UMBRAL
# ============================================================

reconstrucciones_train = gru_autoencoder.predict(X_train_scaled)
# Error medio por secuencia (promediando pasos y features)
errores_train = np.mean(np.square(X_train_scaled - reconstrucciones_train), axis=(1, 2))
umbral = np.percentile(errores_train, 95)
print(f"Umbral (percentil 95): {umbral:.6f}")


# ============================================================
# EVALUACIÓN
# ============================================================

print("\n" + "=" * 60)
print("EVALUANDO...")
print("=" * 60)

inicio_inferencia = time.time()
reconstrucciones_test = gru_autoencoder.predict(X_test_scaled)
fin_inferencia = time.time()

errores_test = np.mean(np.square(X_test_scaled - reconstrucciones_test), axis=(1, 2))
y_pred = (errores_test > umbral).astype(int)


# ============================================================
# MÉTRICAS
# ============================================================

print("\nAccuracy:", accuracy_score(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()

print("\nMatriz de confusión:")
print(cm)
print(f"\nVerdaderos Negativos (TN): {tn}")
print(f"Falsos Positivos     (FP): {fp}")
print(f"Falsos Negativos     (FN): {fn}")
print(f"Verdaderos Positivos (TP): {tp}")
print(f"\nTasa de Falsos Positivos: {fp/(fp+tn)*100:.2f}%")
print(f"Tasa de Falsos Negativos: {fn/(fn+tp)*100:.2f}%")

print("\nReporte de clasificación:")
print(classification_report(y_test, y_pred, target_names=['Benign', 'Malicious']))

tiempo_inferencia = fin_inferencia - inicio_inferencia
latencia_media    = tiempo_inferencia / len(X_test_scaled)
print(f"\nTiempo total de inferencia: {tiempo_inferencia:.4f} segundos")
print(f"Latencia media por secuencia: {latencia_media * 1000:.4f} ms")


# ============================================================
# ANÁLISIS DE PERCENTILES
# ============================================================

print("\n" + "=" * 60)
print("ANÁLISIS DE PERCENTILES")
print("=" * 60)
print(f"{'Percentil':<12} {'FP %':<10} {'FN %':<10} {'F1-Mal':<10} {'Accuracy'}")
print("-" * 50)

mejor_f1 = 0
mejor_p  = 95
for p in [80, 85, 90, 92, 95, 97, 99]:
    umbral_p = np.percentile(errores_train, p)
    y_pred_p = (errores_test > umbral_p).astype(int)
    cm_p     = confusion_matrix(y_test, y_pred_p)
    tn_p, fp_p, fn_p, tp_p = cm_p.ravel()
    fpr  = fp_p / (fp_p + tn_p) * 100
    fnr  = fn_p / (fn_p + tp_p) * 100
    f1   = tp_p / (tp_p + 0.5*(fp_p+fn_p)) if (tp_p+fp_p+fn_p) > 0 else 0
    acc  = accuracy_score(y_test, y_pred_p)
    marca = " ← MEJOR F1" if f1 > mejor_f1 else ""
    if f1 > mejor_f1:
        mejor_f1 = f1
        mejor_p  = p
    print(f"P{p:<11} {fpr:<10.2f} {fnr:<10.2f} {f1:<10.3f} {acc:.3f}{marca}")

print(f"\nMejor percentil: {mejor_p} con F1={mejor_f1:.3f}")