"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
                                  DESPLIEGUE E IMPLEMENTACION DEL MODELO DE IA AUTOENCODERS 
                                              APLICADO AL DATASET IOT-23

"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""


# ============================================================
# AUTOENCODER CON VENTANAS TEMPORALES PARA IoT-23
# Entrenamiento: CTU-Honeypot-Capture-4-1, 5-1, 7-1 (Somfy-01)
#                + filas Benign de las capturas de malware
# Evaluación:    CTU-IoT-Malware-Capture-1-1, 3-1, 8-1,
#                20-1, 34-1, 44-1
# Ventana temporal: 30 segundos por IP origen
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
from tensorflow.keras.layers import Input, Dense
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

# Tamaño de la ventana temporal en segundos
VENTANA_SEG = 10

COLUMNAS = [
    'ts', 'uid', 'ip_origen', 'puerto_origen',
    'ip_destino', 'puerto_destino', 'protocolo', 'servicio',
    'duracion', 'bytes_origen', 'bytes_destino', 'estado_conexion',
    'origen_local', 'destino_local', 'bytes_perdidos',
    'historial_conexion', 'paquetes_origen', 'bytes_IP_origen',
    'paquetes_destino', 'bytes_IP_destino', 'tunnel_parents',
    'etiqueta', 'etiqueta_detallada'
]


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


def crear_ventanas(df, ventana_seg=30):
    """
    Agrupa conexiones en ventanas temporales de N segundos por IP origen.
    Cada fila resultante representa el comportamiento de una IP
    durante una ventana de tiempo.
    Etiqueta la ventana como Malicious si alguna conexión es maliciosa.
    """
    df = df.copy()

    # Convertir columnas numéricas
    numericas = ['duracion', 'bytes_origen', 'bytes_destino', 'bytes_perdidos',
                 'paquetes_origen', 'bytes_IP_origen', 'paquetes_destino', 'bytes_IP_destino']
    for col in numericas:
        df[col] = pd.to_numeric(df[col].replace('-', 0), errors='coerce').fillna(0)

    # Crear ventana temporal: redondear ts a múltiplos de ventana_seg
    df['ventana'] = (df['ts'] // ventana_seg).astype(int)

    # Agrupar por IP origen y ventana temporal
    grupos = df.groupby(['ip_origen', 'ventana'])

    filas_ventana = []
    for (ip, ventana_id), grupo in grupos:
        n = len(grupo)
        if n == 0:
            continue

        # Features de comportamiento en la ventana
        fila = {
            # Volumen
            'n_conexiones':           n,
            'n_destinos_unicos':      grupo['ip_destino'].nunique(),
            'n_puertos_unicos':       grupo['puerto_destino'].nunique(),
            'bytes_totales_orig':     grupo['bytes_origen'].sum(),
            'bytes_totales_resp':     grupo['bytes_destino'].sum(),
            'paquetes_totales_orig':  grupo['paquetes_origen'].sum(),
            'paquetes_totales_resp':  grupo['paquetes_destino'].sum(),

            # Estadísticas de duración
            'duracion_media':         grupo['duracion'].mean(),
            'duracion_std':           grupo['duracion'].std() if n > 1 else 0,
            'duracion_max':           grupo['duracion'].max(),

            # Ratios de protocolo
            'pct_tcp':                (grupo['protocolo'] == 'tcp').mean(),
            'pct_udp':                (grupo['protocolo'] == 'udp').mean(),

            # Estados de conexión (clave para detectar escaneos)
            # S0 = sin respuesta (típico de escaneo Mirai)
            'pct_S0':  (grupo['estado_conexion'] == 'S0').mean(),
            # SF = conexión completa (normal)
            'pct_SF':  (grupo['estado_conexion'] == 'SF').mean(),
            # REJ = rechazada
            'pct_REJ': (grupo['estado_conexion'] == 'REJ').mean(),

            # Ratio bytes origen/destino
            'ratio_bytes': (grupo['bytes_origen'].sum() /
                           (grupo['bytes_destino'].sum() + 1)),

            # Conexiones por segundo en la ventana
            'conexiones_por_seg': n / ventana_seg,

            # Etiqueta: malicious si alguna conexión es maliciosa
            'target': 1 if grupo['target'].max() == 1 else 0
        }
        filas_ventana.append(fila)

    return pd.DataFrame(filas_ventana)


FEATURES_VENTANA = [
    'n_conexiones', 'n_destinos_unicos', 'n_puertos_unicos',
    'bytes_totales_orig', 'bytes_totales_resp',
    'paquetes_totales_orig', 'paquetes_totales_resp',
    'duracion_media', 'duracion_std', 'duracion_max',
    'pct_tcp', 'pct_udp', 'pct_S0', 'pct_SF', 'pct_REJ',
    'ratio_bytes', 'conexiones_por_seg'
]


# ============================================================
# CARGA Y CREACIÓN DE VENTANAS — ENTRENAMIENTO
# ============================================================

print("=" * 60)
print("CARGANDO Y CREANDO VENTANAS DE ENTRENAMIENTO...")
print("=" * 60)

dfs_train = []

for ruta in RUTAS_HONEYPOT:
    nombre = ruta.replace("/", "\\").split("\\")[-3]
    df_temp = cargar_archivo(ruta)
    if df_temp.empty:
        continue
    df_v = crear_ventanas(df_temp, VENTANA_SEG)
    print(f"  {nombre}: {len(df_v)} ventanas | Benign: {(df_v.target==0).sum()}")
    dfs_train.append(df_v[df_v['target'] == 0])

print("\n  Añadiendo ventanas Benign de capturas malware...")
for ruta in RUTAS_MALWARE:
    nombre = ruta.replace("/", "\\").split("\\")[-3]
    df_temp = cargar_archivo(ruta)
    if df_temp.empty:
        continue
    df_v = crear_ventanas(df_temp, VENTANA_SEG)
    df_benign = df_v[df_v['target'] == 0]
    print(f"  {nombre}: {len(df_benign)} ventanas Benign (de {len(df_v)} totales)")
    dfs_train.append(df_benign)

df_train = pd.concat(dfs_train, ignore_index=True)
print(f"\nTotal ventanas entrenamiento (solo Benign): {len(df_train)}")

X_train = df_train[FEATURES_VENTANA].fillna(0).values
print(f"Features por ventana: {X_train.shape[1]}")


# ============================================================
# CARGA Y CREACIÓN DE VENTANAS — EVALUACIÓN
# ============================================================

print("\n" + "=" * 60)
print("CARGANDO Y CREANDO VENTANAS DE EVALUACIÓN...")
print("=" * 60)

dfs_test  = []
for ruta in RUTAS_MALWARE:
    nombre = ruta.replace("/", "\\").split("\\")[-3]
    df_temp = cargar_archivo(ruta)
    if df_temp.empty:
        continue
    df_v = crear_ventanas(df_temp, VENTANA_SEG)
    benign = (df_v['target'] == 0).sum()
    malic  = (df_v['target'] == 1).sum()
    print(f"  {nombre}: {len(df_v)} ventanas | Benign: {benign} | Malicious: {malic}")
    dfs_test.append(df_v)

df_test = pd.concat(dfs_test, ignore_index=True)
print(f"\nTotal ventanas evaluación: {len(df_test)}")
print(f"  Benign:    {(df_test['target']==0).sum()}")
print(f"  Malicious: {(df_test['target']==1).sum()}")

X_test = df_test[FEATURES_VENTANA].fillna(0).values
y_test = df_test['target'].values


# ============================================================
# ESCALADO
# ============================================================

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

print(f"\nMuestras benignas para entrenar: {X_train_scaled.shape[0]}")


# ============================================================
# DEFINICIÓN DEL AUTOENCODER
# ============================================================

print("\n" + "=" * 60)
print("CONSTRUYENDO AUTOENCODER...")
print("=" * 60)

input_dim = X_train_scaled.shape[1]  # 17 features

entrada = Input(shape=(input_dim,))
encoder = Dense(12, activation='relu')(entrada)
encoder = Dense(6,  activation='relu')(encoder)
encoder = Dense(3,  activation='relu')(encoder)  # capa latente más restrictiva
decoder = Dense(6,  activation='relu')(encoder)
decoder = Dense(12, activation='relu')(decoder)
salida  = Dense(input_dim, activation='linear')(decoder)

autoencoder = Model(inputs=entrada, outputs=salida)
autoencoder.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
autoencoder.summary()


# ============================================================
# ENTRENAMIENTO
# ============================================================

print("\n" + "=" * 60)
print("ENTRENANDO...")
print("=" * 60)

inicio_entrenamiento = time.time()

autoencoder.fit(
    X_train_scaled, X_train_scaled,
    epochs=100,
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

reconstrucciones_train = autoencoder.predict(X_train_scaled)
errores_train = np.mean(np.square(X_train_scaled - reconstrucciones_train), axis=1)
umbral = np.percentile(errores_train, 95)
print(f"Umbral (percentil 95): {umbral:.6f}")


# ============================================================
# EVALUACIÓN
# ============================================================

print("\n" + "=" * 60)
print("EVALUANDO...")
print("=" * 60)

inicio_inferencia = time.time()
reconstrucciones_test = autoencoder.predict(X_test_scaled)
fin_inferencia = time.time()

errores_test = np.mean(np.square(X_test_scaled - reconstrucciones_test), axis=1)
y_pred = (errores_test > umbral).astype(int)


# ============================================================
# MÉTRICAS
# ============================================================

print("\nAccuracy:", accuracy_score(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()

print("\nMatriz de confusión:")
print(cm)
print(f"\nVerdaderos Negativos (TN): {tn}  → normal detectado como normal")
print(f"Falsos Positivos     (FP): {fp}  → normal detectado como ataque")
print(f"Falsos Negativos     (FN): {fn}  → ataque no detectado")
print(f"Verdaderos Positivos (TP): {tp}  → ataque detectado correctamente")
print(f"\nTasa de Falsos Positivos: {fp/(fp+tn)*100:.2f}%")
print(f"Tasa de Falsos Negativos: {fn/(fn+tp)*100:.2f}%")

print("\nReporte de clasificación:")
print(classification_report(y_test, y_pred, target_names=['Benign', 'Malicious']))

tiempo_inferencia = fin_inferencia - inicio_inferencia
latencia_media    = tiempo_inferencia / len(X_test_scaled)
print(f"\nTiempo total de inferencia: {tiempo_inferencia:.4f} segundos")
print(f"Latencia media por ventana: {latencia_media * 1000:.4f} ms")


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


# ============================================================
# EVALUACIÓN POR CAPTURA
# ============================================================

print("\n" + "=" * 60)
print("EVALUACIÓN POR CAPTURA")
print("=" * 60)
print(f"{'Captura':<40} {'Ventanas':<10} {'FP %':<10} {'FN %':<10} {'F1'}")
print("-" * 75)

idx = 0
for ruta in RUTAS_MALWARE:
    nombre = ruta.replace("/", "\\").split("\\")[-3]
    df_temp = cargar_archivo(ruta)
    if df_temp.empty:
        continue
    df_v = crear_ventanas(df_temp, VENTANA_SEG)
    n = len(df_v)

    y_test_c = y_test[idx:idx+n]
    y_pred_c = y_pred[idx:idx+n]

    if len(np.unique(y_test_c)) < 2:
        print(f"  {nombre}: sin ambas clases, omitido")
        idx += n
        continue

    cm_c = confusion_matrix(y_test_c, y_pred_c)
    tn_c, fp_c, fn_c, tp_c = cm_c.ravel()
    fpr_c = fp_c / (fp_c + tn_c) * 100 if (fp_c + tn_c) > 0 else 0
    fnr_c = fn_c / (fn_c + tp_c) * 100 if (fn_c + tp_c) > 0 else 0
    f1_c  = tp_c / (tp_c + 0.5*(fp_c+fn_c)) if (tp_c+fp_c+fn_c) > 0 else 0
    print(f"  {nombre:<38} {n:<10} {fpr_c:<10.2f} {fnr_c:<10.2f} {f1_c:.3f}")
    idx += n
