import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import *
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Configuración
np.random.seed(42)
tf.random.set_seed(42)
sns.set_style("whitegrid")

# ============================================================================
# CLASES DEL SISTEMA
# ============================================================================

class RegistroDecisiones:
    def __init__(self):
        self.decisiones = []
        self.archivo = "registro_decisiones.txt"
    
    def registrar(self, rol, fase, decision, justificacion):
        self.decisiones.append({
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'rol': rol,
            'fase': fase,
            'decision': decision,
            'justificacion': justificacion
        })
        print(f"\n{'='*70}")
        print(f"📌 [{rol}] - {fase}")
        print(f"{'='*70}")
        print(f"✓ Decisión: {decision}")
        print(f"💡 Justificación: {justificacion}")
    
    def generar_informe(self):
        print(f"\n{'='*70}")
        print("📋 INFORME DE DECISIONES DEL PROYECTO")
        print(f"{'='*70}")
        for i, d in enumerate(self.decisiones, 1):
            print(f"\n{i}. [{d['rol']}] {d['fase']}")
            print(f"   {d['decision']}")
        
        # Guardar en archivo
        with open(self.archivo, 'w', encoding='utf-8') as f:
            f.write("REGISTRO DE DECISIONES\n" + "="*70 + "\n\n")
            for d in self.decisiones:
                f.write(f"Timestamp: {d['timestamp']}\n")
                f.write(f"Rol: {d['rol']}\n")
                f.write(f"Fase: {d['fase']}\n")
                f.write(f"Decisión: {d['decision']}\n")
                f.write(f"Justificación: {d['justificacion']}\n")
                f.write("-"*70 + "\n\n")
        
        print(f"\n✅ Registro guardado en: {self.archivo}")


class AnalizadorEtico:
    def __init__(self):
        self.riesgos = []
    
    def analizar_dataset(self, df):
        print(f"\n{'='*70}")
        print("🔍 ANÁLISIS ÉTICO DEL DATASET")
        print(f"{'='*70}")
        
        # Balance de clases
        balance = df['diagnostico'].value_counts()
        print(f"\n📊 Distribución de diagnósticos:")
        for clase, count in balance.items():
            pct = count / balance.sum() * 100
            print(f"   Clase {clase}: {count} pacientes ({pct:.1f}%)")
        
        if balance.max() / balance.min() > 3:
            self.riesgos.append({
                'tipo': 'Desbalance de clases',
                'severidad': 'ALTA'
            })
            print("\n⚠️ ALERTA: Desbalance significativo detectado")
        
        # Valores faltantes
        missing = df.isnull().sum().sum()
        if missing > 0:
            print(f"\n❓ Valores faltantes: {missing}")
            self.riesgos.append({
                'tipo': 'Datos incompletos',
                'severidad': 'MEDIA'
            })
        else:
            print("\n✅ No hay valores faltantes")
    
    def evaluar_metricas(self, y_true, y_pred):
        print(f"\n{'='*70}")
        print("⚖️ EVALUACIÓN ÉTICA DE MÉTRICAS")
        print(f"{'='*70}")
        
        rec = recall_score(y_true, y_pred, average='weighted')
        prec = precision_score(y_true, y_pred, average='weighted')
        
        print(f"\n📊 Métricas críticas:")
        print(f"   Recall:    {rec:.4f} {'✅' if rec >= 0.85 else '❌'}")
        print(f"   Precision: {prec:.4f} {'✅' if prec >= 0.80 else '❌'}")
        
        if rec < 0.85:
            self.riesgos.append({
                'tipo': 'Recall insuficiente',
                'severidad': 'CRÍTICA'
            })
            print("\n🚨 ALERTA CRÍTICA: Recall bajo umbral de seguridad")
            print("   Riesgo de falsos negativos peligrosos")
    
    def generar_recomendaciones(self):
        print(f"\n{'='*70}")
        print("📋 RECOMENDACIONES ÉTICAS")
        print(f"{'='*70}")
        
        recs = [
            "🔒 Supervisión humana obligatoria para todas las predicciones",
            "📋 Establecer protocolo de auditoría periódica",
            "🔐 Garantizar anonimización completa de datos",
            "📝 Documentar limitaciones del sistema",
            "👨‍⚕️ Capacitar al personal médico",
            "⚖️ Establecer comité de ética permanente"
        ]
        
        print("\n📌 Recomendaciones base:")
        for i, rec in enumerate(recs, 1):
            print(f"   {i}. {rec}")
        
        if self.riesgos:
            print(f"\n🔴 Riesgos identificados: {len(self.riesgos)}")
            for r in self.riesgos:
                print(f"   • [{r['severidad']}] {r['tipo']}")


class SistemaDiagnosticoMedico:
    def __init__(self):
        self.df = None
        self.model = None
        self.history = None
        self.X_train = None
        self.X_val = None
        self.X_test = None
        self.y_train = None
        self.y_val = None
        self.y_test = None
        self.is_binary = None
        self.preprocessor = None
    
    def preparar_datos(self, df):
        print(f"\n{'='*70}")
        print("🔧 FASE: PREPARACIÓN DE DATOS")
        print(f"{'='*70}")
        
        self.df = df
        X = df.drop(columns=['diagnostico'])
        y = df['diagnostico']
        
        self.is_binary = len(y.unique()) == 2
        print(f"\n✓ Tipo de clasificación: {'BINARIA' if self.is_binary else 'MULTICLASE'}")
        
        # División
        X_train_full, X_test, y_train_full, y_test = train_test_split(
            X, y, test_size=0.15, random_state=42, stratify=y)
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_full, y_train_full, test_size=0.15/0.85, 
            random_state=42, stratify=y_train_full)
        
        print(f"✓ División completada:")
        print(f"   Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")
        
        # Preprocesamiento
        num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = [c for c in X.columns if c not in num_cols]
        
        print(f"✓ Variables: {len(num_cols)} numéricas, {len(cat_cols)} categóricas")
        
        self.preprocessor = ColumnTransformer([
            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]), num_cols),
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
            ]), cat_cols)
        ])
        
        self.X_train = self.preprocessor.fit_transform(X_train).astype("float32")
        self.X_val = self.preprocessor.transform(X_val).astype("float32")
        self.X_test = self.preprocessor.transform(X_test).astype("float32")
        self.y_train = y_train.values
        self.y_val = y_val.values
        self.y_test = y_test.values
        
        print(f"✓ Features finales: {self.X_train.shape[1]}")
    
    def construir_modelo(self):
        print(f"\n{'='*70}")
        print("🏗️ FASE: CONSTRUCCIÓN DEL MODELO")
        print(f"{'='*70}")
        
        self.model = keras.Sequential([
            keras.layers.Input(shape=(self.X_train.shape[1],)),
            keras.layers.Dense(32, activation="relu"),
            keras.layers.Dropout(0.2),
            keras.layers.Dense(16, activation="relu"),
            keras.layers.Dense(1, activation="sigmoid") if self.is_binary 
                else keras.layers.Dense(2, activation="softmax")
        ])
        
        self.model.compile(
            optimizer=keras.optimizers.Adam(1e-3),
            loss="binary_crossentropy" if self.is_binary else "sparse_categorical_crossentropy",
            metrics=["accuracy", keras.metrics.Precision(), keras.metrics.Recall()]
        )
        
        print("\n✓ Arquitectura: [32, 16] con dropout 0.2")
        print(f"✓ Total de parámetros: {self.model.count_params():,}")
    
    def entrenar(self, epochs=60):
        print(f"\n{'='*70}")
        print("🚀 FASE: ENTRENAMIENTO")
        print(f"{'='*70}")
        print(f"\n⏱️ Épocas: {epochs} | Batch: 32 | Patience: 8\n")
        
        self.history = self.model.fit(
            self.X_train, self.y_train,
            validation_data=(self.X_val, self.y_val),
            epochs=epochs,
            batch_size=32,
            callbacks=[keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=8,
                restore_best_weights=True,
                verbose=1
            )],
            verbose=2  # Menos verbose para scripts
        )
        
        print("\n✅ Entrenamiento completado")
    
    def evaluar(self):
        print(f"\n{'='*70}")
        print("📊 FASE: EVALUACIÓN DEL MODELO")
        print(f"{'='*70}")
        
        results = self.model.evaluate(self.X_test, self.y_test, verbose=0)
        
        print(f"\n📈 Resultados en conjunto de TEST:")
        for name, val in zip(self.model.metrics_names, results):
            umbral = "✅" if val >= 0.80 else "❌"
            print(f"   {name.upper()}: {val:.4f} {umbral}")
        
        y_prob = self.model.predict(self.X_test, verbose=0).ravel()
        y_pred = (y_prob >= 0.5).astype(int)
        
        cm = confusion_matrix(self.y_test, y_pred)
        print(f"\n📊 Matriz de Confusión:")
        print(cm)
        
        if self.is_binary and len(cm) == 2:
            tn, fp, fn, tp = cm.ravel()
            print(f"\n   VP (True Positive):  {tp}")
            print(f"   FP (False Positive): {fp}")
            print(f"   FN (False Negative): {fn} {'⚠️ CRÍTICO' if fn > 0 else ''}")
            print(f"   VN (True Negative):  {tn}")
        
        return y_pred
    
    def guardar_modelo(self, filename="modelo_diagnostico.keras"):
        self.model.save(filename)
        print(f"\n💾 Modelo guardado: {filename}")
    
    def generar_graficos(self):
        """Genera y guarda gráficos de resultados"""
        print(f"\n{'='*70}")
        print("📊 GENERANDO VISUALIZACIONES")
        print(f"{'='*70}")
        
        # Gráfico 1: Curvas de entrenamiento
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        axes[0].plot(self.history.history['loss'], label='Train', linewidth=2)
        axes[0].plot(self.history.history['val_loss'], label='Val', linewidth=2)
        axes[0].set_title('Pérdida durante Entrenamiento', fontweight='bold')
        axes[0].set_xlabel('Época')
        axes[0].set_ylabel('Pérdida')
        axes[0].legend()
        axes[0].grid(alpha=0.3)
        
        axes[1].plot(self.history.history['accuracy'], label='Train', linewidth=2)
        axes[1].plot(self.history.history['val_accuracy'], label='Val', linewidth=2)
        axes[1].set_title('Accuracy durante Entrenamiento', fontweight='bold')
        axes[1].set_xlabel('Época')
        axes[1].set_ylabel('Accuracy')
        axes[1].legend()
        axes[1].grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('historia_entrenamiento.png', dpi=300, bbox_inches='tight')
        print("✓ Guardado: historia_entrenamiento.png")
        plt.close()
        
        # Gráfico 2: Matriz de confusión
        y_prob = self.model.predict(self.X_test, verbose=0).ravel()
        y_pred = (y_prob >= 0.5).astype(int)
        cm = confusion_matrix(self.y_test, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   cbar_kws={'label': 'Número de predicciones'},
                   annot_kws={'size': 14, 'weight': 'bold'})
        plt.title('Matriz de Confusión', fontsize=16, fontweight='bold')
        plt.xlabel('Predicción', fontsize=13)
        plt.ylabel('Real', fontsize=13)
        plt.tight_layout()
        plt.savefig('matriz_confusion.png', dpi=300, bbox_inches='tight')
        print("✓ Guardado: matriz_confusion.png")
        plt.close()
        
        # Gráfico 3: Métricas
        metricas = {
            'Accuracy': accuracy_score(self.y_test, y_pred),
            'Precision': precision_score(self.y_test, y_pred),
            'Recall': recall_score(self.y_test, y_pred),
            'F1': f1_score(self.y_test, y_pred)
        }
        
        plt.figure(figsize=(10, 6))
        colors = ['#2ecc71' if v >= 0.85 else '#f39c12' if v >= 0.80 else '#e74c3c' 
                 for v in metricas.values()]
        bars = plt.bar(metricas.keys(), metricas.values(), color=colors, 
                      edgecolor='black', linewidth=2)
        
        for bar, val in zip(bars, metricas.values()):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{val:.3f}', ha='center', fontweight='bold', fontsize=12)
        
        plt.axhline(0.85, color='green', linestyle='--', alpha=0.7, label='Óptimo (0.85)')
        plt.axhline(0.80, color='orange', linestyle='--', alpha=0.7, label='Mínimo (0.80)')
        plt.title('Métricas de Desempeño del Modelo', fontsize=16, fontweight='bold')
        plt.ylabel('Valor', fontsize=13)
        plt.ylim(0, 1.05)
        plt.legend()
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig('metricas_comparativas.png', dpi=300, bbox_inches='tight')
        print("✓ Guardado: metricas_comparativas.png")
        plt.close()


# ============================================================================
# GENERADOR DE DATASET
# ============================================================================

def generar_dataset(n=200):
    """Genera dataset clínico simulado"""
    print(f"\n{'='*70}")
    print("🔬 GENERANDO DATASET CLÍNICO")
    print(f"{'='*70}")
    
    np.random.seed(42)
    datos = []
    
    # 50% pacientes sanos
    for _ in range(n//2):
        datos.append({
            'edad': np.random.randint(20, 45),
            'sexo': np.random.choice(['M', 'F']),
            'presion_sistolica': np.random.randint(110, 130),
            'presion_diastolica': np.random.randint(70, 85),
            'glucosa': np.random.randint(80, 110),
            'frecuencia_cardiaca': np.random.randint(65, 80),
            'imc': round(np.random.uniform(20, 26), 1),
            'colesterol': np.random.randint(150, 190),
            'fumador': np.random.choice(['No', 'Si'], p=[0.8, 0.2]),
            'antecedente_familiar': np.random.choice(['No', 'Si'], p=[0.7, 0.3]),
            'sintoma_principal': np.random.choice(['Cefalea', 'Fiebre', 'Fatiga']),
            'diagnostico': 0
        })
    
    # 50% pacientes enfermos
    for _ in range(n//2):
        datos.append({
            'edad': np.random.randint(45, 75),
            'sexo': np.random.choice(['M', 'F']),
            'presion_sistolica': np.random.randint(140, 165),
            'presion_diastolica': np.random.randint(88, 105),
            'glucosa': np.random.randint(120, 165),
            'frecuencia_cardiaca': np.random.randint(82, 100),
            'imc': round(np.random.uniform(28, 35), 1),
            'colesterol': np.random.randint(210, 275),
            'fumador': np.random.choice(['No', 'Si'], p=[0.3, 0.7]),
            'antecedente_familiar': np.random.choice(['No', 'Si'], p=[0.2, 0.8]),
            'sintoma_principal': np.random.choice(['Dolor_pecho', 'Disnea', 'Palpitaciones']),
            'diagnostico': 1
        })
    
    df = pd.DataFrame(datos).sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Agregar valores faltantes
    for _ in range(int(n * 0.02)):
        col = np.random.choice(['imc', 'colesterol'])
        idx = np.random.randint(0, len(df))
        df.loc[idx, col] = np.nan
    
    print(f"\n✅ Dataset generado: {len(df)} pacientes")
    print(f"   Clase 0 (sanos):    {(df['diagnostico']==0).sum()}")
    print(f"   Clase 1 (enfermos): {(df['diagnostico']==1).sum()}")
    
    # Guardar dataset
    df.to_csv('dataset_pacientes.csv', index=False)
    print(f"✅ Dataset guardado en: dataset_pacientes.csv")
    
    return df


# ============================================================================
# FUNCIÓN PRINCIPAL
# ============================================================================

def main():
    """Ejecuta el taller completo"""
    print("\n" + "="*70)
    print("🏥 TALLER DE GESTIÓN DE PROYECTOS DE IA")
    print("   Sistema Inteligente de Diagnóstico Médico")
    print("="*70)
    
    # Inicializar componentes
    registro = RegistroDecisiones()
    etico = AnalizadorEtico()
    sistema = SistemaDiagnosticoMedico()
    
    # FASE 1: Planeación
    registro.registrar(
        "Gerente de Proyecto",
        "Planeación Estratégica",
        "Definir MVP con clasificación binaria de riesgo clínico",
        "Prototipo académico con métricas de recall > 0.85 por contexto médico crítico"
    )
    
    # FASE 2: Generación de datos
    df = generar_dataset(n=200)
    
    # FASE 3: Análisis ético de datos
    etico.analizar_dataset(df)
    
    registro.registrar(
        "Científico de Datos",
        "Análisis de Datos",
        "Aplicar imputación por mediana/moda y normalización estándar",
        "Minimiza pérdida de información y evita sesgos por valores ausentes"
    )
    
    # FASE 4: Preparación de datos
    sistema.preparar_datos(df)
    
    registro.registrar(
        "Ingeniero de Software",
        "Preparación de Datos",
        "Implementar pipeline de preprocesamiento reproducible con ColumnTransformer",
        "Garantiza consistencia entre entrenamiento y producción"
    )
    
    # FASE 5: Construcción del modelo
    sistema.construir_modelo()
    
    registro.registrar(
        "Científico de Datos",
        "Diseño del Modelo",
        "Red neuronal [32, 16] con dropout 0.2 y optimizador Adam",
        "Balance entre capacidad de aprendizaje y prevención de overfitting"
    )
    
    # FASE 6: Entrenamiento
    sistema.entrenar(epochs=60)
    
    # FASE 7: Evaluación
    y_pred = sistema.evaluar()
    
    # FASE 8: Evaluación ética
    etico.evaluar_metricas(sistema.y_test, y_pred)
    
    registro.registrar(
        "Responsable de Ética",
        "Evaluación Ética",
        "Requiere mejoras en recall y supervisión humana obligatoria",
        "Los falsos negativos representan riesgo crítico para seguridad del paciente"
    )
    
    # FASE 9: Recomendaciones
    etico.generar_recomendaciones()
    
    registro.registrar(
        "Usuario Final (Personal Clínico)",
        "Evaluación de Usabilidad",
        "Sistema requiere interfaz clara con advertencias explícitas de limitaciones",
        "Personal médico necesita comprender nivel de confianza y restricciones"
    )
    
    # FASE 10: Decisión final
    acc = accuracy_score(sistema.y_test, y_pred)
    rec = recall_score(sistema.y_test, y_pred)
    
    print(f"\n{'='*70}")
    print("📊 RESUMEN DE MÉTRICAS FINALES")
    print(f"{'='*70}")
    print(f"   Accuracy: {acc:.4f} {'✅' if acc >= 0.80 else '❌'}")
    print(f"   Recall:   {rec:.4f} {'✅' if rec >= 0.85 else '❌'}")
    
    if acc >= 0.80 and rec >= 0.85:
        decision = "✅ Aprobar con restricciones (supervisión humana obligatoria)"
        just = "Métricas cumplen umbrales mínimos con medidas de mitigación apropiadas"
    elif acc >= 0.75:
        decision = "⏸️ Requerir mejoras significativas antes de implementación"
        just = "Algunas métricas no alcanzan umbrales. Requiere más datos y validación"
    else:
        decision = "❌ No aprobar para implementación"
        just = "Riesgos identificados son demasiado altos para un sistema de salud"
    
    registro.registrar(
        "Gerente de Proyecto",
        "Decisión Final",
        decision,
        just
    )
    
    # FASE 11: Informe final
    registro.generar_informe()
    
    # FASE 12: Guardar resultados
    sistema.guardar_modelo()
    sistema.generar_graficos()
    
    # Resumen final
    print(f"\n{'='*70}")
    print("✅ TALLER COMPLETADO")
    print(f"{'='*70}")
    print("\n📁 Archivos generados:")
    print("   ✓ dataset_pacientes.csv")
    print("   ✓ modelo_diagnostico.keras")
    print("   ✓ registro_decisiones.txt")
    print("   ✓ historia_entrenamiento.png")
    print("   ✓ matriz_confusion.png")
    print("   ✓ metricas_comparativas.png")
    print("\n🎓 Siguiente paso: Preparar la presentación final del equipo")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()