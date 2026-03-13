import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

#* LOS CAMBIOS ESTÁN MARCADOS CON UN ^^, y tambien de color verde

#? ========== CONFIGURACIÓN DE RUTAS ==========
#! Rutas de la carpeta de entrenamiento y validación

PATH_ENTRENAMIENTO = r"c:\Users\Israr\Desktop\ESPECIALIZACIÓN DE IA Y BIG DATA\PROGRAMACIÓN DE INTELIGENCIA ARTIFICIAL\UNIDAD 2\PRACTICA 2 - CLASIFICACIÓN Y DETECCTIÓN DE RESIDUOS - copia\dataset_reciclaje\entrenamiento"
PATH_VALIDACION = r"c:\Users\Israr\Desktop\ESPECIALIZACIÓN DE IA Y BIG DATA\PROGRAMACIÓN DE INTELIGENCIA ARTIFICIAL\UNIDAD 2\PRACTICA 2 - CLASIFICACIÓN Y DETECCTIÓN DE RESIDUOS - copia\dataset_reciclaje\validación"

#? ========== 1. CARGAR DATASET DESDE CARPETAS ==========
print("📁 Cargando dataset...")

#! Augmentation para que el dataset sea más robusto
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

#! Cargar datos de entrenamiento
#* ^^ CAMBIO 2: Cambiar a clasificación multiclase (categorical)
#* ^^ CAMBIO 3: Mapeo de 4 clases: cartón, vidrio, metal, plástico
train_ds = train_datagen.flow_from_directory(
    PATH_ENTRENAMIENTO,
    target_size=(224, 224),          #* Tamaño ideal para MobileNetV2
    batch_size=32,
    class_mode='categorical',         #* Clasificación multiclase (4 categorías)
    classes={'papel': 0, 'vidrio': 1, 'metal': 2, 'plastico': 3}  #* Mapeo de 4 etiquetas
)
#! Para validación, solo rescalamos (sin augmentation)
val_ds = None

print(f"Dataset cargado:")
print(f"   - Clases encontradas: {train_ds.class_indices}")
print(f"   - Total imágenes: {train_ds.samples}")

#? ========== 2. FEATURE EXTRACTION CON TRANSFER LEARNING ==========
print("\n🔄 Fase 1: FEATURE EXTRACTION")
print("   Cargando MobileNetV2 preentrenado...")

#! Cargar modelo preentrenado
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,                    #* Sin la capa final
    weights='imagenet'                    #* Pesos preentrenados
)

#! Congelar el modelo base
base_model.trainable = False


#! Construir modelo con Feature Extraction
#* ^^ CAMBIO 4: Cambiar capa de salida a 4 neuronas con softmax (Paso A)
model = models.Sequential([
    layers.Input(shape=(224, 224, 3)), 
    base_model,
    layers.GlobalAveragePooling2D(),      #* Reduce dimensión
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),                  #* Regularización para evitar overfitting
    layers.Dense(4, activation='softmax') #* Salida multiclase (4 categorías)
])

#! Compilar con learning rate bajo, 0.001
#* ^^ CAMBIO 5: Cambiar función de pérdida a categorical_crossentropy (flow_from_directory con categorical devuelve one-hot)
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss='categorical_crossentropy', #* Pérdida para clasificación multiclase con one-hot encoding
    metrics=['accuracy']                  #* Métrica de precisión
)

print("Modelo construido para Feature Extraction")
print(model.summary())

#! Entrenar Fase 1: Feature Extraction
print("\n🚀 Entrenando Fase 1 (Feature Extraction)...")

#! Guardar historia de entrenamiento para esta fase
history_1 = model.fit(
    train_ds,                           #* Solo el dataset de entrenamiento
    epochs=5,                           #* Pocas épocas para esta fase
    verbose=1                           #* Mostrar progreso en consola
)

#? ========== 3. FINE-TUNING ==========
print("\nFase 2: FINE-TUNING")
print("   Descongelando últimas capas de MobileNetV2...")

#! Descongelar el modelo base
#* ^^ CAMBIO 6: Fine-Tuning selectivo - descongelar últimas 30 capas (Paso B)
base_model.trainable = True

#! Congelar todas las capas excepto las últimas 30 (donde se procesan formas complejas)
for layer in base_model.layers[:-30]:
    layer.trainable = False

#! Recompilar con learning rate MUCHO MÁS BAJO (0.00001) para no destruir lo aprendido
#* ^^ CAMBIO 7: Cambiar función de pérdida a categorical_crossentropy en Fine-Tuning
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("Modelo LISTO para Fine-Tuning")

#! Entrenar Fase 2: Fine-Tuning
print("\n Entrenando Fase 2 (Fine-Tuning)...")

history_2 = model.fit(
    train_ds,
    epochs=3,
    verbose=1
)

#? ========== 4. COMBINACIÓN DE HISTORIALES ==========
#! Combinar historiales de ambas fases
combined_history = {
    'loss': history_1.history['loss'] + history_2.history['loss'],
    'accuracy': history_1.history['accuracy'] + history_2.history['accuracy']
}

#? ========== 5. EVALUACIÓN ==========
print("\n📊 EVALUACIÓN EN ENTRENAMIENTO:")
loss, accuracy = model.evaluate(train_ds)
print(f"   Pérdida: {loss:.4f}")
print(f"   Precisión: {accuracy*100:.2f}%")

#? ========== 6. VISUALIZACIÓN DE RESULTADOS ==========
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

#! Gráfico de pérdida
epochs = range(1, len(combined_history['loss']) + 1)
ax1.plot(epochs, combined_history['loss'], 'b-', linewidth=2, label='Entrenamiento')
ax1.axvline(x=5, color='gray', linestyle='--', alpha=0.5)  # Marca cambio de fase
ax1.set_title('Pérdida (Loss)')
ax1.set_xlabel('Época')
ax1.set_ylabel('Loss')
ax1.legend()
ax1.grid(True)

#! Gráfico de precisión
ax2.plot(epochs, combined_history['accuracy'], 'b-', linewidth=2, label='Entrenamiento')
ax2.axvline(x=5, color='gray', linestyle='--', alpha=0.5)  # Marca cambio de fase
ax2.set_title('Precisión (Accuracy)')
ax2.set_xlabel('Época')
ax2.set_ylabel('Accuracy')
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.savefig('entrenamiento_residuos.png')
plt.show()

#? ========== 7. GUARDAR MODELO ==========
model.save('modelo_clasificador_residuos.h5')
print("\n Modelo guardado como ----> 'modelo_clasificador_residuos.h5'")

#? ========== 8. PREDICCIÓN EN NUEVA IMAGEN ==========
print("\n FUNCIÓN DE PREDICCIÓN")

#! Esto es para hacer debuggin, el resultado se muestra en StreamLit.
#* ^^ CAMBIO 8: Reescribir función para classificar 4 categorías (multiclase)
def predecir_residuo(ruta_imagen):
    """Predice la categoría de residuo: cartón, vidrio, metal o plástico"""
    
    #! Cargar y procesar imagen
    img = tf.keras.preprocessing.image.load_img(
        ruta_imagen, 
        target_size=(224, 224)
    )
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = tf.expand_dims(img_array, 0)
    img_array /= 255.0
    
    #! Predicción (obtiene 4 probabilidades)
    predicciones = model.predict(img_array, verbose=0)[0]
    
    #! Obtener la clase con mayor probabilidad
    clase_idx = np.argmax(predicciones)
    confianza = float(predicciones[clase_idx] * 100)
    
    #! Mapeo de índices a categorías
    clases_map = {0: "CARTÓN", 1: "VIDRIO", 2: "METAL", 3: "PLÁSTICO"}
    resultado = clases_map[clase_idx]
    
    return resultado, confianza