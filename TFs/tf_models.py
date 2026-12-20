import os
import time
import psutil
import gc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.metrics import precision_recall_fscore_support

# 1. Setting up the paths and loading the dataset
# The dataset is already split into train and val, and every image is a 224x224 RGB PNG:
#   Sem9/Dataset/train/<class>/*.png
#   Sem9/Dataset/val/<class>/*.png
IMG_HEIGHT, IMG_WIDTH = 224, 224
BATCH_SIZE = 32
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "..", "Dataset")
OUTPUT_DIR = BASE_DIR   # Saving the models, the CSV and the plots next to this script

# Loading the training images, shuffled, with the class taken from each folder name
train_ds = tf.keras.utils.image_dataset_from_directory(
    os.path.join(DATASET_DIR, "train"),
    seed=123,
    image_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    shuffle=True
)

# Reading the class names and how many classes there are
CLASS_NAMES = train_ds.class_names
NUM_CLASSES = len(CLASS_NAMES)

# Loading the validation images, keeping the same class order as in training
val_ds = tf.keras.utils.image_dataset_from_directory(
    os.path.join(DATASET_DIR, "val"),
    class_names=CLASS_NAMES,   # Forcing the same class order as training
    image_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    shuffle=False
)
print(f"Classes ({NUM_CLASSES}): {CLASS_NAMES}")

# Caching the images in memory and preparing the next batch in the background
train_ds = train_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)

# Creating random changes to the training images, so the models learn to generalize
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.15),
    layers.RandomZoom(0.15),
    # Changing the lighting with random brightness and contrast (pixels are still raw 0-255 here)
    layers.RandomBrightness(0.2, value_range=(0, 255)),
    layers.RandomContrast(0.2),
], name="data_augmentation")

# 2. Building the two transfer learning architectures (MobileNetV2 and MobileNetV3-Small)
def build_mobilenet_v2(num_classes=NUM_CLASSES):
    inputs = layers.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3))
    x = data_augmentation(inputs)
    # Scaling the pixels inside the model from 0-255 to the -1 to 1 range MobileNetV2 expects
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)

    # Loading MobileNetV2 with ImageNet weights, without its original classifier
    base_model = tf.keras.applications.MobileNetV2(
        input_tensor=x,
        include_top=False,
        weights='imagenet'
    )
    base_model.trainable = False  # Freezing the backbone while warming up the new head

    # Adding our own classifier head for the plug and socket classes
    x = layers.GlobalAveragePooling2D()(base_model.output)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    return models.Model(inputs=inputs, outputs=outputs), base_model

def build_mobilenet_v3(num_classes=NUM_CLASSES):
    inputs = layers.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3))
    x = data_augmentation(inputs)
    # Keeping the MobileNetV3 preprocessing inside the model graph
    x = tf.keras.applications.mobilenet_v3.preprocess_input(x)

    # Loading MobileNetV3-Small with ImageNet weights, without its original classifier
    base_model = tf.keras.applications.MobileNetV3Small(
        input_tensor=x,
        include_top=False,
        weights='imagenet'
    )
    base_model.trainable = False  # Freezing the backbone while warming up the new head

    # Adding our own classifier head for the plug and socket classes
    x = layers.GlobalAveragePooling2D()(base_model.output)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    return models.Model(inputs=inputs, outputs=outputs), base_model

# Feeding sample images to the INT8 converter, so it can measure the value ranges
def representative_dataset():
    for images, _ in train_ds.take(30):
        for i in range(images.shape[0]):
            img = tf.cast(images[i:i+1], tf.float32)
            yield [img]

def to_int8(img, scale, zero_point):
    """Quantizes a float input to int8 with rounding and clipping (no wrap-around)."""
    q = np.round(np.asarray(img, dtype=np.float32) / scale + zero_point)
    return np.clip(q, -128, 127).astype(np.int8)

def out_path(filename):
    # Building the full path of an output file inside the output folder
    return os.path.join(OUTPUT_DIR, filename)

# 3. Training every model in two stages and exporting its quantized versions
results = {}
arch_builders = {
    "mobilenet_v2": build_mobilenet_v2,
    "mobilenet_v3": build_mobilenet_v3
}

WARMUP_EPOCHS = 4
FINE_TUNE_EPOCHS = 20

for name, builder_func in arch_builders.items():
    print(f"\n================ Training {name.upper()} ================")

    model, base_model = builder_func(NUM_CLASSES)

    # Stage 1: Training only the new classifier head, with the backbone frozen
    print("Stage 1: Warming up top classification head...")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=WARMUP_EPOCHS
    )

    # Stage 2: Unfreezing the backbone and fine-tuning the whole network
    print("Stage 2: Unfreezing base model for fine-tuning...")
    base_model.trainable = True

    # Using a small learning rate that lowers smoothly (cosine decay), to avoid ruining the pretrained weights
    lr_schedule = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=1e-4,
        decay_steps=FINE_TUNE_EPOCHS * len(train_ds)
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr_schedule),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    # Stopping early when the validation loss stops improving, and keeping the best weights
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True
        )
    ]

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=FINE_TUNE_EPOCHS,
        callbacks=callbacks
    )

    # Saving the trained Keras model
    keras_path = out_path(f"{name}.keras")
    model.save(keras_path)
    print(f" Saved original Keras model to '{keras_path}'")

    print(f"Exporting TFLite variants for {name}...")

    # Exporting the FP32 TFLite model (full precision)
    conv_fp32 = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_fp32 = conv_fp32.convert()
    with open(out_path(f"{name}_fp32.tflite"), "wb") as f:
        f.write(tflite_fp32)

    # Exporting the FP16 TFLite model (half precision weights)
    conv_fp16 = tf.lite.TFLiteConverter.from_keras_model(model)
    conv_fp16.optimizations = [tf.lite.Optimize.DEFAULT]
    conv_fp16.target_spec.supported_types = [tf.float16]
    tflite_fp16 = conv_fp16.convert()
    with open(out_path(f"{name}_fp16.tflite"), "wb") as f:
        f.write(tflite_fp16)

    # Exporting the INT8 TFLite model, with a safety fallback for sensitive layers
    conv_int8 = tf.lite.TFLiteConverter.from_keras_model(model)
    conv_int8.optimizations = [tf.lite.Optimize.DEFAULT]
    conv_int8.representative_dataset = representative_dataset
    # Allowing float fallback for depthwise convolutions that are sensitive to weight clipping
    conv_int8.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS_INT8,
        tf.lite.OpsSet.TFLITE_BUILTINS
    ]
    conv_int8.inference_input_type = tf.int8
    conv_int8.inference_output_type = tf.int8

    # Trying the INT8 conversion and printing the error if it fails
    try:
        tflite_int8 = conv_int8.convert()
        with open(out_path(f"{name}_int8.tflite"), "wb") as f:
            f.write(tflite_int8)
    except Exception as e:
        print(f"INT8 conversion failed for {name}: {e}")

    # Freeing the graph and the RAM before training the next model
    del model, base_model
    tf.keras.backend.clear_session()
    gc.collect()

# 4. Evaluating every model version on the validation set
def evaluate_keras(model_path, dataset):
    # Loading the Keras model and measuring the RAM before predicting
    model = tf.keras.models.load_model(model_path)
    y_true, y_pred, latencies = [], [], []
    proc = psutil.Process()
    ram_start = proc.memory_info().rss / (1024 * 1024)

    # Predicting one image at a time and timing each prediction
    for images, labels in dataset:
        for i in range(len(images)):
            img = images[i:i+1]
            t0 = time.perf_counter()
            preds = model.predict(img, verbose=0)
            latencies.append((time.perf_counter() - t0) * 1000)
            y_pred.append(np.argmax(preds[0]))
            y_true.append(labels[i].numpy())

    # Computing the accuracy, precision, recall and F1 score
    ram_end = proc.memory_info().rss / (1024 * 1024)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)
    acc = np.mean(np.array(y_true) == np.array(y_pred))

    # Freeing the model from memory
    del model
    tf.keras.backend.clear_session()
    gc.collect()

    return {
        "Accuracy": acc, "Precision": prec, "Recall": rec, "F1": f1,
        "Size (MB)": os.path.getsize(model_path) / (1024 * 1024),
        "Avg Latency (ms)": np.mean(latencies),
        "RAM Usage (MB)": max(0, ram_end - ram_start)
    }

def evaluate_tflite(tflite_path, dataset):
    # Loading the TFLite model and reading its input and output details
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    # Checking if this is the INT8 model, which needs integer inputs
    is_int8 = input_details[0]['dtype'] == np.int8

    if is_int8:
        input_scale, input_zero_point = input_details[0]['quantization']
        output_scale, output_zero_point = output_details[0]['quantization']

    y_true, y_pred, latencies = [], [], []
    proc = psutil.Process()
    ram_start = proc.memory_info().rss / (1024 * 1024)

    for images, labels in dataset:
        for i in range(len(images)):
            # Keeping the raw 0-255 pixels, because the preprocessing is inside the model
            img = images[i:i+1].numpy().astype(np.float32)

            if is_int8:
                # Converting the pixels straight to int8, without normalizing them twice
                img = to_int8(img, input_scale, input_zero_point)

            interpreter.set_tensor(input_details[0]['index'], img)

            # Running the model and timing it
            t0 = time.perf_counter()
            interpreter.invoke()
            latencies.append((time.perf_counter() - t0) * 1000)

            output_data = interpreter.get_tensor(output_details[0]['index'])

            if is_int8:
                # Converting the int8 output back to probabilities
                output_data = (output_data.astype(np.float32) - output_zero_point) * output_scale

            y_pred.append(np.argmax(output_data[0]))
            y_true.append(labels[i].numpy())

    # Computing the accuracy, precision, recall and F1 score
    ram_end = proc.memory_info().rss / (1024 * 1024)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)
    acc = np.mean(np.array(y_true) == np.array(y_pred))

    del interpreter
    gc.collect()

    return {
        "Accuracy": acc, "Precision": prec, "Recall": rec, "F1": f1,
        "Size (MB)": os.path.getsize(tflite_path) / (1024 * 1024),
        "Avg Latency (ms)": np.mean(latencies),
        "RAM Usage (MB)": max(0, ram_end - ram_start)
    }

# Evaluating the Keras, FP32, FP16 and INT8 versions of both MobileNets
print("\nRunning Evaluation on MobileNet Variants...")
for name in ["mobilenet_v2", "mobilenet_v3"]:
    results[f"{name}_Original_Keras"] = evaluate_keras(out_path(f"{name}.keras"), val_ds)
    results[f"{name}_FP32"] = evaluate_tflite(out_path(f"{name}_fp32.tflite"), val_ds)
    results[f"{name}_FP16"] = evaluate_tflite(out_path(f"{name}_fp16.tflite"), val_ds)
    if os.path.exists(out_path(f"{name}_int8.tflite")):
        results[f"{name}_INT8"] = evaluate_tflite(out_path(f"{name}_int8.tflite"), val_ds)

# 5. Saving the results to a CSV and plotting the comparisons
df_results = pd.DataFrame.from_dict(results, orient='index')
df_results.to_csv(out_path("mobilenet_comparison_results.csv"), index_label="Model_Variant")
print("\n Saved results to 'mobilenet_comparison_results.csv'")

df_plot = df_results.reset_index().rename(columns={'index': 'Variant'})
df_plot['Architecture'] = df_plot['Variant'].apply(lambda x: 'MobileNetV2' if 'v2' in x else 'MobileNetV3-Small')

# Using a 'QuantType' column for the model format, so the 'Precision' metric column is not overwritten
df_plot['QuantType'] = df_plot['Variant'].apply(
    lambda x: 'Keras' if 'Keras' in x else ('FP32' if 'FP32' in x else ('FP16' if 'FP16' in x else 'INT8'))
)

metrics = ["Accuracy", "Precision", "Recall", "F1", "Size (MB)", "Avg Latency (ms)", "RAM Usage (MB)"]

# Creating a 2x4 grid of bar plots, one plot per metric
sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(2, 4, figsize=(24, 11))
axes = axes.flatten()

palettes = ["viridis", "plasma", "inferno", "magma", "cividis", "rocket", "mako"]

for idx, metric in enumerate(metrics):
    sns.barplot(
        data=df_plot,
        x='Architecture',
        y=metric,
        hue='QuantType',
        ax=axes[idx],
        palette=palettes[idx]
    )
    axes[idx].set_title(f"Comparison: {metric}", fontsize=13, fontweight='bold')
    axes[idx].set_xlabel("")
    # Fixing the y axis from 0 to 1 for the score metrics
    if metric in ["Accuracy", "Precision", "Recall", "F1"]:
        axes[idx].set_ylim([0, 1.05])

# Removing the empty 8th plot
fig.delaxes(axes[7])

# Saving and showing the figure
plt.tight_layout()
plt.savefig(out_path("mobilenet_metrics_comparison.png"), dpi=300)
plt.show()
print(" Saved plots to 'mobilenet_metrics_comparison.png'")
