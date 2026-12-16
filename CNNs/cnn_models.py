import os
import time
import psutil
import gc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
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
])

# 2. Building the three architectures (simple, complex and deeper residual CNN)
def build_simple_cnn(num_classes=NUM_CLASSES):
    # Stacking three small convolution blocks followed by a small classifier
    model = models.Sequential([
        layers.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3)),
        data_augmentation,
        layers.Rescaling(1./255),

        layers.Conv2D(32, (3, 3), activation='relu', kernel_regularizer=regularizers.l2(1e-4)),
        layers.MaxPooling2D(),

        layers.Conv2D(64, (3, 3), activation='relu', kernel_regularizer=regularizers.l2(1e-4)),
        layers.MaxPooling2D(),

        layers.Conv2D(128, (3, 3), activation='relu', kernel_regularizer=regularizers.l2(1e-4)),
        layers.MaxPooling2D(),

        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation='softmax')
    ])
    return model

def build_complex_cnn(num_classes=NUM_CLASSES):
    """Stacked Conv blocks stabilized with BatchNormalization."""
    model = models.Sequential([
        layers.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3)),
        data_augmentation,
        layers.Rescaling(1./255),

        # Using block 1: two 32-filter convolutions
        layers.Conv2D(32, (3, 3), padding='same', kernel_regularizer=regularizers.l2(1e-4)),
        layers.BatchNormalization(momentum=0.9),
        layers.Activation('relu'),
        layers.Conv2D(32, (3, 3), padding='same', kernel_regularizer=regularizers.l2(1e-4)),
        layers.BatchNormalization(momentum=0.9),
        layers.Activation('relu'),
        layers.MaxPooling2D(),

        # Using block 2: two 64-filter convolutions
        layers.Conv2D(64, (3, 3), padding='same', kernel_regularizer=regularizers.l2(1e-4)),
        layers.BatchNormalization(momentum=0.9),
        layers.Activation('relu'),
        layers.Conv2D(64, (3, 3), padding='same', kernel_regularizer=regularizers.l2(1e-4)),
        layers.BatchNormalization(momentum=0.9),
        layers.Activation('relu'),
        layers.MaxPooling2D(),

        # Using block 3: two 128-filter convolutions
        layers.Conv2D(128, (3, 3), padding='same', kernel_regularizer=regularizers.l2(1e-4)),
        layers.BatchNormalization(momentum=0.9),
        layers.Activation('relu'),
        layers.Conv2D(128, (3, 3), padding='same', kernel_regularizer=regularizers.l2(1e-4)),
        layers.BatchNormalization(momentum=0.9),
        layers.Activation('relu'),
        layers.GlobalAveragePooling2D(),

        # Adding the classifier head that outputs one probability per class
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation='softmax')
    ])
    return model

def build_deeper_res_cnn(num_classes=NUM_CLASSES):
    """4-Block Residual CNN with Skip Connections to evaluate depth capacity."""
    inputs = layers.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3))
    x = data_augmentation(inputs)
    x = layers.Rescaling(1./255)(x)

    def res_block(tensor, filters):
        # Passing the input through two convolutions
        x = layers.Conv2D(filters, (3, 3), padding='same', kernel_regularizer=regularizers.l2(1e-4))(tensor)
        x = layers.BatchNormalization(momentum=0.9)(x)
        x = layers.Activation('relu')(x)
        x = layers.Conv2D(filters, (3, 3), padding='same', kernel_regularizer=regularizers.l2(1e-4))(x)
        x = layers.BatchNormalization(momentum=0.9)(x)

        # Matching the shortcut to the new number of channels when it changes
        if tensor.shape[-1] != filters:
            shortcut = layers.Conv2D(filters, (1, 1), padding='same')(tensor)
            shortcut = layers.BatchNormalization(momentum=0.9)(shortcut)
        else:
            shortcut = tensor

        # Adding the shortcut back (the skip connection) and halving the image size
        x = layers.Add()([x, shortcut])
        x = layers.Activation('relu')(x)
        return layers.MaxPooling2D()(x)

    x = res_block(x, 32)   # Using block 1
    x = res_block(x, 64)   # Using block 2
    x = res_block(x, 128)  # Using block 3
    x = res_block(x, 256)  # Using block 4

    # Adding the classifier head that outputs one probability per class
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    return models.Model(inputs=inputs, outputs=outputs)

# Feeding sample images to the INT8 converter, so it can measure the value ranges.
# Using raw 0-255 pixels, because the models already contain Rescaling(1./255),
# which is exactly what the models receive when predicting.
def representative_dataset():
    for images, _ in train_ds.take(20):
        for img in images:
            yield [tf.expand_dims(tf.cast(img, tf.float32), axis=0)]

def to_int8(img, scale, zero_point):
    """Quantizes a float input to int8 with rounding and clipping (no wrap-around)."""
    q = np.round(np.asarray(img, dtype=np.float32) / scale + zero_point)
    return np.clip(q, -128, 127).astype(np.int8)

def out_path(filename):
    # Building the full path of an output file inside the output folder
    return os.path.join(OUTPUT_DIR, filename)

# 3. Training every model and exporting its quantized versions
results = {}
arch_builders = {
    "simple_cnn": build_simple_cnn,
    "complex_cnn": build_complex_cnn,
    "deeper_cnn": build_deeper_res_cnn
}

EPOCHS = 25

for name, builder_func in arch_builders.items():
    print(f"\n================ Training {name.upper()} ================")

    model = builder_func(NUM_CLASSES)

    # Using a moderate learning rate (3e-4) to keep BatchNorm stable in the complex and deeper models
    init_lr = 3e-4

    # Lowering the learning rate smoothly over the whole training (cosine decay)
    lr_schedule = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=init_lr,
        decay_steps=EPOCHS * len(train_ds)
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
            patience=7,
            restore_best_weights=True
        )
    ]

    # Training the model
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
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

    # Exporting the fully quantized INT8 TFLite model (integer inputs, weights and outputs)
    conv_int8 = tf.lite.TFLiteConverter.from_keras_model(model)
    conv_int8.optimizations = [tf.lite.Optimize.DEFAULT]
    conv_int8.representative_dataset = representative_dataset
    conv_int8.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv_int8.inference_input_type = tf.int8
    conv_int8.inference_output_type = tf.int8
    tflite_int8 = conv_int8.convert()
    with open(out_path(f"{name}_int8.tflite"), "wb") as f:
        f.write(tflite_int8)

    # Freeing the graph and the RAM before training the next model
    del model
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
            # Keeping the raw 0-255 pixels, because Rescaling(1./255) is inside the model
            img = images[i:i+1].numpy().astype(np.float32)

            if is_int8:
                # Converting the pixels to int8 for the INT8 model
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

# Evaluating the Keras, FP32, FP16 and INT8 versions of every architecture
print("\nRunning Evaluation on All Model Variants...")
for name in arch_builders:
    results[f"{name}_Original_Keras"] = evaluate_keras(out_path(f"{name}.keras"), val_ds)
    results[f"{name}_FP32"] = evaluate_tflite(out_path(f"{name}_fp32.tflite"), val_ds)
    results[f"{name}_FP16"] = evaluate_tflite(out_path(f"{name}_fp16.tflite"), val_ds)
    results[f"{name}_INT8"] = evaluate_tflite(out_path(f"{name}_int8.tflite"), val_ds)

# 5. Saving the results to a CSV and plotting every metric
df_results = pd.DataFrame.from_dict(results, orient='index')
df_results.to_csv(out_path("cnns_results.csv"), index_label="Model_Variant")
print("\n Saved complete results to 'cnns_results.csv'")

df_plot = df_results.reset_index().rename(columns={'index': 'Variant'})

def map_arch(x):
    # Turning the variant name into a readable architecture name
    if 'simple' in x: return 'Simple CNN'
    elif 'complex' in x: return 'Complex CNN'
    else: return 'Deeper Res-CNN'

df_plot['Architecture'] = df_plot['Variant'].apply(map_arch)
# Using a separate column for the model format, so the 'Precision' metric column is not overwritten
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
plt.savefig(out_path("all_metrics_bar_plots.png"), dpi=300)
plt.show()
print(" Saved updated metric bar plots to 'all_metrics_bar_plots.png'")
