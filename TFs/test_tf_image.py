import os
import cv2
import numpy as np
import tensorflow as tf

# Setting up the configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "..", "Dataset")

# Choosing any trained model: "mobilenet_v3.keras", "mobilenet_v2_int8.tflite",
# or a custom CNN, e.g. os.path.join(BASE_DIR, "..", "CNNs", "simple_cnn.keras")
MODEL_PATH = os.path.join(BASE_DIR, "mobilenet_v3.keras")

# Reading the class names in the same alphabetical order Keras used during training
CLASS_NAMES = sorted(
    d for d in os.listdir(os.path.join(DATASET_DIR, "train"))
    if os.path.isdir(os.path.join(DATASET_DIR, "train", d)) and not d.startswith(".")
)

# Picking the test images: the first validation image of every class
TEST_IMAGE_PATHS = [
    os.path.join(DATASET_DIR, "val", cls, sorted(os.listdir(os.path.join(DATASET_DIR, "val", cls)))[0])
    for cls in CLASS_NAMES
]


def load_runner(model_path):
    """Loads either Keras (.keras) or TFLite (.tflite) model."""
    if model_path.endswith(".tflite"):
        interpreter = tf.lite.Interpreter(model_path=model_path)
        interpreter.allocate_tensors()
        return ("tflite", interpreter)
    else:
        model = tf.keras.models.load_model(model_path)
        return ("keras", model)


def get_input_size(runner):
    """Reads the expected (height, width) from the model (224x224 for the Sem9 models)."""
    model_type, model_obj = runner
    if model_type == "tflite":
        shape = model_obj.get_input_details()[0]['shape']
    else:
        shape = model_obj.input_shape
    return int(shape[1]), int(shape[2])


def predict_image(runner, image):
    model_type, model_obj = runner
    target_h, target_w = get_input_size(runner)

    # Preparing the image as raw 0-255 floats, because every model has its own scaling layer inside
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (target_w, target_h))
    tensor = np.expand_dims(resized.astype(np.float32), axis=0)

    # Running the model
    if model_type == "tflite":
        input_details = model_obj.get_input_details()
        output_details = model_obj.get_output_details()

        # Converting to int8 for the INT8 model (rounding and clipping, no wrap-around)
        if input_details[0]['dtype'] == np.int8:
            scale, zero_point = input_details[0]['quantization']
            if scale > 0:
                tensor = np.clip(np.round(tensor / scale + zero_point), -128, 127).astype(np.int8)
            else:
                tensor = tensor.astype(np.int8)

        model_obj.set_tensor(input_details[0]['index'], tensor)
        model_obj.invoke()
        output = model_obj.get_tensor(output_details[0]['index'])

        # Converting the int8 output back to probabilities
        if input_details[0]['dtype'] == np.int8:
            out_scale, out_zero_point = output_details[0]['quantization']
            if out_scale > 0:
                output = (output.astype(np.float32) - out_zero_point) * out_scale
    else:
        output = model_obj.predict(tensor, verbose=0)

    # Making sure the output is a set of probabilities
    output = np.squeeze(output)
    if not np.allclose(np.sum(output), 1.0, atol=1e-2):
        exp_out = np.exp(output - np.max(output))
        output = exp_out / np.sum(exp_out)

    # Returning the class with the highest probability
    pred_idx = np.argmax(output)
    return CLASS_NAMES[pred_idx], output[pred_idx]


def main():
    # Checking that the model file exists and loading it
    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Model file missing: {MODEL_PATH}")
        return

    runner = load_runner(MODEL_PATH)
    print(f"[INFO] Successfully loaded model: {MODEL_PATH}")
    print(f"[INFO] Classes: {CLASS_NAMES}")
    print("[INFO] Press any key in the GUI window to step to the next image (or 'q' to quit).\n")

    for img_path in TEST_IMAGE_PATHS:
        # Skipping images that are missing or cannot be read
        if not os.path.exists(img_path):
            print(f"[SKIP] Image not found: {img_path}")
            continue

        frame = cv2.imread(img_path)
        if frame is None:
            continue

        # Predicting the class and printing it next to the true class
        pred_class, confidence = predict_image(runner, frame)
        true_class = os.path.basename(os.path.dirname(img_path))
        print(f"File: {os.path.basename(img_path)} | True: {true_class} | Prediction: {pred_class} ({confidence * 100:.1f}%)")

        # Enlarging the small image and writing the prediction on it
        frame = cv2.resize(frame, (448, 448))
        h, w, _ = frame.shape
        cv2.rectangle(frame, (0, 0), (w, 50), (30, 30, 30), -1)
        cv2.putText(frame, f"Pred: {pred_class} ({confidence * 100:.1f}%)", (15, 33),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        # Showing the image and waiting for a key press
        cv2.imshow("Windows Model Test", frame)
        key = cv2.waitKey(0) & 0xFF
        if key == ord('q'):
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
