import os
import cv2
import numpy as np
import tensorflow as tf

# Setting up the configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "..", "Dataset")

# Choosing the model to test, for example "simple_cnn.keras", "complex_cnn_fp32.tflite" or "deeper_cnn_int8.tflite"
SELECTED_MODEL = os.path.join(BASE_DIR, "complex_cnn_fp32.tflite")
VIDEO_SOURCE = 0

# Reading the class names in the same alphabetical order Keras used during training
CLASS_NAMES = sorted(
    d for d in os.listdir(os.path.join(DATASET_DIR, "train"))
    if os.path.isdir(os.path.join(DATASET_DIR, "train", d)) and not d.startswith(".")
)


class CNNModelRunner:
    """Unified wrapper for Custom CNN models with built-in Rescaling(1./255)."""
    def __init__(self, model_path):
        self.model_path = model_path
        self.is_tflite = model_path.endswith(".tflite")

        if self.is_tflite:
            # Loading the TFLite model and reading its input and output details
            self.interpreter = tf.lite.Interpreter(model_path=model_path)
            self.interpreter.allocate_tensors()
            self.input_details = self.interpreter.get_input_details()
            self.output_details = self.interpreter.get_output_details()
            self.input_shape = self.input_details[0]['shape']
            self.is_int8 = (self.input_details[0]['dtype'] == np.int8)
        else:
            # Loading the Keras model
            self.model = tf.keras.models.load_model(model_path)
            self.input_shape = self.model.input_shape

    def preprocess(self, frame):
        # Reading the input size from the model itself (224x224 for the Sem9 models)
        target_h, target_w = int(self.input_shape[1]), int(self.input_shape[2])
        # Converting the camera frame from BGR to RGB and resizing it
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (target_w, target_h))

        # Keeping the raw 0-255 pixels, because layers.Rescaling(1./255) is inside the model
        float_frame = resized.astype(np.float32)

        # Adding the batch dimension
        return np.expand_dims(float_frame, axis=0)

    def predict(self, frame):
        tensor = self.preprocess(frame)

        if self.is_tflite:
            if self.is_int8:
                scale, zero_point = self.input_details[0]['quantization']
                if scale > 0:
                    # Mapping the 0-255 pixels into the int8 range (rounding and clipping, no wrap-around)
                    tensor = np.clip(np.round(tensor / scale + zero_point), -128, 127).astype(np.int8)
                else:
                    tensor = tensor.astype(np.int8)

            # Running the TFLite model
            self.interpreter.set_tensor(self.input_details[0]['index'], tensor)
            self.interpreter.invoke()
            output = self.interpreter.get_tensor(self.output_details[0]['index'])

            if self.is_int8:
                # Converting the int8 output back to probabilities
                out_scale, out_zero_point = self.output_details[0]['quantization']
                if out_scale > 0:
                    output = (output.astype(np.float32) - out_zero_point) * out_scale
        else:
            # Running the Keras model
            output = self.model.predict(tensor, verbose=0)

        output = np.squeeze(output)

        # Applying softmax manually if the model returns raw scores instead of probabilities
        if not np.allclose(np.sum(output), 1.0, atol=1e-2):
            exp_out = np.exp(output - np.max(output))
            output = exp_out / np.sum(exp_out)

        # Picking the class with the highest probability
        pred_class_idx = np.argmax(output)
        confidence = output[pred_class_idx]
        class_name = CLASS_NAMES[pred_class_idx] if pred_class_idx < len(CLASS_NAMES) else f"Class {pred_class_idx}"

        return class_name, confidence


def main():
    # Checking that the model file exists
    if not os.path.exists(SELECTED_MODEL):
        print(f"[ERROR] Model file not found: {SELECTED_MODEL}")
        return

    # Loading the model
    print(f"[INFO] Initializing CNN Live Classifier with: {SELECTED_MODEL}")
    try:
        runner = CNNModelRunner(SELECTED_MODEL)
    except Exception as e:
        print(f"[ERROR] Failed to load model {SELECTED_MODEL}: {e}")
        return

    # Opening the camera
    cap = cv2.VideoCapture(VIDEO_SOURCE)
    if not cap.isOpened():
        print(f"[ERROR] Unable to open video source: {VIDEO_SOURCE}")
        return

    while True:
        # Reading a frame from the camera
        ret, frame = cap.read()
        if not ret:
            break

        # Predicting the class and measuring the FPS
        start_time = cv2.getTickCount()
        class_name, confidence = runner.predict(frame)

        time_elapsed = (cv2.getTickCount() - start_time) / cv2.getTickFrequency()
        fps = 1.0 / time_elapsed if time_elapsed > 0 else 0.0

        # Drawing the model name, the FPS and the prediction on the frame
        h, w, _ = frame.shape
        cv2.rectangle(frame, (0, 0), (w, 80), (20, 20, 20), -1)
        cv2.putText(frame, f"Model: {SELECTED_MODEL}", (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(frame, f"FPS: {fps:.1f}", (w - 130, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, f"Pred: {class_name} ({confidence * 100:.1f}%)", (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)

        cv2.imshow("Custom CNN Live Classifier", frame)

        # Quitting when 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Releasing the camera and closing the window
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
