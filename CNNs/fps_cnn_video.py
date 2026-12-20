import os
import csv
import time
import cv2
import numpy as np
import tensorflow as tf

# Setting up the configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))   # Keeping the model files next to this script

# Listing every model version to benchmark
MODELS_TO_BENCHMARK = [
    "simple_cnn.keras",
    "simple_cnn_fp32.tflite",
    "simple_cnn_fp16.tflite",
    "simple_cnn_int8.tflite",
    "complex_cnn.keras",
    "complex_cnn_fp32.tflite",
    "complex_cnn_fp16.tflite",
    "complex_cnn_int8.tflite",
    "deeper_cnn.keras",
    "deeper_cnn_fp32.tflite",
    "deeper_cnn_fp16.tflite",
    "deeper_cnn_int8.tflite"
]

TEST_DURATION_SEC = 10.0                 # Running each model for this many seconds
OUTPUT_CSV = os.path.join(BASE_DIR, "fps_results.csv")  # Saving the results to this CSV file
VIDEO_SOURCE = 0                         # Using 0 for the webcam, or a video file path
# Keeping this False, because the CNNs contain Rescaling(1./255) and expect raw 0-255 input
NORMALIZE_INPUT = False                  # Using True for 0.0-1.0 input, False for 0-255 input


class GenericModelRunner:
    """Unified wrapper for executing both Keras and TFLite inference."""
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
        # Converting the frame to RGB and resizing it to the model input size
        target_h, target_w = int(self.input_shape[1]), int(self.input_shape[2])
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (target_w, target_h))
        float_frame = resized.astype(np.float32)

        if NORMALIZE_INPUT:
            float_frame /= 255.0

        # Adding the batch dimension
        return np.expand_dims(float_frame, axis=0)

    def predict(self, frame):
        tensor = self.preprocess(frame)

        if self.is_tflite:
            if self.is_int8:
                scale, zero_point = self.input_details[0]['quantization']
                # Converting to int8 with rounding and clipping, no wrap-around
                tensor = np.clip(np.round(tensor / scale + zero_point), -128, 127).astype(np.int8)

            # Running the TFLite model (only the speed matters here, so the output is ignored)
            self.interpreter.set_tensor(self.input_details[0]['index'], tensor)
            self.interpreter.invoke()
            _ = self.interpreter.get_tensor(self.output_details[0]['index'])
        else:
            # Running the Keras model
            _ = self.model.predict(tensor, verbose=0)


def benchmark_single_model(model_name, cap):
    """Runs a 10-second stream benchmark for a specific model."""
    # Loading the model
    print(f"\n[INFO] Initializing: {model_name}")
    try:
        runner = GenericModelRunner(model_name)
    except Exception as e:
        print(f"[ERROR] Failed to load {model_name}: {e}")
        return None, None

    frame_count = 0
    start_time = time.time()
    end_time = start_time + TEST_DURATION_SEC

    # Running one warm-up frame, so graph building and memory allocation are not timed
    ret, frame = cap.read()
    if ret:
        runner.predict(frame)

    print(f"[RUNNING] Benchmarking for {TEST_DURATION_SEC} seconds...")

    while time.time() < end_time:
        # Reading a frame and predicting on it
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Video stream interrupted.")
            break

        runner.predict(frame)
        frame_count += 1

        # Computing the current FPS and the remaining time
        elapsed = time.time() - start_time
        remaining = max(0.0, TEST_DURATION_SEC - elapsed)
        current_fps = frame_count / elapsed if elapsed > 0 else 0.0

        # Drawing the model name, the FPS and the remaining time on the frame
        h, w, _ = frame.shape
        cv2.rectangle(frame, (0, 0), (w, 60), (30, 30, 30), -1)
        cv2.putText(frame, f"Testing: {os.path.basename(model_name)}", (15, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
        cv2.putText(frame, f"FPS: {current_fps:.1f} | Time Left: {remaining:.1f}s", (15, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

        cv2.imshow("CNN Benchmark Engine", frame)

        # Letting the user skip the current model by pressing 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("[USER INTERRUPT] Exiting current model benchmark early.")
            break

    # Computing the average FPS
    total_elapsed = time.time() - start_time
    avg_fps = frame_count / total_elapsed if total_elapsed > 0 else 0.0

    # Computing the average time per frame in milliseconds
    avg_latency_ms = (total_elapsed / frame_count) * 1000.0 if frame_count > 0 else 0.0

    print(f"[COMPLETE] {model_name} -> Avg FPS: {avg_fps:.2f} | Avg Latency: {avg_latency_ms:.2f} ms")
    return avg_fps, avg_latency_ms


def main():
    # Opening the camera
    cap = cv2.VideoCapture(VIDEO_SOURCE)
    if not cap.isOpened():
        print(f"[ERROR] Unable to open video source: {VIDEO_SOURCE}")
        return

    benchmark_results = []

    print("==================================================")
    print("      AUTOMATED CNN FPS BENCHMARK SUITE          ")
    print("==================================================")

    for model_name in MODELS_TO_BENCHMARK:
        # Skipping the models that are missing and noting them in the results
        model_path = os.path.join(BASE_DIR, model_name)
        if not os.path.exists(model_path):
            print(f"[SKIP] File not found: {model_name}")
            benchmark_results.append({
                "model_name": model_name,
                "status": "NOT FOUND",
                "avg_fps": "N/A",
                "avg_latency_ms": "N/A"
            })
            continue

        # Benchmarking the model and storing its result
        avg_fps, avg_latency_ms = benchmark_single_model(model_path, cap)

        if avg_fps is not None:
            benchmark_results.append({
                "model_name": model_name,
                "status": "SUCCESS",
                "avg_fps": f"{avg_fps:.2f}",
                "avg_latency_ms": f"{avg_latency_ms:.2f}"
            })
        else:
            benchmark_results.append({
                "model_name": model_name,
                "status": "LOAD FAILED",
                "avg_fps": "N/A",
                "avg_latency_ms": "N/A"
            })

    # Releasing the camera and closing the window
    cap.release()
    cv2.destroyAllWindows()

    # Saving the results to the CSV file
    with open(OUTPUT_CSV, mode="w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["model_name", "status", "avg_fps", "avg_latency_ms"])
        writer.writeheader()
        writer.writerows(benchmark_results)

    print("\n==================================================")
    print(f"[SUCCESS] Results exported to '{OUTPUT_CSV}'")
    print("==================================================")


if __name__ == "__main__":
    main()
