import os
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from skimage.metrics import structural_similarity as ssim
import tensorflow as tf

# Setting up the configuration and paths
# Explaining the MobileNet models trained by tf_models.py with Grad-CAM and Score-CAM.
#
# Measuring what changes in the explanations when a model is converted or quantized:
#   Computing the same explanation method (Score-CAM) on the Keras FP32 model (the baseline)
#   and on its TFLite FP32, FP16 and INT8 versions.
#   Comparing the maps with SSIM, top-k IoU and Spearman correlation, so any difference
#   comes from the model format or the quantization, and not from the method.
#   Drawing Keras Grad-CAM as an extra reference column in the figures only.
#
# Computing Score-CAM the same way for every version:
#   1. Taking the feature maps of the target layer from the Keras FP32 model and turning
#      them into masks (resizing them to the input size and scaling them to 0..1).
#   2. Letting each version classify the image multiplied by each mask, and using the
#      probability of the target class as the weight of that mask.
#   3. Building the CAM as ReLU(sum of weight * feature map).
#   Giving every version exactly the same masked images, so only their answers (scores) differ.
#
# Explaining the class predicted by the Keras baseline for every version, so all maps
# explain the same decision. Still saving each version's own prediction in the CSV.

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "..", "Dataset", "val")
# Looking for the MobileNet models in TFs/ (next to this script)
MODEL_DIRS = [BASE_DIR]
OUTPUT_CSV = os.path.join(BASE_DIR, "crad_cam_results.csv")          # Saving one row per image and version
SUMMARY_CSV = os.path.join(BASE_DIR, "crad_cam_summary.csv")         # Saving the mean and std per architecture and version
IMAGE_OUTPUT_DIR = os.path.join(BASE_DIR, "crad_cam_images")   # Saving the figures here

IMAGES_PER_CLASS = None   # Using None for every validation image (~20 per class), or e.g. 5 for a quick run
TOP_K_CHANNELS = 32       # Using the K most active channels in Score-CAM (speed vs. completeness)
TOPK_IOU_PERCENT = 0.20   # Comparing the 20% hottest pixels in the IoU

# Handling score saturation (MobileNetV2 only)
# MobileNetV2 stays over 98% confident even when most of the image is masked, so the plain
# Score-CAM weights (probabilities) are almost all equal and every version gives the same
# map by construction. Applying two fixes to the architectures listed below:
#   * Checking saturation: saving the spread (max - min) of the mask probabilities per image
#     and version, and marking the image as saturated when the spread is below SATURATION_THRESHOLD.
#   * Using log-odds weights: weights = log(p / (1 - p)) - min over the masks, for the Keras
#     baseline AND all TFLite versions of that architecture. Log-odds stretch the differences
#     between e.g. 0.986 and 0.999, and subtracting the minimum removes the constant part
#     that would otherwise turn the CAM into a plain sum of all feature maps.
#     Note: the INT8 outputs change in steps of 1/256, so near 100% the INT8 log-odds
#     are coarser than the float ones; that loss is a real INT8 effect and shows up in the metrics.
SATURATION_CHECK_ARCHS = {"mobilenet_v2"}
LOG_ODDS_ARCHS = {"mobilenet_v2"}
SATURATION_THRESHOLD = 0.01
LOG_ODDS_EPS = 1e-6       # Clipping the probabilities to [eps, 1 - eps] before the log-odds

# Reading the class names in the same alphabetical order Keras used during training
CLASSES = sorted(
    d for d in os.listdir(DATASET_DIR)
    if os.path.isdir(os.path.join(DATASET_DIR, d)) and not d.startswith(".")
)
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASSES)}

# Listing the architectures and the TFLite versions to explain
ARCHITECTURES = [
    "mobilenet_v2",
    "mobilenet_v3",
]
PRECISIONS = ["fp32.tflite", "fp16.tflite", "int8.tflite"]


# Choosing the target layer and reading the input size
# Skipping these layer types when searching for the target layer
SKIP_LAYER_TYPES = (
    tf.keras.layers.MaxPooling2D,
    tf.keras.layers.AveragePooling2D,
    tf.keras.layers.GlobalAveragePooling2D,
    tf.keras.layers.GlobalMaxPooling2D,
    tf.keras.layers.Dropout,
)


def get_target_layer_name(model, min_spatial_dim=4):
    """
    Walks back from the classifier and returns the last layer with a spatial (4D) output
    of at least min_spatial_dim x min_spatial_dim, skipping pooling/dropout layers.
    This is the final feature map of the backbone (7x7), e.g.:
      mobilenet_v2 -> out_relu (7x7x1280)
      mobilenet_v3 -> last hard-swish activation (7x7x576)
    """
    for layer in reversed(model.layers):
        if isinstance(layer, SKIP_LAYER_TYPES):
            continue
        out_shape = layer.output_shape
        if isinstance(out_shape, list):
            out_shape = out_shape[0]
        if len(out_shape) != 4:
            continue
        h, w = out_shape[1], out_shape[2]
        if h is not None and w is not None and h >= min_spatial_dim and w >= min_spatial_dim:
            return layer.name

    raise ValueError(f"No suitable spatial layer found in model: {model.name}")


def get_model_input_size(model):
    """Extracts expected (height, width) tuple from model input shape."""
    shape = model.input_shape
    if isinstance(shape, list):
        shape = shape[0]
    return (shape[1], shape[2])


def find_model_file(filename):
    """Looks for a model file in TFs/."""
    for folder in MODEL_DIRS:
        path = os.path.join(folder, filename)
        if os.path.exists(path):
            return path
    return None


# Loading the dataset as raw 0-255 floats
def load_dataset(dataset_dir, target_size=(224, 224), images_per_class=None):
    dataset_samples = []

    # Reading the image files of every class folder
    for cls_name in CLASSES:
        cls_dir = os.path.join(dataset_dir, cls_name)
        valid_files = sorted(
            f for f in os.listdir(cls_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
        )
        if not valid_files:
            print(f"[Warning] No images found in: {cls_dir}")
            continue
        if images_per_class is not None:
            valid_files = valid_files[:images_per_class]

        for i, fname in enumerate(valid_files):
            # Loading the image and converting it from BGR to RGB
            raw_img = cv2.imread(os.path.join(cls_dir, fname))
            raw_img = cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB)
            # Resizing the image (cv2.resize takes width first, then height)
            raw_img_resized = cv2.resize(raw_img, (target_size[1], target_size[0]))

            # Keeping the raw 0-255 float values, so the layers inside the model normalize them correctly
            img_array = raw_img_resized.astype(np.float32)[np.newaxis, ...]

            dataset_samples.append({
                "img_array": img_array,
                "raw_img": raw_img_resized,
                "label_name": cls_name,
                "label_idx": CLASS_TO_IDX[cls_name],
                "filename": fname,
                "show_in_figure": i == 0,   # Putting the first image of each class in the figure
            })

    print(f"[Dataset Loaded] {len(dataset_samples)} images loaded.")
    return dataset_samples


# Running the Keras and TFLite models
class TFLiteRunner:
    """Keeps one interpreter open and returns float probabilities for a batch of 1 image."""

    def __init__(self, tflite_path):
        self.interpreter = tf.lite.Interpreter(model_path=tflite_path)
        self.interpreter.allocate_tensors()
        self.input_detail = self.interpreter.get_input_details()[0]
        self.output_detail = self.interpreter.get_output_details()[0]

    def predict(self, img_array):
        self.interpreter.set_tensor(self.input_detail["index"], prepare_tflite_input(img_array, self.input_detail))
        self.interpreter.invoke()
        return read_tflite_output(self.interpreter, self.output_detail)[0]


def prepare_tflite_input(img_array, input_detail):
    # Converting the image to the input type the TFLite model expects
    if input_detail["dtype"] == np.int8:
        scale, zero_point = input_detail["quantization"]
        if scale > 0:
            # Converting to int8 with rounding and clipping, no wrap-around
            return np.clip(np.round(img_array / scale + zero_point), -128, 127).astype(np.int8)
        return img_array.astype(np.int8)
    return img_array.astype(np.float32)


def read_tflite_output(interpreter, output_detail):
    """Returns the model output as float probabilities (dequantizes INT8 outputs)."""
    output = interpreter.get_tensor(output_detail["index"])
    if output_detail["dtype"] == np.int8:
        scale, zero_point = output_detail["quantization"]
        if scale > 0:
            return (output.astype(np.float32) - zero_point) * scale
    return output.astype(np.float32)


# Computing the CAMs and normalizing them
def normalize_cam(cam):
    """ReLU + 99th percentile normalization to [0, 1]."""
    cam = np.maximum(cam, 0)
    p99 = np.percentile(cam, 99)
    if p99 > 0:
        return np.clip(cam / p99, 0, 1.0)
    max_val = np.max(cam)
    return cam / (max_val + 1e-8) if max_val > 0 else cam


def compute_keras_gradcam(grad_model, img_array, target_class):
    """Grad-CAM on the Keras model (reference only). training=False keeps augmentation OFF."""
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array, training=False)
        class_channel = predictions[:, target_class]

    # Averaging the gradients per channel and weighting the feature maps with them
    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    heatmap = conv_outputs[0] @ pooled_grads[..., tf.newaxis]
    return normalize_cam(tf.squeeze(heatmap).numpy())


def make_scorecam_masks(feature_maps, input_hw, top_k):
    """
    Picks the top_k most active channels of the (Keras FP32) feature maps and turns each
    into a [0, 1] mask at input resolution. The same masks are used for every variant.
    """
    H, W, C = feature_maps.shape
    # Picking the channels with the highest average activation
    channel_means = feature_maps.mean(axis=(0, 1))
    channels = np.argsort(channel_means)[-min(top_k, C):]

    masks = []
    for c in channels:
        # Resizing the channel to the input size and scaling it to 0..1
        mask = cv2.resize(feature_maps[:, :, c], (input_hw[1], input_hw[0]), interpolation=cv2.INTER_LINEAR)
        denom = mask.max() - mask.min()
        mask = (mask - mask.min()) / denom if denom > 0 else np.zeros_like(mask)
        masks.append(mask.astype(np.float32))
    return channels, np.stack(masks)          # (K,), (K, H_in, W_in)


def scorecam_from_scores(feature_maps, channels, scores):
    """CAM = ReLU(sum_k score_k * feature_map_k), computed at feature-map resolution."""
    cam = np.zeros(feature_maps.shape[:2], dtype=np.float32)
    for c, s in zip(channels, scores):
        cam += s * feature_maps[:, :, c]
    return normalize_cam(cam)


def score_weights(probs, use_log_odds):
    """Turns the mask probabilities into Score-CAM weights (plain or log-odds, see config)."""
    probs = np.asarray(probs, dtype=np.float64)
    if not use_log_odds:
        return probs
    p = np.clip(probs, LOG_ODDS_EPS, 1 - LOG_ODDS_EPS)
    log_odds = np.log(p / (1 - p))
    return log_odds - log_odds.min()


def keras_scores(keras_model, img_array, masks, target_class):
    """Target-class probability of the Keras model for every masked image (one batch)."""
    masked = img_array * masks[..., np.newaxis]                         # (K, H, W, 3)
    # Running all masked images in one batch, with augmentation turned OFF (training=False)
    probs = keras_model(masked, training=False).numpy()
    return probs[:, target_class]


def tflite_scores(runner, img_array, masks, target_class):
    """Target-class probability of a TFLite model for every masked image."""
    return np.array([
        runner.predict(img_array * mask[np.newaxis, ..., np.newaxis])[target_class]
        for mask in masks
    ])


# Comparing the maps and drawing the heatmap overlays
def compute_topk_iou(map1, map2, top_k_percent=TOPK_IOU_PERCENT):
    # Keeping the hottest pixels of each map and measuring how much they overlap
    k1 = max(1, int(map1.size * top_k_percent))
    k2 = max(1, int(map2.size * top_k_percent))

    thresh1 = np.sort(map1.ravel())[-k1]
    thresh2 = np.sort(map2.ravel())[-k2]

    bin1 = map1 >= thresh1
    bin2 = map2 >= thresh2

    intersection = np.logical_and(bin1, bin2).sum()
    union = np.logical_or(bin1, bin2).sum()
    return intersection / (union + 1e-8)


def compare_maps(base_cam, other_cam, input_hw):
    """SSIM, top-k IoU and Spearman, computed at input resolution so every architecture is comparable."""
    a = cv2.resize(base_cam, (input_hw[1], input_hw[0]), interpolation=cv2.INTER_LINEAR)
    b = cv2.resize(other_cam, (input_hw[1], input_hw[0]), interpolation=cv2.INTER_LINEAR)

    ssim_score = ssim(a, b, data_range=1.0)
    iou_score = compute_topk_iou(a, b)

    if np.all(a == a.flat[0]) or np.all(b == b.flat[0]):
        spearman_corr = np.nan          # Leaving it empty, because it is undefined for a constant map
    else:
        spearman_corr, _ = spearmanr(a.ravel(), b.ravel())
    return ssim_score, iou_score, spearman_corr


def overlay_heatmap(heatmap, raw_img, threshold=0.15, alpha=0.5):
    # Coloring the heatmap and blending it only over the pixels above the threshold
    heatmap_resized = cv2.resize(heatmap, (raw_img.shape[1], raw_img.shape[0]))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)

    heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

    active_mask = heatmap_resized > threshold
    output = raw_img.copy().astype(np.float32)

    output[active_mask] = (
        raw_img[active_mask] * (1 - alpha) + heatmap_colored[active_mask] * alpha
    )

    return np.uint8(np.clip(output, 0, 255))


def prediction_status(keras_correct, tflite_correct):
    # Describing which of the two models predicted the correct class
    if keras_correct and tflite_correct:
        return "Both Correct"
    if keras_correct:
        return "FP32 Correct / Quantized Failed"
    if tflite_correct:
        return "FP32 Failed / Quantized Correct"
    return "Both Incorrect"


# Running the whole experiment
def run_crad_cam_experiment():
    os.makedirs(IMAGE_OUTPUT_DIR, exist_ok=True)
    results = []

    for arch in ARCHITECTURES:
        # Loading the Keras baseline model, or skipping the architecture if it is missing
        keras_path = find_model_file(f"{arch}.keras")
        if keras_path is None:
            print(f"[Warning] Missing baseline: {arch}.keras (looked in TFs/). Skipping.")
            continue
        model_dir = os.path.dirname(keras_path)

        print(f"\n---> Evaluating Architecture: {arch}")
        keras_model = tf.keras.models.load_model(keras_path)

        # Finding the target layer and the input size
        target_layer = get_target_layer_name(keras_model, min_spatial_dim=4)
        input_hw = get_model_input_size(keras_model)
        print(f"     Target layer: '{target_layer}' {keras_model.get_layer(target_layer).output_shape}")
        print(f"     Input shape:  {input_hw}")

        # Deciding the saturation handling for this architecture (see the config at the top)
        use_log_odds = arch in LOG_ODDS_ARCHS
        check_saturation = arch in SATURATION_CHECK_ARCHS
        print(f"     Score-CAM weights: {'log-odds' if use_log_odds else 'probability'}"
              f"{' | saturation check ON' if check_saturation else ''}")

        # Building one model that returns both the target-layer features and the class probabilities
        feat_model = tf.keras.models.Model(
            inputs=keras_model.inputs,
            outputs=[keras_model.get_layer(target_layer).output, keras_model.output],
        )

        # Opening the TFLite interpreters once per architecture
        runners = {}
        for prec in PRECISIONS:
            path = os.path.join(model_dir, f"{arch}_{prec}")
            if os.path.exists(path):
                runners[prec.replace(".tflite", "")] = TFLiteRunner(path)
            else:
                print(f"     [Warning] Missing {arch}_{prec}")

        # Loading the images and preparing the figure grid
        dataset_samples = load_dataset(DATASET_DIR, input_hw, IMAGES_PER_CLASS)
        figure_samples = [s for s in dataset_samples if s["show_in_figure"]]
        columns = ["Keras Grad-CAM (ref)", "Keras Score-CAM (baseline)"] + [
            f"TFLite {p.upper()} Score-CAM" for p in ["fp32", "fp16", "int8"]
        ]
        fig, axes = plt.subplots(len(figure_samples), len(columns),
                                 figsize=(4.2 * len(columns), 4.2 * len(figure_samples)), squeeze=False)
        weighting_note = " (log-odds weights)" if use_log_odds else ""
        fig.suptitle(f"Score-CAM consistency across model formats: {arch}{weighting_note}",
                     fontsize=16, fontweight="bold")
        row = 0

        for n, sample in enumerate(dataset_samples, start=1):
            img_array = sample["img_array"]
            raw_img = sample["raw_img"]
            gt_idx = sample["label_idx"]

            # Running the baseline model with augmentation turned OFF
            feature_maps, probs = feat_model(img_array, training=False)
            feature_maps = feature_maps[0].numpy()
            keras_class = int(np.argmax(probs[0]))
            target_class = keras_class      # Explaining the baseline's decision in every version

            # Making the masks once and using the same masks for every version
            channels, masks = make_scorecam_masks(feature_maps, input_hw, TOP_K_CHANNELS)

            # Computing the Grad-CAM reference and the Keras Score-CAM baseline
            gradcam = compute_keras_gradcam(feat_model, img_array, target_class)
            base_probs = keras_scores(keras_model, img_array, masks, target_class)
            base_cam = scorecam_from_scores(
                feature_maps, channels, score_weights(base_probs, use_log_odds))

            cams = {}
            for prec, runner in runners.items():
                # Computing the Score-CAM of this TFLite version and comparing it with the baseline
                tflite_class = int(np.argmax(runner.predict(img_array)))
                variant_probs = tflite_scores(runner, img_array, masks, target_class)
                cams[prec] = scorecam_from_scores(
                    feature_maps, channels, score_weights(variant_probs, use_log_odds))
                ssim_score, iou_score, spearman_corr = compare_maps(base_cam, cams[prec], input_hw)

                # Checking saturation (only for the architectures in SATURATION_CHECK_ARCHS)
                saturation = {}
                if check_saturation:
                    base_spread = float(base_probs.max() - base_probs.min())
                    variant_spread = float(variant_probs.max() - variant_probs.min())
                    saturation = {
                        "keras_score_spread": base_spread,
                        "tflite_score_spread": variant_spread,
                        "saturated": base_spread < SATURATION_THRESHOLD,
                    }

                # Storing the result row of this image and version
                results.append({
                    "score_weighting": "log-odds" if use_log_odds else "probability",
                    **saturation,
                    "architecture": arch,
                    "precision": prec,
                    "image_filename": sample["filename"],
                    "ground_truth_class": sample["label_name"],
                    "keras_predicted_class": CLASSES[keras_class],
                    "tflite_predicted_class": CLASSES[tflite_class],
                    "explained_class": CLASSES[target_class],
                    "prediction_status": prediction_status(keras_class == gt_idx, tflite_class == gt_idx),
                    "ssim": ssim_score,
                    "topk_iou": iou_score,
                    "spearman_consistency": spearman_corr,
                })

            # Drawing the first image of each class in the figure
            if sample["show_in_figure"]:
                panels = [(gradcam, f"Keras Grad-CAM (ref)\nGT: {sample['label_name']} | Pred: {CLASSES[keras_class]}"),
                          (base_cam, "Keras Score-CAM (baseline)")]
                for prec in ["fp32", "fp16", "int8"]:
                    if prec in cams:
                        iou = compute_topk_iou(*[cv2.resize(m, (input_hw[1], input_hw[0])) for m in (base_cam, cams[prec])])
                        panels.append((cams[prec], f"TFLite {prec.upper()} Score-CAM\nIoU vs baseline: {iou:.2f}"))
                    else:
                        panels.append((None, f"Missing\n{arch}_{prec}.tflite"))

                for col, (cam, title) in enumerate(panels):
                    ax = axes[row, col]
                    if cam is None:
                        ax.text(0.5, 0.5, title, ha="center", va="center")
                    else:
                        ax.imshow(overlay_heatmap(cam, raw_img))
                        ax.set_title(title)
                    ax.axis("off")
                row += 1

            # Printing the progress every 10 images
            if n % 10 == 0 or n == len(dataset_samples):
                print(f"     {n}/{len(dataset_samples)} images done")

        # Saving the figure of this architecture
        plt.tight_layout()
        plot_save_path = os.path.join(IMAGE_OUTPUT_DIR, f"{arch}_rich_cam_grid.png")
        plt.savefig(plot_save_path, bbox_inches="tight")
        plt.close()
        print(f"     Saved figure: {plot_save_path}")

    # Saving all the per-image results
    df = pd.DataFrame(results)
    df.to_csv(OUTPUT_CSV, index=False)

    # Summarizing the mean and std over all images, plus how often each version agrees with Keras
    if not df.empty:
        df["agrees_with_keras"] = df["tflite_predicted_class"] == df["keras_predicted_class"]
        summary = df.groupby(["architecture", "precision"]).agg(
            images=("image_filename", "count"),
            ssim_mean=("ssim", "mean"), ssim_std=("ssim", "std"),
            topk_iou_mean=("topk_iou", "mean"), topk_iou_std=("topk_iou", "std"),
            spearman_mean=("spearman_consistency", "mean"), spearman_std=("spearman_consistency", "std"),
            prediction_agreement=("agrees_with_keras", "mean"),
        ).reset_index()

        # Adding the saturation columns, which only exist when an architecture in SATURATION_CHECK_ARCHS was run
        if "saturated" in df.columns:
            checked = df[df["saturated"].notna()].copy()
            checked["saturated"] = checked["saturated"].astype(bool)
            sat = checked.groupby(["architecture", "precision"]).agg(
                keras_score_spread_mean=("keras_score_spread", "mean"),
                tflite_score_spread_mean=("tflite_score_spread", "mean"),
                saturated_fraction=("saturated", "mean"),
            ).reset_index()
            summary = summary.merge(sat, on=["architecture", "precision"], how="left")
        # Noting which score weighting each architecture used
        summary.insert(2, "score_weighting",
                       summary["architecture"].map(lambda a: "log-odds" if a in LOG_ODDS_ARCHS else "probability"))
        summary.to_csv(SUMMARY_CSV, index=False)
        print("\n" + summary.to_string(index=False))

    print(f"\n[Done] Saved per-image results to {OUTPUT_CSV}")
    print(f"[Done] Saved summary to {SUMMARY_CSV}")


if __name__ == "__main__":
    run_crad_cam_experiment()
