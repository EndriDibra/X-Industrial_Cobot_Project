import os
import glob
import matplotlib.pyplot as plt
from PIL import Image

# Setting the folder with the architecture images, plus the models and versions to show
folder_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Architectures")
architectures = ["simple_cnn", "complex_cnn", "deeper_cnn"]
variants = ["keras", "fp32", "fp16", "int8"]

for arch in architectures:
    # Creating one figure per architecture, with the four versions side by side
    fig, axes = plt.subplots(1, 4, figsize=(20, 10))
    fig.suptitle(f"Architecture Visualizations: {arch.replace('_', ' ').title()}", fontsize=18, fontweight='bold')

    for idx, var in enumerate(variants):
        ax = axes[idx]

        # Building the search pattern, so .png, .jpg or .jpeg images are all found
        if var == "keras":
            pattern = os.path.join(folder_path, f"{arch}.keras.*")
        else:
            pattern = os.path.join(folder_path, f"{arch}_{var}.tflite.*")

        matches = glob.glob(pattern)

        if matches:
            # Showing the first matching image
            filepath = matches[0]
            img = Image.open(filepath)
            ax.imshow(img)
            ax.set_title(var.upper(), fontsize=14, fontweight='semibold')
        else:
            # Writing which image is missing
            expected_name = f"{arch}.keras.png" if var == "keras" else f"{arch}_{var}.tflite.png"
            ax.text(0.5, 0.5, f"Missing:\n{expected_name}", ha='center', va='center', fontsize=12, color='red')
            ax.set_title(var.upper(), fontsize=14)

        ax.axis('off')  # Hiding the ticks and borders

    # Saving and showing the comparison grid
    plt.tight_layout()
    plt.savefig(os.path.join(folder_path, f"{arch}_comparison_grid.png"), dpi=300, bbox_inches='tight')
    plt.show()
