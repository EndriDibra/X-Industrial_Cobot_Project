# X-Industrial_Cobot_Project 
This is a project tailored to my internship conducted with Aalborg university and Fraunhofer IIS, in Dresden, for the autumn semester and academic year 2026-2027.
It investigates the development and evaluation of an AI pipeline combining computer vision and reinforcement learning, built to enable a UR3 collaborative robot to detect, grasp, and insert an industrial plug into its matching socket, both placed previously at arbitrary positions and orientations.

<h2 align="center">UR3e Full Demonstration Video</h2>

<p align="center">
  <a href="https://www.youtube.com/watch?v=lD4TMpEleD8" target="_blank">
    <img width="1275" height="717" alt="Endri_UR3e" src="https://github.com/user-attachments/assets/df94ec1d-a0c7-4406-83f9-6ee0a2779bcc" />
  </a>
</p>

---

### Quick Info
Because the work is conducted for Fraunhofer IIS, i have uploaded in this repository only the code and files that were not done at their facilities, to not violate any copyright rights and permissions.

---

### AI Vision Classification, Detection, Segmentation
So, this implementation starts with the UR3e cobot utilizing its computer vision tasks, by using a Mask R-CNN model, the Detectron2 from META! The main purpose of the vision detector, is to classify and detect an object, and then segment its region-of-interest (ROI), which is a colored mask applied on the object, in order to distinguish it from the other objects around it.

---

### Object Orientation Detection
Then, for the purpose of ensuring that the detector is aware of where do the starting and ending point of the object begin and end, to eliminate the orientation ambiguity, the vision pipeline makes use of a ResNet18 CNN classifier, where it is trained with images that have the top and bottom view of the object.

When the detector sees the object at its top view, then two keypoints (Rear, Front) are placed accordingly, creating an arrow that points and displays the angle that the object currently is at, starting from the the Rear point to the Front point. So, when the view is top, the Rear is placed in the right side of the object, and the Front in the left side of it. If it sees it at its bottom view, the two keypoints are reversed, thus the Rear is in the left side, and the Front in the right side. Finally, the top and bottom options of the object are decided from the user.

<h2 align="left">Plug Detection</h2>

https://github.com/user-attachments/assets/3d6a293c-8642-4628-a75b-da0474d5cde6

<h2 align="left">Multi Plugs Detection</h2>

https://github.com/user-attachments/assets/dfdc2f94-986e-41c6-be43-3dd95b32a150

<h2 align="left">Socket Detection</h2>

https://github.com/user-attachments/assets/3189735c-85e5-479d-81aa-e8236d2689f3

<h2 align="left">Metal Plug Detection</h2>

https://github.com/user-attachments/assets/7592c309-d053-42e4-bfd8-661ae1e09728

<h2 align="left">Black Plug Detection</h2>

https://github.com/user-attachments/assets/210f970f-cf49-48e8-8127-c8c0341f7c0e

<h2 align="left">Black Socket Detection</h2>

https://github.com/user-attachments/assets/adbcae6c-49ce-4ba1-a8be-f61cf944f70e

---

### Object Grasping with MoveIt
After that, the vision pipeline saves the pose of the socket and plug, and by making use of the MoveIt framework, to calculate the inverse kinematics for the plug, so that the UR3e cobot can grasp it, pick it, place it above the socket, and align it with the socket accordingly.

---

### Reinforcement Learning for Object Insertion
The next step, is to insert the plug into the socket, which is achieved by training in new poses and applying a pre-trained RL policy that has learned how to insert a plug, by using camera images and force/torque feedback to perform the contact-rich insertion, a trial and error method.

<h2 align="center">Plug Insertion Video</h2>

<p align="center">
  <a href="https://www.youtube.com/watch?v=qSq0PUcE7L0" target="_blank">
    <img width="1810" height="831" alt="Image" src="https://github.com/user-attachments/assets/e92aa2ca-4a0c-4595-8cde-5d47986df42a" />
  </a>
</p>

---

### Different CNN Architectures and their Quantized Versions Benchmarking
Furthermore, in this project in order to obtain a clearer view on the capabilities of CNN architectures, the ones that the entire vision pipeline is based on, i have benchmarked:
- 3 custom CNNs
- 2 Transfer Learning models
- and their FP32, FP16, and INT8 quantized versions

to check if by getting to lighter versions of the models, we loose a big part of their accuracy and precision.

---

### Explainable Artificial Intelligence (XAI) on CNNs, TFs, ResNet18 and Detectron2 Models
Continuing, i have explored some Explainable Artificial Intelligence (XAI) methods such as Grad-CAM, to provide some transparency and honestly a clearer view on how do the AI CNN models operate, or on what features of the object they focus when classifying them! Deciphering the ambiguity of their the black-box nature. 

<h2 align="center">Detectron2 XAI Results on All 5 Objects</h2>

<p align="center">
  <img width="1749" height="495" alt="plug_xai" src="https://github.com/user-attachments/assets/971a29ed-5b3b-4074-b8fe-b04d1a8f36c8" />
  <img width="1749" height="495" alt="socket_xai" src="https://github.com/user-attachments/assets/b68b26e2-5fbd-4b55-94f9-b88968414b38" />
  <img width="1749" height="495" alt="metal_plug_xai" src="https://github.com/user-attachments/assets/15e6834f-8b09-4273-835c-1c1b19e48f58" />
  <img width="1749" height="495" alt="black_plug_xai" src="https://github.com/user-attachments/assets/9dc5908e-b3d5-460e-80d5-3cc269c39c8d" />
  <img width="1749" height="495" alt="black_socket_xai" src="https://github.com/user-attachments/assets/8d552db0-5d21-4f22-a0a8-30ecd789628a" />
</p>

---

### Custom Made HMI for Training AI Vision Detectors
Finally, to train and test the AI vision models like Detectron2 in this project, i have designed and developed a custom made HMI software tool. It offers options such as:
- Creating a dataset folder
- Capturing images live via a camera or loading them from a folder
- Annotating the objects of interest on the images
- Manually by using SAM2 Vision from META
- Automatically by using SIFT + RANSAC feature detector
- or YOLOE Vision from Ultralytics

Then the user can:
- Split the dataset into train and validation subfolders inside the main dataset folder
- Perform augmentation methods on the images
- and finally Train, Test
- and Run live on camera the fine-tuned detector

Eventually, the user has the option to project the 6D pose of the detected objects to RViz 3D visualizer, to see them in simulation too.

<h2 align="center">HMI Tool Video</h2>

<p align="center">
  <a href="https://www.youtube.com/watch?v=I2uCC1cRZ7M" target="_blank">
    <img width="545" height="376" alt="HMI_Start" src="https://github.com/user-attachments/assets/4319ec64-5752-4321-9b38-dd3c5c899140" />
  </a>
</p>

---

### Conclusion
As shown on the videos and images above, the UR3e cobot and the AI vision pipeline can successfully operate and execute their tasks. The proposed 5 objects are detected properly. The plug is indeed inserted into the socket by the UR3e cobot using its vision pipeline. However, it should be mentioned that rectangular shaped objects like the black socket, can cause a confusion regarding the part of the keypoints (Rear, Front) placement, since the placement is based on the short and long sides of the bounding box of an object. A rectangular shaped object, has its sides equally in length. That can be addressed as a limitation of the vision system, and a future task to be solved.

---

### CNN, Transfer Learning Benchmarking and XAI
The code for the CNN benchmarking and the Score-CAM / Grad-CAM explainability study above is in this repository, together with the dataset, the trained models and the results.

---

#### Repository Structure
```
X-Industrial_Cobot_Project/
├── Dataset/                  # Plug and socket images (train / val)
├── CNNs/                     # 3 custom CNNs
│   ├── cnn_models.py         # Trains, quantizes and benchmarks the 3 CNNs
│   ├── test_cnn_video.py     # Live camera test of one model
│   ├── fps_cnn_video.py      # Live camera FPS benchmark of every model version
│   ├── crad_cam.py           # Score-CAM / Grad-CAM consistency across Keras, FP32, FP16, INT8
│   ├── plots_archi.py        # Grid of architecture images (needs a CNNs/Architectures/ folder)
│   ├── *.keras, *.tflite     # Trained models (Keras, FP32, FP16, INT8)
│   ├── cnns_results.csv, all_metrics_bar_plots.png
│   └── crad_cam_results.csv, crad_cam_summary.csv, crad_cam_images/
└── TFs/                      # 2 transfer learning models (MobileNetV2, MobileNetV3-Small)
    ├── tf_models.py          # Trains, quantizes and benchmarks the 2 MobileNets
    ├── test_tf_video.py      # Live camera test of one model
    ├── test_tf_image.py      # Tests one model on the first val image of each class
    ├── fps_tfs_video.py      # Live camera FPS benchmark of every model version
    ├── crad_cam.py           # Score-CAM / Grad-CAM consistency (log-odds weights for MobileNetV2)
    ├── *.keras, *.tflite     # Trained models (Keras, FP32, FP16, INT8)
    ├── mobilenet_comparison_results.csv, mobilenet_metrics_comparison.png
    └── crad_cam_results.csv, crad_cam_summary.csv, crad_cam_images/
```
The files ending in `_old` (in TFs/) are the MobileNetV2 Score-CAM results before the log-odds weights were added, kept to show the score saturation problem.

---

#### Dataset Structure
The dataset is already split into train and val, with one folder per class. Every image is a 224x224 RGB PNG.
```
Dataset/
├── train/
│   ├── black_plug/      186 images
│   ├── black_socket/    144 images
│   ├── metal_plug/      180 images
│   ├── plug/            198 images
│   └── socket/          198 images
└── val/
    ├── black_plug/       21 images
    ├── black_socket/     16 images
    ├── metal_plug/       20 images
    ├── plug/             22 images
    └── socket/           22 images
```
In total 906 train and 101 val images. The class names are read from the folder names in alphabetical order, so a new class can be added just by adding a new folder in both train/ and val/.

---

#### Installation
The code was run with Python 3.11 and TensorFlow 2.15 (Keras 2).
```bash
pip install tensorflow==2.15.0 opencv-python numpy==1.26.4 pandas matplotlib seaborn scikit-learn scikit-image scipy psutil pillow
```

---

#### How to Run the Code
Every script finds the dataset and the models relative to its own location, so it can be run from any folder.

1. Training and benchmarking the models. Each script trains the models, saves the `.keras` model and its FP32, FP16 and INT8 `.tflite` versions, evaluates all of them on the val set, and saves a results CSV and a bar plot of accuracy, precision, recall, F1, size, latency and RAM.
```bash
python CNNs/cnn_models.py
python TFs/tf_models.py
```

2. Testing a model on a live camera. Set `SELECTED_MODEL` at the top of the script to any `.keras` or `.tflite` file, then press `q` to quit.
```bash
python CNNs/test_cnn_video.py
python TFs/test_tf_video.py
```

3. Testing a model on images from the val set. Set `MODEL_PATH` at the top of the script, then press any key for the next image or `q` to quit.
```bash
python TFs/test_tf_image.py
```

4. Measuring the FPS on a live camera. Every model version runs for 10 seconds, and the results are saved to `fps_results.csv` / `mobilenet_fps_results.csv`.
```bash
python CNNs/fps_cnn_video.py
python TFs/fps_tfs_video.py
```

5. Running the explainability (XAI) study. Score-CAM is computed on the Keras model and on its FP32, FP16 and INT8 versions using the same masks, and the maps are compared with SSIM, top-k IoU and Spearman correlation. The results are saved to `crad_cam_results.csv` (one row per image), `crad_cam_summary.csv` (mean and std per model version) and `crad_cam_images/`. Running it again overwrites these files.
```bash
python CNNs/crad_cam.py
python TFs/crad_cam.py
```

---

### Author
- Endri Dibra
- Aalborg University, Aalborg, Denmark
- Fraunhofer IIS, Dresden, Germany

---

### Supervisors
- Dimitris Chrysostomou, AAU
- Martin Dehmel, Fraunhofer IIS

### Academic Year
- 2026 - 2027
