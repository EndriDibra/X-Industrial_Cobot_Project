# X-Industrial_Cobot_Project
This is a project tailored to my internship conducted with Aalborg university and Fraunhofer IIS, in Dresden, for autumn semester and academic year 2026-2027.
It investigates the development and evaluation of an AI pipeline combining computer vision and reinforcement learning, built to enable a UR3 collaborative robot to detect, grasp, and insert an industrial plug into its matching socket, both placed previously at arbitrary positions and orientations.

### AI Vision Classification, Detection, Segmentation
So, this implementation starts with the UR3e cobot utilizing its computer vision tasks, by using a Mask R-CNN model, the Detectron2 from META! The main purpose of the vision detector, is to classify and detect an object, and then segment its region-of-interest (ROI), which is a colored mask applied on the object, in order to distinguish it from the other objects around it.

<h2 align="center">Plug</h2>

<p align="center">
  <img src="https://github.com/user-attachments/assets/3d6a293c-8642-4628-a75b-da0474d5cde6" width="350" title="Plug">
</p>

### Object Orientation Detection
Then, for the purpose of ensuring that the detector is aware of where do the starting and ending point of the object begin and end, to eliminate the orientation ambiguity, the vision pipeline makes use of a ResNet18 CNN classifier, where it is trained with images that have the top and bottom view of the object. When the detector sees the object at its top view, then two keypoints (Rear, Front) are placed accordingly, creating an arrow that points and displays the angle that the object currently is at, starting from the the Rear point to the Front point. So, when the view is top, the Rear is placed in the right side of the object, and the Front in the left side of it. If it sees it at its bottom view, the two keypoints are reversed, thus the Rear is in the left side, and the Front in the right side. Finally, the top and bottom options of the object are decided from the user.

### Object Grasping with MoveIt
After that, the vision pipeline saves the pose of the socket and plug, and by making use of the MoveIt framework, to calculate the inverse kinematics for the plug, so that the UR3e cobot can grasp it, pick it, place it above the socket, and align it with the socket accordingly.

### Reinforcement Learning for Object Manipulation
The next step, is to insert the plug into the socket, which is achieved by training in new poses and applying a pre-trained RL policy that has learned how to insert a plug, by using camera images and force/torque feedback to perform the contact-rich insertion, a trial and error method.

### Different CNN Architectures and their Quantized Versions Benchmarking
Furthermore, in this project in order to obtain a clearer view on the capabilities of CNN architectures, the ones that the entire vision pipeline is based on, i have benchmarked 3 custom CNNs, 2 transfer-learning models, and their FP32, FP16, and INT8 quantized versions, to check if by getting to lighter versions of the models, we loose a big part of their accuracy and precision.

### Explainable Artificial Intelligence (XAI) on CNN Models and Detectron2
Continuing, i have explored some Explainable Artificial Intelligence (XAI) methods such as Grad-CAM, to provide some transparency and honestly a clearer view on how do the AI CNN models operate, or on what features of the object they focus when classifying them! Deciphering the ambiguity of their the black-box nature. 

### Custom Made HMI for Training AI Vision Detectors
Finally, to train and test the AI vision models like Detectron2 in this project, i have designed and developed a custom made HMI software tool. It offers options such as creating a dataset folder, capturing images live via a camera or loading them from a folder, annotating the objects of interest on the images manually by using SAM2 Vision from META or automatically by using SIFT + RANSAC feature detector or YOLOE Vision from Ultralytics. Then the user can split the dataset into train and validation subfolders inside the main dataset folder, perform augmentation and finally train, test and run live on camera the fine-tuned detector. Eventually, the user has the option to project the 6D pose of the detected objects to RViz 3D visualizer, to see them in simulation too.
