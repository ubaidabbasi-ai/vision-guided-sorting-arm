# Vision-Guided Sorting Arm

A simulated Franka Panda arm that detects coloured cubes and sorts them into matching bins.

## How it works
1. A virtual camera captures the scene
2. OpenCV detects cubes by colour
3. Pixel positions are converted to world coordinates
4. Inverse kinematics guides the arm to pick and place

## Result
6/6 cubes sorted in the first full run.

https://github.com/user-attachments/assets/44c4e2fb-df8c-49ff-ad3f-01b50227e20e



## Run it
```
conda create -n armsort -c conda-forge python=3.11 pybullet opencv numpy
conda activate armsort
python sorting_arm.py
```

### Built with AI assistance.
