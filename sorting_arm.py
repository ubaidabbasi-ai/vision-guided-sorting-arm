"""Vision-guided colour sorting with a Franka Panda in PyBullet.
Run:  python sorting_arm.py            (window)
      python sorting_arm.py --headless (no window, faster)
"""
import csv
import math
import random
import sys
import time

import cv2
import numpy as np
import pybullet as p
import pybullet_data

# ---------- settings ----------
W, H, FOV, NEAR, FAR = 640, 480, 60.0, 0.1, 2.0
CAM_EYE, CAM_TARGET, CAM_UP = (0.5, 0.0, 1.0), (0.5, 0.0, 0.0), (1.0, 0.0, 0.0)
CUBE = 0.05
WORKSPACE = ((0.35, 0.70), (-0.20, 0.20))          # x range, y range (m)
BINS = {"red": (0.30, -0.35), "green": (0.45, -0.35), "blue": (0.60, -0.35)}
RGBA = {"red": (1, 0, 0, 1), "green": (0, 1, 0, 1), "blue": (0, 0, 1, 1)}
HSV = {  # OpenCV hue is 0-179; red wraps around, so it has two ranges
    "red": [((0, 120, 40), (10, 255, 255)), ((170, 120, 40), (179, 255, 255))],
    "green": [((45, 120, 40), (75, 255, 255))],
    "blue": [((105, 120, 40), (135, 255, 255))],
}
EE, ARM, FINGERS = 11, range(7), (9, 10)           # Panda link/joint indices
DOWN = (1.0, 0.0, 0.0, 0.0)                        # gripper pointing down
REST = [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785]
LOOK = [1.571] + REST[1:]                          # arm swung out of view
LOWER = [-2.89, -1.76, -2.89, -3.07, -2.89, -0.01, -2.89]
UPPER = [2.89, 1.76, 2.89, -0.07, 2.89, 3.75, 2.89]


# ---------- camera maths (pure NumPy) ----------
def view_matrix():
    eye = np.array(CAM_EYE, float)
    f = np.array(CAM_TARGET, float) - eye
    f /= np.linalg.norm(f)
    s = np.cross(f, CAM_UP)
    s /= np.linalg.norm(s)
    u = np.cross(s, f)
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3] = s, u, -f
    m[:3, 3] = -m[:3, :3] @ eye
    return m


def projection_matrix():
    t = 1.0 / math.tan(math.radians(FOV) / 2)
    m = np.zeros((4, 4))
    m[0, 0], m[1, 1] = t / (W / H), t
    m[2, 2] = (FAR + NEAR) / (NEAR - FAR)
    m[2, 3] = 2 * FAR * NEAR / (NEAR - FAR)
    m[3, 2] = -1
    return m


def world_to_pixel(point):
    clip = projection_matrix() @ view_matrix() @ np.append(point, 1.0)
    x, y = clip[:2] / clip[3]
    return (x + 1) * W / 2, (1 - y) * H / 2


def pixel_to_world(u, v, z):
    """Cast a ray through pixel (u, v) and intersect it with height z."""
    ndc = np.array([2 * u / W - 1, 1 - 2 * v / H])
    inv = np.linalg.inv(projection_matrix() @ view_matrix())
    near = inv @ np.array([*ndc, -1, 1])
    far = inv @ np.array([*ndc, 1, 1])
    near, far = near[:3] / near[3], far[:3] / far[3]
    k = (z - near[2]) / (far[2] - near[2])
    return near + k * (far - near)


def detect_cubes(rgb):
    """Return [(colour, x, y)] for cubes inside the workspace."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    found = []
    for colour, ranges in HSV.items():
        mask = sum(cv2.inRange(hsv, np.array(a), np.array(b)) for a, b in ranges)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            m = cv2.moments(c)
            if m["m00"] < 200:
                continue
            x, y, _ = pixel_to_world(m["m10"] / m["m00"], m["m01"] / m["m00"], CUBE)
            (x0, x1), (y0, y1) = WORKSPACE
            if x0 <= x <= x1 and y0 <= y <= y1:
                found.append((colour, float(x), float(y)))
    return found


# ---------- simulation ----------
class Sim:
    def __init__(self, gui=True):
        self.gui = gui
        p.connect(p.GUI if gui else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)
        p.loadURDF("plane.urdf")
        self.robot = p.loadURDF("franka_panda/panda.urdf", useFixedBase=True)
        for j, q in zip(ARM, LOOK):
            p.resetJointState(self.robot, j, q)
        for j in FINGERS:
            p.resetJointState(self.robot, j, 0.04)
            p.changeDynamics(self.robot, j, lateralFriction=2.0)
        # keep the two fingers symmetric
        c = p.createConstraint(self.robot, 9, self.robot, 10, p.JOINT_GEAR,
                               [1, 0, 0], [0, 0, 0], [0, 0, 0])
        p.changeConstraint(c, gearRatio=-1, erp=0.1, maxForce=50)
        for colour, (x, y) in BINS.items():
            r, g, b, _ = RGBA[colour]
            pad = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.06, 0.06, 0.001],
                                      rgbaColor=[r, g, b, 0.5])
            p.createMultiBody(baseVisualShapeIndex=pad, basePosition=[x, y, 0.001])

    def spawn(self, count=6):
        spots = [(x, y) for x in (0.42, 0.52, 0.62) for y in (-0.12, 0.0, 0.12)]
        cubes = []
        for i, (x, y) in enumerate(random.sample(spots, count)):
            colour = list(BINS)[i % 3]
            body = p.loadURDF("cube_small.urdf", [x, y, CUBE / 2])
            p.changeVisualShape(body, -1, rgbaColor=RGBA[colour], textureUniqueId=-1)
            p.changeDynamics(body, -1, lateralFriction=1.5)
            cubes.append((body, colour))
        self.step(120)
        return cubes

    def step(self, n):
        for _ in range(n):
            p.stepSimulation()
            if self.gui:
                time.sleep(1 / 240)

    def capture(self):
        img = p.getCameraImage(W, H, view_matrix().T.flatten().tolist(),
                               projection_matrix().T.flatten().tolist(),
                               renderer=p.ER_TINY_RENDERER)[2]
        return np.reshape(np.array(img, np.uint8), (H, W, 4))[:, :, :3].copy()

    def joints(self, targets, steps):
        for j, q in zip(ARM, targets):
            p.setJointMotorControl2(self.robot, j, p.POSITION_CONTROL, q,
                                    force=87, maxVelocity=1.5)
        self.step(steps)

    def move(self, pos, segments=30):
        """Move the gripper in a straight line to pos."""
        start = np.array(p.getLinkState(self.robot, EE, computeForwardKinematics=True)[4])
        for k in range(1, segments + 1):
            point = start + (np.array(pos) - start) * k / segments
            q = p.calculateInverseKinematics(
                self.robot, EE, point.tolist(), DOWN,
                lowerLimits=LOWER, upperLimits=UPPER,
                jointRanges=[u - l for l, u in zip(LOWER, UPPER)], restPoses=REST,
                maxNumIterations=200, residualThreshold=1e-5)
            self.joints(q[:7], 8)
        self.step(60)

    def gripper(self, width):
        for j in FINGERS:
            p.setJointMotorControl2(self.robot, j, p.POSITION_CONTROL, width / 2, force=40)
        self.step(100)

    def pick_and_place(self, x, y, bx, by, level):
        self.gripper(0.08)
        self.move((x, y, 0.20))
        self.move((x, y, CUBE / 2))
        self.gripper(0.0)
        self.move((x, y, 0.25))
        self.move((bx, by, 0.25))
        self.move((bx, by, CUBE / 2 + level * CUBE + 0.005))
        self.gripper(0.08)
        self.move((bx, by, 0.25))


def main():
    sim = Sim(gui="--headless" not in sys.argv)
    cubes = sim.spawn()
    sim.joints(LOOK, 240)
    frame = sim.capture()
    cv2.imwrite("camera_view.png", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    detections = detect_cubes(frame)
    print(f"Detected {len(detections)} of {len(cubes)} cubes")

    sim.joints(REST, 240)
    stacked = {c: 0 for c in BINS}
    rows = []
    for colour, x, y in detections:
        t0 = time.time()
        sim.pick_and_place(x, y, *BINS[colour], stacked[colour])
        stacked[colour] += 1
        rows.append((colour, round(x, 3), round(y, 3), round(time.time() - t0, 2)))
        print("sorted", colour, rows[-1][1:3])

    ok = 0
    for body, colour in cubes:
        pos = p.getBasePositionAndOrientation(body)[0]
        ok += math.dist(pos[:2], BINS[colour]) < 0.06
    print(f"Success: {ok}/{len(cubes)} ({100 * ok / len(cubes):.0f}%)")

    with open("results.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["colour", "x", "y", "wall_seconds"])
        out.writerows(rows)

    while sim.gui and p.isConnected():
        sim.step(1)


if __name__ == "__main__":
    main()
