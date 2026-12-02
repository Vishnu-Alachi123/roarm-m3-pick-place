# RoArm-M3 Autonomous Pick-and-Place

Reinforcement-learning pipeline for the **Waveshare RoArm-M3** 5-DOF desktop robot arm.
Trains a pick-and-place policy in MuJoCo simulation using SAC+HER, then deploys it to the real arm.

---

## Project Status

| Area | Status |
|------|--------|
| MuJoCo simulation environment | ✅ Complete |
| SAC+HER training (reach / lift / pick) | ✅ Trained models saved |
| Simulation demo — policy viewer | ✅ Runnable |
| Simulation demo — interactive follow mode | ✅ Runnable |
| Custom TPU gripper attachment (STLs) | ✅ Ready to print |
| Run trained policy on real arm | 🔧 Code ready — needs gripper printed + arm calibration |
| Intel RealSense depth-camera integration | 🔲 Not started (Phase 2) |
| CV pipeline (YOLO + depth → XYZ) | 🔲 Stub exists (`cv_detector.py`) |

---

## Repository Layout

```
roarm_docker/
├── demo.sh                     ← one-command demo launcher (start here)
├── docker-compose.yml          ← ROS 2 container for real arm
├── bridge-arm-serial.sh        ← bridges Mac USB serial into Docker
│
├── simulation/
│   ├── pick_env.py             ← Gymnasium environment (source of truth for obs/reward)
│   ├── train_sac_her.py        ← SAC+HER training script
│   ├── play_policy.py          ← run / visualise a saved policy
│   ├── roarm_m3_pick.xml       ← MuJoCo scene used during training
│   ├── roarm_m3_scene.xml      ← MuJoCo scene used for demos
│   ├── roarm_m3.urdf           ← robot URDF description
│   ├── meshes/                 ← link STL mesh files
│   ├── models/                 ← trained policy checkpoints (.zip)
│   │   ├── reach_best/best_model.zip
│   │   ├── pick_best/best_model.zip
│   │   └── lift_best/best_model.zip
│   ├── roarm_gripper_attachment.py  ← CadQuery gripper CAD → STL
│   ├── roarm_claw_tpu.stl      ← flexible claw (print in TPU 95A)
│   ├── roarm_fixed_pad_pla.stl ← rigid pad (print in PLA)
│   └── roarm_gripper_assembly.stl   ← assembly preview
│
└── workspace/
    ├── run_policy_on_arm.py    ← deploy trained policy to real arm
    ├── arm_controller.py       ← ROS 2 node: move_to / set_gripper
    ├── arm_calibration.py      ← interactive calibration tool
    ├── roarm_kinematics.py     ← forward / inverse kinematics
    ├── cv_detector.py          ← YOLOv8 + pixel→XYZ (stub, Phase 2)
    ├── demo_move_to_xyz.py     ← minimal XYZ movement test
    └── arm_live_control.py     ← live keyboard/joystick control
```

---

## Part 1 — Simulation (no hardware needed)

### Prerequisites

- Python 3.9+
- macOS: use `mjpython` (bundled with the mujoco pip package) instead of `python3`
- Linux: use `python3`

### Install

```bash
# Clone the repo
git clone https://github.com/Vishnu-Alachi123/roarm-m3-pick-place.git
cd roarm-m3-pick-place

# Create a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install simulation dependencies
pip install "stable-baselines3[extra]" gymnasium
pip install mujoco>=3.11.0
```

> **macOS only:** `mjpython` is installed alongside the `mujoco` package.
> Run `which mjpython` to confirm it is on your PATH after the install.

### Run the demos

All demos launch from the **repo root** with `demo.sh`.

```bash
# Watch the trained pick policy (5 automatic episodes)
./demo.sh sim

# Interactive: drag the green sphere in the viewer — the arm chases it
./demo.sh follow
```

**How to interact in the MuJoCo viewer:**
- Double-click the green sphere to select it
- Hold **Ctrl + right-drag** to move it anywhere in the workspace
- The arm tracks it in real time
- Press **Escape** or close the window to exit

### Train a policy yourself

```bash
cd simulation

# Reach task (~5 min on CPU — good first run)
python train_sac_her.py --task reach --steps 60000

# Pick task (~30–60 min)
python train_sac_her.py --task pick --steps 200000 --envs 4

# Monitor with TensorBoard
tensorboard --logdir runs/
```

Checkpoints are saved every 5,000 steps to `simulation/models/<task>_best/`.

---

## Part 2 — Physical Arm Setup

Complete these steps **in order** before running any hardware demo.

### Step 1 · Print the gripper

The arm ships with V-jaw fingers but no soft contact surfaces. Print and clip on the custom attachment:

| Part | File | Material | Slicer settings |
|------|------|----------|-----------------|
| Flexible claw (moving jaw) | `simulation/roarm_claw_tpu.stl` | TPU 95A | 0% infill · 2–3 walls · print upright |
| Rigid pad (fixed jaw) | `simulation/roarm_fixed_pad_pla.stl` | PLA | 20% infill · standard |

Bond a thin rubber or silicone sheet to the flat face of the PLA pad for grip.

To regenerate STLs after measuring your real finger dimensions with calipers:

```bash
# Edit FINGER_W and FINGER_D in roarm_gripper_attachment.py, then:
python simulation/roarm_gripper_attachment.py
```

### Step 2 · Install Docker

Install [Docker Desktop for Mac](https://www.docker.com/products/docker-desktop/) and start it.
The container bundles ROS 2 Humble and all the robot middleware — you do not need to install ROS locally.

### Step 3 · Build and start the ROS 2 container

```bash
# From the repo root:
docker-compose up -d --build
```

The first build takes 5–10 minutes. Subsequent starts are instant.

Verify the container is running:

```bash
docker ps | grep roarm
```

### Step 4 · Connect the arm and bridge the serial port

Plug the arm into your Mac via USB, then:

```bash
# Install socat if not already installed
brew install socat

# Run from the repo root (keep this terminal open while using the arm)
./bridge-arm-serial.sh
```

You should see: `Bridging /dev/tty.usbserial-XXXX -> TCP port 9001`

If the arm is not found, check the USB connection:

```bash
ls /dev/tty.usbserial* /dev/cu.usbserial* 2>/dev/null
```

The bridge must stay running in a separate terminal for the entire session.

### Step 5 · Verify the ROS connection

```bash
docker exec roarm_dev ros2 topic list | grep joint
```

You should see joint-related topics. If not, check that the bridge script is running and the container started successfully.

### Step 6 · Calibrate the workspace (first time only)

This maps simulation coordinates (metres) to real joint angles.

```bash
python workspace/arm_calibration.py
```

An interactive menu appears. Use it to jog the arm in X/Y/Z, verify the distances with a ruler, and tune the step sizes. The calibration is saved to `workspace/calibration.json` (this file is git-ignored — it is machine-specific).

**Calibration menu commands:**

| Command | Action |
|---------|--------|
| `xf` / `xb` | Move forward / back (X axis) |
| `yl` / `yr` | Move left / right (Y axis) |
| `zu` / `zd` | Move up / down (Z axis) |
| `go` / `gc` | Open / close gripper |
| `pos` | Query current arm position |
| `home` | Return to home position |
| `q` | Quit |

### Step 7 · Run the hardware demos

```bash
# Simplest test — arm reaches to a fixed XYZ point, no cube needed
./demo.sh reach

# Full pick — arm picks a cube at ~25 cm in front and moves it to a goal
./demo.sh arm
```

Both scripts ask for **two confirmations** before the arm moves. Always clear the workspace first.

For the pick task, place a cube at approximately 25 cm in front of the arm, centred on the Y axis.

---

## Demo Reference

| Command | Mode | Hardware? | What it does |
|---------|------|-----------|--------------|
| `./demo.sh sim` | Simulation | No | Runs trained pick policy for 5 episodes |
| `./demo.sh follow` | Simulation | No | Interactive: drag goal sphere, arm follows |
| `./demo.sh reach` | Real arm | Yes | Moves arm to a fixed XYZ point |
| `./demo.sh arm` | Real arm | Yes | Runs pick policy on the physical arm |

---

## Architecture — How Sim-to-Real Works

```
Training (simulation)                 Deployment (real arm)
─────────────────────────────────     ──────────────────────────────────────
pick_env.py                           run_policy_on_arm.py
  build_observation()  ◄──────────────  same function, same layout
    ee_pos  (3)                           ee_pos:  from FK (commanded angles)
    ee_vel  (3)                           ee_vel:  derived from FK calls
    gripper (1)                           gripper: commanded value
    obj_pos (3)                           obj_pos: StateEstimator (estimated)
    obj_vel (3)                           obj_vel: StateEstimator (estimated)
    goal    (3)                           goal:    --goal x y z argument
  ▼
train_sac_her.py
  SAC + HER  →  models/<task>_best/best_model.zip  →  arm_controller.py
                                                         ROS 2 → USB serial → arm
```

**Key invariant:** `build_observation()` in `pick_env.py` is the shared contract between training
and deployment. If you change the observation layout you must update `StateEstimator` in
`run_policy_on_arm.py` and **retrain the policy**.

---

## How the RL Training Works

The policy is trained with **SAC** (Soft Actor-Critic) + **HER** (Hindsight Experience Replay).

- **SAC** is an off-policy RL algorithm that maximises reward while keeping the policy exploratory (entropy bonus). It trains efficiently from a replay buffer.
- **Sparse reward:** −1 every step, 0 when the goal is reached within 2 cm. This is hard to learn from naively since the arm rarely succeeds by accident.
- **HER** solves this by replaying failed episodes with a different goal: wherever the arm actually ended up. Every failed episode becomes useful training signal. This is why the pick task can train in under an hour on CPU.

Three tasks, increasing difficulty:

| Task | What the policy must do | Approx. train time (CPU) |
|------|------------------------|--------------------------|
| `reach` | Move gripper tip to a random XYZ goal | ~5 min |
| `lift` | Grasp cube and raise it off the table | ~20 min |
| `pick` | Grasp cube and move it to a random 3D goal | ~45 min |

---

## Next Steps

### Immediate
- [ ] Print gripper (TPU 95A + PLA, STLs in `simulation/`)
- [ ] Run `./demo.sh reach` to verify hardware setup
- [ ] Run `./demo.sh arm` once reach is confirmed

### Phase 2 — Depth Camera
- [ ] Mount Intel RealSense D435 (end-effector or fixed overhead — TBD)
- [ ] Extend `workspace/cv_detector.py` to use depth frames for real XYZ
- [ ] Wire `cv_detector.py` output → `run_policy_on_arm.py` goal input (replaces `StateEstimator`)

### Phase 3 — Closed-Loop
- [ ] Feed real object position into every observation step
- [ ] Retrain with domain randomisation + real-arm rollout data

---

## Tech Stack

| Component | Library / Tool |
|-----------|----------------|
| Physics simulation | [MuJoCo](https://github.com/google-deepmind/mujoco) ≥ 3.x |
| RL training | [Stable-Baselines3](https://stable-baselines3.readthedocs.io/) ≥ 2.x (SAC + HER) |
| Object detection | [YOLOv8](https://docs.ultralytics.com/) ≥ 8.x (Phase 2) |
| Robot middleware | ROS 2 Humble (Dockerised) |
| Gripper CAD | [CadQuery](https://cadquery.readthedocs.io/) ≥ 2.x |
| Arm communication | USB serial via ROS 2 services |
| Depth camera | [Intel RealSense SDK](https://github.com/IntelRealSense/librealsense) (Phase 2) |

---

## Useful Links

| Resource | Link |
|----------|------|
| RoArm-M3 product page | https://www.waveshare.com/roarm-m3.htm |
| RoArm-M3 official GitHub | https://github.com/waveshare/RoArm-M3 |
| RoArm-M3 wiki / docs | https://www.waveshare.com/wiki/RoArm-M3 |
| MuJoCo docs | https://mujoco.readthedocs.io/ |
| Stable-Baselines3 docs | https://stable-baselines3.readthedocs.io/ |
| CadQuery docs | https://cadquery.readthedocs.io/ |
| YOLOv8 docs | https://docs.ultralytics.com/ |
