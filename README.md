# Preference-Based Reward Learning for Robot Manipulation

This project implements reward function recovery via preference-based learning for a robot food-serving task. A human teacher provides preferences between trajectory pairs, and the system learns a reward function that aligns with those preferences.

## Problem Overview

In many robotics tasks, designing a reward function that captures desired behavior is challenging. Preference-based learning offers an alternative: instead of hand-crafting rewards, we learn them from human feedback. Given pairs of robot trajectories, a human indicates which they prefer, and the system infers a reward function consistent with these preferences.

**Task Environment:** A Panda robot arm must pick up a banana from a preparation area and place it on a plate. The environment is built on [panda-gym](https://github.com/qgallouedec/panda-gym/tree/v2.0.2).

<img src="./doc/env_screenshot.png" alt="Task Environment" width="60%">

## Solution Approach

The implementation uses the [APReL](https://github.com/Stanford-ILIAD/APReL) library for preference-based learning.

### Key Components

**1. Feature Function (`alg/pref_learn.py:feature_func`)**

Extracts an 8-dimensional feature vector from each trajectory:
- Average end-effector to banana distance (before pickup)
- Average banana to goal distance (after pickup)
- Smoothness of object movement (variance)
- Step when banana was picked up
- Distance improvement (initial - final banana-to-goal distance)
- Average banana velocity after pickup
- Whether banana was picked up (binary)
- Final distance between banana and goal

**2. Trajectory Generation (`alg/pref_learn.py:generate_and_save_adaptive_trajectories`)**

Generates trajectories with varying quality by blending random actions with expert demonstrations. Early trajectories are more random, later ones are more expert-like.

**3. Preference Learning**

- Creates video pairs of trajectories for human comparison
- Human provides preferences via keyboard input
- Uses a softmax user model to update belief over reward weights
- Saves learned weights to `preference_weights.csv`

## Installation

1. Create and activate a conda environment:
   ```bash
   conda create --name hial_project_env python=3.8
   conda activate hial_project_env
   ```

2. Install dependencies:
   ```bash
   pip install panda-gym==2.0.2
   pip install gym==0.25.2
   pip install opencv-python
   ```

3. Install APReL following instructions at [APReL GitHub](https://github.com/Stanford-ILIAD/APReL).

   For ffmpeg issues on macOS:
   ```bash
   conda install -c conda-forge ffmpeg=4.2.2
   ```

4. Install remaining dependencies:
   ```bash
   pip install -r alg/requirements.txt
   ```

## Usage

### Running Preference Learning

```bash
cd alg
python pref_learn.py
```

This will:
1. Load 20 expert demonstrations from `demo_data/PickAndPlace/`
2. Generate 10 adaptive trajectories (random to expert-like)
3. Create video clips for all trajectories
4. Present 10 trajectory pairs for human preference feedback
5. Save learned reward weights to `preference_weights.csv`

### Providing Preferences

When prompted, watch the video pairs and indicate your preference using the keyboard. The system will update its belief about the reward function after each response.

### Output Files

- `alg/preference_weights.csv` - Learned reward feature weights


## Project Structure

```
.
├── alg/
│   ├── pref_learn.py       # Main preference utilities
│   ├── env_wrappers.py     # Environment wrappers
│   ├── load_demos.py       # Demo loading utilities
│   └── logx.py             # Logging utilities
├── demo_data/
│   └── PickAndPlace/       # 20 expert demonstrations
├── utils/
│   ├── env_wrappers.py     # Environment wrappers
│   ├── load_demos.py       # Demo loading utilities
│   └── test_env.py         # Environment testing script
└── doc/
    └── env_screenshot.png
```

## References

- [APReL: Active Preference-based Reward Learning](https://github.com/Stanford-ILIAD/APReL)
- [panda-gym](https://github.com/qgallouedec/panda-gym/tree/v2.0.2)