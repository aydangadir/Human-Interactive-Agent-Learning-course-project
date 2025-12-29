import numpy as np
import gym
import panda_gym
import cv2  # Import OpenCV for video recording
from time import sleep
import os
import sys

CURRENT_DIR = os.getcwd()
PARENT_DIR = os.path.dirname(CURRENT_DIR)
sys.path.append(PARENT_DIR + '/envs/')
from task_envs import PnPNewRobotEnv

from env_wrappers import ActionNormalizer, ResetWrapper, TimeLimitWrapper
from load_demos import prepare_demo_pool

# Video settings
VIDEO_FILENAME = "panda_gym_demo.mp4"
FRAME_WIDTH = 720  # Adjust as per the rendering resolution
FRAME_HEIGHT = 480
FPS = 30  # Frames per second

# Initialize video writer
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(VIDEO_FILENAME, fourcc, FPS, (FRAME_WIDTH, FRAME_HEIGHT))

env = PnPNewRobotEnv(render=True)
env = ActionNormalizer(env)
env = ResetWrapper(env=env)
env = TimeLimitWrapper(env=env, max_steps=150)

demo_path = PARENT_DIR + '/demo_data/PickAndPlace/'
demos = prepare_demo_pool(demo_path)

for i, demo in enumerate(demos):
    state_traj = demo['state_trajectory']
    action_traj = demo['action_trajectory']

    step = 0
    done = False

    env.reset(whether_random=False, object_pos=state_traj[step][7:10])

    # Create a unique video file per trajectory
    video_filename = f"panda_gym_demo_{i}.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(video_filename, fourcc, FPS, (FRAME_WIDTH, FRAME_HEIGHT))

    while not done:
        action = action_traj[step]
        obs, reward, done, info = env.step(action)

        # Capture frame
        frame = env.render(mode="rgb_array")  

        if frame is None:
            print(f"Warning: No frame captured for trajectory {i}. Skipping...")
            continue

        print(f"Frame shape before processing (trajectory {i}): {np.array(frame).shape}")  # Debugging

        # # Ensure frame shape is correct (RGBA → RGB)
        # frame = np.array(frame).reshape((FRAME_HEIGHT, FRAME_WIDTH, 4))  # Ensure correct shape
        # frame = (frame * 255).astype(np.uint8)  # Convert from float64 [0,1] to uint8 [0,255]
        # frame = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGRA)  # Convert RGBA → BGRA (OpenCV order)
        # out.write(frame)  # Write frame to video file
        
        frame = np.array(frame).reshape((FRAME_HEIGHT, FRAME_WIDTH, 4))  # Ensure it's (H, W, 4)
        frame = (frame).astype(np.uint8)  # Convert from float64 [0,1] to uint8 [0,255]

        # # Convert RGB to BGR for OpenCV
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  
        out.write(frame)  # Write frame to video file

        
        sleep(1 / FPS)  # Control speed
        step += 1
        if step >= state_traj.shape[0] - 1:
            step = state_traj.shape[0] - 1

    out.release()  # Save the video file for this trajectory
    print(f"Video saved as {video_filename}")
    print(f"[Demo {i + 1}]: Success: {info['is_success']}")
    break

print("All videos saved!")
