import numpy as np
import os
import sys
import cv2  # Import OpenCV for video recording
import time
import aprel
import random

# Import the environment and wrappers
CURRENT_DIR = os.getcwd()
PARENT_DIR = os.path.dirname(CURRENT_DIR)
sys.path.append(PARENT_DIR + '/envs/')
sys.path.append(PARENT_DIR + '/utils/')

from task_envs import PnPNewRobotEnv
from env_wrappers import ActionNormalizer, ResetWrapper, TimeLimitWrapper
from load_demos import prepare_demo_pool

FOLDER_NAME = "videos"
FRAME_WIDTH = 720 
FRAME_HEIGHT = 480
FPS = 30  # Frames per second

from aprel.basics import Environment, Trajectory, TrajectorySet

FOLDER_NAME = "aprel_trajectories"
def generate_and_save_adaptive_trajectories(env,
                                            expert_trajectories,
                                            num_trajectories,
                                            save_path = "random_trajectories",
                                            max_steps = 150,
                                            seed = None) -> list:
    """
    Generates trajectories that gradually become similar to expert trajectories and saves them to CSV files.
    
    - First trajectory is completely random.
    - Each subsequent trajectory blends more with expert data.
    - Last trajectories are close to expert behavior.

    Args:
        env (Environment): The environment for trajectory generation.
        expert_trajectories (list): List of expert trajectory dictionaries.
        num_trajectories (int): Number of total trajectories to generate.
        save_path (str): Directory to save the generated trajectories.
        max_steps (int): Maximum number of steps per trajectory.
        seed (int, optional): Random seed for reproducibility.

    Returns:
        List of generated trajectories.
    """
    # check if the folder exists
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    np.random.seed(seed)
    env.action_space.seed(seed)

    # Storage lists for saving trajectory data
    state_traj_list = []
    action_traj_list = []
    next_state_traj_list = []
    reward_traj_list = []
    done_traj_list = []

    for traj_idx in range(num_trajectories):
        obs = env.reset()
        if isinstance(obs, dict):
            obs = np.concatenate([np.ravel(v) for v in obs.values()])

        done = False
        step = 0
        trajectory = []

        # Change Factor: Higher at first (more randomness), decreases with each trajectory
        randomness_factor = 1.0 - (traj_idx / (num_trajectories - 1))

        print(f"Generating trajectory {traj_idx + 1}/{num_trajectories} - Randomness Factor: {randomness_factor:.2f}")

        num_state_features = len(obs) 
        num_action_features = env.action_space.shape[0]  

        # Insert separator (inf-inf-inf...) at the beginning
        state_traj_list.append(np.full((1, num_state_features), np.inf, dtype=np.float32))
        action_traj_list.append(np.full((1, num_action_features), np.inf, dtype=np.float32))
        next_state_traj_list.append(np.full((1, num_state_features), np.inf, dtype=np.float32))
        reward_traj_list.append(np.full((1, 1), np.inf, dtype=np.float32))
        done_traj_list.append(np.full((1, 1), np.inf, dtype=np.float32))

        while not done and step < max_steps:
            if randomness_factor > 0.7:
                # Fully Random
                action = env.action_space.sample()
            elif randomness_factor > 0.3:
                # Mixing the Random and Expert
                expert_traj = expert_trajectories[np.random.randint(len(expert_trajectories))]['trajectory']
                expert_action = expert_traj[min(step, len(expert_traj) - 1)][1]
                action = randomness_factor * env.action_space.sample() + (1 - randomness_factor) * expert_action
            else:
                # Expert-Like trajectories
                expert_traj = expert_trajectories[np.random.randint(len(expert_trajectories))]['trajectory']
                action = expert_traj[min(step, len(expert_traj) - 1)][1]

            next_obs, reward, done, _ = env.step(action)
            if isinstance(next_obs, dict):
                next_obs = np.concatenate([np.ravel(v) for v in next_obs.values()])

            state_traj_list.append(np.array(obs, dtype=np.float32))
            action_traj_list.append(np.array(action, dtype=np.float32))
            next_state_traj_list.append(np.array(next_obs, dtype=np.float32))
            reward_traj_list.append([float(reward)]) 
            done_traj_list.append([int(done)])

            trajectory.append((obs, action))
            obs = next_obs
            step += 1

    state_traj = np.vstack(state_traj_list)
    action_traj = np.vstack(action_traj_list)
    next_state_traj = np.vstack(next_state_traj_list)
    reward_traj = np.vstack(reward_traj_list)
    done_traj = np.vstack(done_traj_list)

    # file paths
    state_traj_path = os.path.join(save_path, "state_traj.csv")
    action_traj_path = os.path.join(save_path, "action_traj.csv")
    next_state_traj_path = os.path.join(save_path, "next_state_traj.csv")
    reward_traj_path = os.path.join(save_path, "reward_traj.csv")
    done_traj_path = os.path.join(save_path, "done_traj.csv")

    # Save data to CSV files
    np.savetxt(state_traj_path, state_traj, delimiter=" ")
    np.savetxt(action_traj_path, action_traj, delimiter=" ")
    np.savetxt(next_state_traj_path, next_state_traj, delimiter=" ")
    np.savetxt(reward_traj_path, reward_traj, delimiter=" ")
    np.savetxt(done_traj_path, done_traj, delimiter=" ")

    print(f"Adaptively generated trajectories saved in {save_path}")

    return [{"trajectory": traj} for traj in state_traj_list] 


def create_video(env, demo, name=None):
    """ 
    Creates a video from a given demonstration.
    
    Args:
        - env (gym.Env): Environment object.
        - demo (dict): Dictionary containing the demonstration data.
        - name (str): Name for the video file.
        
    Returns:
        - video_filename (str): Path to the saved video file.
    """
    
    # check if the folder exists
    if not os.path.exists(FOLDER_NAME):
        os.makedirs(FOLDER_NAME)
    
    # naming the videos
    if name is None:
        name = str(time.time())
    
    # if video exists, return the path
    if os.path.exists(f"{FOLDER_NAME}/{name}.mp4"):
        print(f"Video already exists as {FOLDER_NAME}/{name}.mp4")
        return f"{FOLDER_NAME}/{name}.mp4"
    
    state_traj = demo['state_trajectory']
    action_traj = demo['action_trajectory']

    step = 0
    done = False

    env.reset(whether_random=False, object_pos=state_traj[step][7:10])

    # Create a unique video file per trajectory
    video_filename = f"{FOLDER_NAME}/{name}.mp4"
    
    # Initialize video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(video_filename, fourcc, FPS, (FRAME_WIDTH, FRAME_HEIGHT))

    while not done:
        action = action_traj[step]
        obs, reward, done, info = env.step(action)

        # Capture frame
        frame = env.render(mode="rgb_array")  

        if frame is None:
            continue

        frame = np.array(frame).reshape((FRAME_HEIGHT, FRAME_WIDTH, 4))  # ensuring it's (H, W, 4)
        frame = (frame).astype(np.uint8)  

        # Convert RGBA to RGB
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        out.write(frame)  # Write frame to video file
        
        time.sleep(1 / FPS)  # Control speed
        step += 1
        if step >= state_traj.shape[0] - 1:
            step = state_traj.shape[0] - 1

    out.release()  # Save the video file for this trajectory
    print(f"Video saved as {video_filename}")
    return video_filename

def feature_func(trajectory):
    """
    Extracts a feature vector from a trajectory considering two parts of the trajectory:
    - End-effector (EE) approaching banana
    - Banana being moved to goal

    Features:
        - Initial average EE-to-banana distance until banana is taken
        - Average banana-to-goal distance (after pick-up)
        - Smoothness of object movement
        - Step when banana was taken
        - Average change in banana-to-goal distance after banana is taken
        - Average banana velocity (after pick-up)
        - Whether banana was taken
        - Final distance between banana and the goal
    """
    ee_to_obj_dists = []
    obj_to_goal_dists = []
    velocities = []

    banana_initial_pos = trajectory[0][0][7:10]
    goal_pos = trajectory[0][0][-3:]

    obj_taken = False
    take_step = -1000
    prev_pos = None
    smoothness = []

    for t, (state, action) in enumerate(trajectory):
        ee_pos = state[0:3]
        obj_pos = state[7:10]
        obj_vel = state[13:16]

        # EE-to-banana 
        ee_dist = np.linalg.norm(ee_pos - obj_pos)
        ee_to_obj_dists.append(ee_dist)

        # Banana-to-goal distance
        obj_goal_dist = np.linalg.norm(obj_pos - goal_pos)

        # Check if banana has been taken (moved significantly from initial position)
        if not obj_taken and np.linalg.norm(obj_pos - banana_initial_pos) > 0.01:
            obj_taken = True
            take_step = t  # Save step when banana was picked up

        if obj_taken:
            obj_to_goal_dists.append(obj_goal_dist)
            velocities.append(np.linalg.norm(obj_vel))
            
        if prev_pos is not None:
            smoothness.append(np.linalg.norm(obj_pos - prev_pos))
        prev_pos = obj_pos

    # Average EE-to-banana distance until banana is taken
    avg_dist_ee_to_obj_until_taken = np.mean(ee_to_obj_dists[:take_step] if take_step > 0 else len(ee_to_obj_dists))

    # Average banana-to-goal distance after pick-up
    avg_obj_to_goal_after_pick = np.mean(obj_to_goal_dists) if obj_to_goal_dists else 1000

    # Banana-to-goal improvement (start - end)
    if obj_to_goal_dists:
        dist_improvement = obj_to_goal_dists[0] - obj_to_goal_dists[-1]
    else:
        dist_improvement = 0.0

    # Average object velocity (after pick-up)
    avg_velocity = np.mean(velocities) if velocities else 0.0

    taken_flag = float(obj_taken)

    # Final distance of banana to the goal
    final_state = trajectory[-1][0]
    final_obj_pos = final_state[7:10]
    final_goal_pos = final_state[-3:]
    final_dist = np.linalg.norm(final_obj_pos - final_goal_pos)

    features = np.array([
        avg_dist_ee_to_obj_until_taken,
        avg_obj_to_goal_after_pick,
        np.var(smoothness) if smoothness else 0,
        take_step,
        dist_improvement,
        avg_velocity,
        taken_flag,
        final_dist
    ])

    # Normalise
    mean_vec = np.array([0.25, 0.25, 2.5e-5, 60, 0.25, 0.1, 0.5, 0.2])
    std_vec  = np.array([0.02, 0.05, 1e-5, 30, 0.2, 0.05, 0.5, 0.15])

    normalised_features = (features - mean_vec) / std_vec

    return normalised_features

def prepare_demo_pool_aprel(env, demo_path, expert=False):
    """
    Loads expert demonstrations and converts them into APReL-compatible trajectories.
    
    Args:
        - env (gym.Env): Environment object.
        - demo_path (str): Path to the directory containing expert demonstrations.
        - expert (bool): Whether the demonstrations are expert or random.
    
    Returns:
        - aprel_trajectories (list): List of APReL-compatible trajectories.
    """
    
    demos = prepare_demo_pool(demo_path)  # Load expert demonstrations
    aprel_trajectories = []
    
    if expert:
        video_name = 'expert_demo'
    else:
        print("Random Demonstrations")
        video_name = 'random_demo'

    # enumerating through the demonstrations
    for i, demo in enumerate(demos):
        # Create APReL-compatible trajectory (only state-action pairs)
        traj = list(zip(
            demo['state_trajectory'], 
            demo['action_trajectory']
        ))
        
        if not expert:
            print(demo)
        file_path = create_video(env, demo, name=f"{video_name}_{i}")  # Create a video for the demonstration

        print(file_path)
        # Convert to APReL's `Trajectory` object
        aprel_trajectories.append({
            'trajectory': traj,
            'file_path': file_path
        })

    return aprel_trajectories

def main():
    # Initialize environment
    env = PnPNewRobotEnv(render=False)
    env = ActionNormalizer(env)
    env = ResetWrapper(env=env)
    env = TimeLimitWrapper(env=env, max_steps=150)

    # Load expert demonstrations
    demo_path = PARENT_DIR + '/demo_data/PickAndPlace/'
    expert_trajectories = prepare_demo_pool_aprel(env, demo_path, expert=True)

    # Generate random trajectories
    num_random_trajectories = 10
    random_traj_path = 'random_trajectories/'
    generate_and_save_adaptive_trajectories(env, expert_trajectories, num_random_trajectories, random_traj_path)
    random_trajectories = prepare_demo_pool_aprel(env, random_traj_path)

    all_trajectories = []
    num_pairs = 10
    
    # Prepare the pairs of trajectories
    for i in range(num_pairs):
        # generate a random number between 0 and 1 
        random_number = random.random()
        # random_number = 0
        if random_number > 0.5:
            all_trajectories.append(random_trajectories[i])  # The corresponsing random trajectory
            all_trajectories.append(random.choice(expert_trajectories))  # Randomly chosen expert trajectory
        else:
            all_trajectories.append(random.choice(expert_trajectories))  # Randomly chosen expert trajectory
            all_trajectories.append(random_trajectories[i])  # # The corresponsing random trajectory

    # Convert them to APReL's format
    aprel_env = aprel.Environment(env, feature_func)
    trajectory_set = aprel.TrajectorySet([aprel.Trajectory(aprel_env, traj["trajectory"], traj["file_path"]) for traj in all_trajectories])

    features_dim = len(trajectory_set[0].features)

    # Set up preference-based user model
    true_user = aprel.HumanUser(delay=0.5)
    params = {'weights': aprel.util_funs.get_random_normalized_vector(features_dim)}
    user_model = aprel.SoftmaxUser(params)
    belief = aprel.SamplingBasedBelief(user_model, [], params)

    print("Initial Estimated User Parameters:", belief.mean)

    # Ordered Preference Queries
    ordered_queries = []
    for i in range(0, len(all_trajectories) - 1, 2):
        q = aprel.PreferenceQuery([trajectory_set[i], trajectory_set[i + 1]])
        ordered_queries.append(q)
        print(f"Features, pair {i}")
        print(trajectory_set[i].features)
        print(trajectory_set[i + 1].features)

    # Query Loop with Manual Order
    for iteration in range(len(ordered_queries)):
        query = ordered_queries[iteration]
        response = true_user.respond(query)
        belief.update(aprel.Preference(query, response))
        print(f"Iteration {iteration + 1}/{len(ordered_queries)}")
        print("Updated Estimated Parameters:", belief.mean)

    # Save learned preference weights
    np.savetxt("preference_weights.csv", belief.mean["weights"], delimiter=" ")
    
if __name__ == "__main__":
    main() 