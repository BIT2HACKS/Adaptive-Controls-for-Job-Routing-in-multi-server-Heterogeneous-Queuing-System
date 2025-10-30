import numpy as np
import warnings
warnings.filterwarnings("ignore")

def state_value_fn(
        state: str, 
        state_space: list[str],
        action_space: list[str],
        action_probability: np.ndarray, 
        reward: np.ndarray, 
        state_transition_probability: np.ndarray,
        previous_state_values: np.ndarray, 
        discount_rate: float
):
    avg_immediate_reward = 0
    avg_future_reward = 0

    state_index = state_space.index(state)
    for action in action_space:
        action_index = action_space.index(action)
        avg_immediate_reward += action_probability[state_index][action_index] * reward[state_index][action_index]
        for next_state in state_space:
            next_state_index = state_space.index(next_state)
            avg_future_reward += discount_rate * action_probability[state_index][action_index] * state_transition_probability[action_index][state_index][next_state_index] * previous_state_values[next_state_index]

    return avg_immediate_reward + avg_future_reward

def state_action_value_fn(
        state: str, 
        action: str,
        state_space: list[str],
        action_space: list[str],
        action_probability: np.ndarray, 
        reward: np.ndarray, 
        state_transition_probability: np.ndarray,
        previous_state_values: np.ndarray, 
        discount_rate: float
):
    immediate_reward = 0
    future_reward = 0

    state_index = state_space.index(state)
    action_index = action_space.index(action)


    immediate_reward = reward[state_index][action_index]
    for next_state in state_space:
        next_state_index = state_space.index(next_state)
        future_reward += discount_rate * state_transition_probability[action_index][state_index][next_state_index] * previous_state_values[next_state_index]

    return immediate_reward + future_reward

    
def valueiteration_pi(
       state_space: list[str],
        action_space: list[str],
        discount_rate: float,
        tolerance: float,
        action_probability: np.ndarray, 
        reward: np.ndarray, 
        state_transition_probability: np.ndarray
):
    previous_state_values = np.ones(len(state_space))+1
    new_state_values = np.ones(len(state_space))*0.1
    k = 0
    errors = []
    while np.max(np.abs(new_state_values - previous_state_values)/previous_state_values) > tolerance:
        errors.append(np.max(np.abs(new_state_values - previous_state_values)/previous_state_values))
        previous_state_values = new_state_values.copy()
        temp_action_probability = []
        for state in state_space:
            state_index = state_space.index(state)
            new_state_values[state_index] = state_value_fn(
                state, 
                state_space, 
                action_space, 
                action_probability, 
                reward, 
                state_transition_probability,
                previous_state_values, 
                discount_rate
            )
            temp_action_probability_row = []
            for action in action_space:
                q_value = state_action_value_fn(
                    state, 
                    action,
                    state_space, 
                    action_space, 
                    action_probability, 
                    reward, 
                    state_transition_probability,
                    previous_state_values, 
                    discount_rate
                )
                temp_action_probability_row.append(q_value)
            temp_action_probability.append(temp_action_probability_row)
        for temp_action_probability_row in temp_action_probability:
            max_policy_index = np.argmax(temp_action_probability_row)
            state_index = temp_action_probability.index(temp_action_probability_row)
            action_probability[state_index] = np.zeros(len(action_space))
            action_probability[state_index][max_policy_index] = 1.0
        print("--------------------------------")
        print(f"Iteration: {k+1}")
        print("--------------------------------------------------")
        print(f"Updated State Values: {new_state_values}")
        print("--------------------------------------------------")
        print("previous_state_values:")
        print(previous_state_values)
        print("--------------------------------------------------")
        print("Updated Policy:")
        print(action_probability)
        k += 1
    return new_state_values, action_probability, errors




