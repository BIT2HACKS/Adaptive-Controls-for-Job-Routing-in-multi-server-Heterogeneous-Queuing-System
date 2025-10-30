import numpy as np
from itertools import product

def generating_state_space(max_queue: int, num_servers: int):
    """
    Generate all possible states for a queueing system.
    Each state = [queue_length, s1, s2, ..., sN],
    where si ∈ {0,1} indicates if server i is busy.
    """
    queue_lengths = np.arange(0, max_queue + 1)
    server_combinations = list(product([0, 1], repeat=num_servers))

    states = []
    for q in queue_lengths:
        for combo in server_combinations:
            states.append([q] + list(combo))

    return np.array(states)

def generating_action_space(num_servers: int):
    """
    Generate all possible actions for a queueing system.
    Each action = [a1, a2, ..., aN],
    where ai ∈ {0,1} indicates if server i is selected to serve the next job.
    """
    action_combinations = range(0, num_servers + 1)
    return np.array(action_combinations)

def generating_cost_matrix(state_space, action_space):
    """
    Generate cost matrix C for given state and action spaces.
    Each state = (L, B1, B2),
    where L = number of jobs in the queue,
    B1 = busy status of server 1 (0 or 1),
    B2 = busy status of server 2 (0 or 1).
    Cost is defined as: cost = L + B1 + B2
    """
    c = np.zeros((len(state_space), len(action_space)))
    for i, state in enumerate(state_space):
        # print(state)
        state = tuple(state)
        L, B1, B2 = state
    
        cost = L + B1 + B2
        c[i, :] = cost
    return np.transpose(np.array(c))


def generate_transition_matrices(
    state_space: np.ndarray,
    action_space: np.ndarray,
    lamda: float,
    mu1: float,
    mu2: float,
    max_queue_length: int
) -> dict[int, np.ndarray]:
    """
    Generate transition probability matrices for a heterogeneous two-server queueing system.
    
    Parameters:
    -----------
    state_space : np.ndarray
        Array of states where each row is [L, B1, B2]
        L = queue length, B1 = server 1 status (0=idle, 1=busy), 
        B2 = server 2 status (0=idle, 1=busy)
        Shape: (n_states, 3)
    
    action_space : np.ndarray
        Array of possible actions
        Action 0: Wait (no routing)
        Action 1: Route to Server 1
        Action 2: Route to Server 2
        Shape: (n_actions,)
    
    lamda : float
        Job arrival rate
    
    mu1 : float
        Service rate of Server 1
    
    mu2 : float
        Service rate of Server 2
    
    max_queue_length : int
        Maximum queue capacity
    
    Returns:
    --------
    Dict[int, np.ndarray]
        Dictionary where keys are actions and values are transition probability matrices
        Each matrix P[i,j] = probability of transitioning from state i to state j
    """
    
    # Calculate uniformization rate
    gamma = lamda + mu1 + mu2
    
    # Event probabilities (uniformization)
    p_arrival = lamda / gamma
    p_departure1 = mu1 / gamma
    p_departure2 = mu2 / gamma
    
    # Number of states and actions
    n_states = len(state_space)
    n_actions = len(action_space)
    
    # Create state-to-index mapping
    state_to_idx = {}
    for idx, state in enumerate(state_space):
        state_tuple = tuple(state)
        state_to_idx[state_tuple] = idx
    
    # Helper function to check if action is valid
    def is_valid_action(state: np.ndarray, action: int) -> bool:
        """Check if an action is valid for a given state"""
        L, B1, B2 = state
        
        if action == 0:  # Wait is always valid
            return True
        elif action == 1:  # Route to Server 1
            return L > 0 and B1 == 0
        elif action == 2:  # Route to Server 2
            return L > 0 and B2 == 0
        else:
            return False
    
    # Helper function to compute next state probabilities
    def get_next_state_probabilities(state: np.ndarray, action: int) -> dict[tuple[int, int, int], float]:
        """
        Compute transition probabilities from current state given an action.
        Returns a dictionary of {next_state: probability}
        """
        L, B1, B2 = state
        transitions = {}
        
        # Step 1: Apply the routing action
        L_after = L
        B1_after = B1
        B2_after = B2
        
        if action == 1 and L > 0 and B1 == 0:  # Route to Server 1
            L_after = L - 1
            B1_after = 1
        elif action == 2 and L > 0 and B2 == 0:  # Route to Server 2
            L_after = L - 1
            B2_after = 1
        # action == 0 means wait, no change
        
        # Step 2: Consider all possible events (arrival, departures)
        
        # Event 1: Arrival
        if L_after < max_queue_length:  # Queue not full
            next_L = L_after + 1
        else:  # Queue full, arrival blocked
            next_L = L_after
        
        next_state_arrival = (next_L, B1_after, B2_after)
        transitions[next_state_arrival] = transitions.get(next_state_arrival, 0.0) + p_arrival
        
        # Event 2: Departure from Server 1
        if B1_after == 1:  # Server 1 is busy
            next_B1 = 0  # Server becomes idle
        else:  # Server 1 is idle
            next_B1 = B1_after
        
        next_state_dep1 = (L_after, next_B1, B2_after)
        transitions[next_state_dep1] = transitions.get(next_state_dep1, 0.0) + p_departure1
        
        # Event 3: Departure from Server 2
        if B2_after == 1:  # Server 2 is busy
            next_B2 = 0  # Server becomes idle
        else:  # Server 2 is idle
            next_B2 = B2_after
        
        next_state_dep2 = (L_after, B1_after, next_B2)
        transitions[next_state_dep2] = transitions.get(next_state_dep2, 0.0) + p_departure2
        
        return transitions
    
    # Generate transition matrices for each action
    transition_matrices = {}
    
    for action in action_space:
        P = np.zeros((n_states, n_states))
        
        for from_idx, from_state in enumerate(state_space):
            # Check if action is valid for this state
            if is_valid_action(from_state, action):
                # Compute next state probabilities
                next_states_prob = get_next_state_probabilities(from_state, action)
                
                # Fill in the transition matrix
                for next_state, prob in next_states_prob.items():
                    if next_state in state_to_idx:
                        to_idx = state_to_idx[next_state]
                        P[from_idx, to_idx] += prob
            else:
                # Invalid action: self-loop with probability 1
                P[from_idx, from_idx] = 1.0
        
        transition_matrices[action] = P
    
    return transition_matrices