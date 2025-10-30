from .project_env import generating_state_space
from .project_env import generating_action_space
import numpy as np
state_space = generating_state_space()
action_space = generating_action_space()
print("Number of states:", len(state_space))
print("Number of actions:", len(action_space))
R = np.zeros((len(state_space), len(action_space)))
for i, state in enumerate(state_space):
    L, B1, B2 = state
  cost = L + B1 + B2
C[i, :] = cost
print("Cost Matrix C :")
print(C)
