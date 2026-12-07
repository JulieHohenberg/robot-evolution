"""A small neural network that turns sensor readings into motor commands: INFERENCE MODE"""

import numpy as np

INPUTS = 24
HIDDEN = 16
OUTPUTS = 4
# each connection has a weight and each hidden or output neuron has a bias
WEIGHT_COUNT = INPUTS * HIDDEN + HIDDEN + HIDDEN * OUTPUTS + OUTPUTS

# turn the robot's sensor readings into four motor commands
def motor_commands(observation, weights):
    # breeding uses one flat list, so split it into the two layers here
    split = INPUTS * HIDDEN
    hidden_weights = weights[:split].reshape(INPUTS, HIDDEN)
    hidden_bias = weights[split:split + HIDDEN]
    split += HIDDEN
    output_weights = weights[split:split + HIDDEN * OUTPUTS].reshape(HIDDEN, OUTPUTS)
    output_bias = weights[split + HIDDEN * OUTPUTS:]
    hidden = np.tanh(observation["obs"] @ hidden_weights + hidden_bias)  # mix the sensor readings and add each neuron's bias
    # tanh keeps each motor command between -1 and 1
    return np.tanh(hidden @ output_weights + output_bias).astype(np.float32)
