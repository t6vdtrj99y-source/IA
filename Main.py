# All three neurons receive the same inputs. Each row holds one neuron's weights.
inputs = [0.6, 1.0, 0.8]
weights = [
    [0.5, -0.4, 0.2],
    [0.2, 0.3, -0, 1],
    [-0.1, 0.3, 0.2],
]
biases = [0.5, 0.3, 0.2]


def neuron(inputs, weights, bias):
    # Pair each input with its weight. A negative weight reverses its contribution.
    weighted_sum = 0
    for input_index in range(len(inputs)):
        weighted_sum += inputs[input_index] * weights[input_index]

    # The bias shifts the sum before activation. ReLU clips negative values to zero.
    activation_input = weighted_sum + bias
    if activation_input < 0:
        return 0
    return activation_input


# Use the same index for each neuron's weights and bias so the outputs stay in order.
layer_outputs = []
for neuron_index in range(len(weights)):
    neuron_output = neuron(inputs, weights[neuron_index], biases[neuron_index])
    layer_outputs.append(neuron_output)

print(layer_outputs)
