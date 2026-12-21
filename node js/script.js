
class NeuralNetwork {

    constructor(layers, learningRate = 0.5) {

        this.layers = layers;
        this.learningRate = learningRate;

        this.weights = [];
        this.biases = [];

        // Initialize weights and biases
        for (let l = 1; l < layers.length; l++) {

            let layerWeights = [];
            let layerBiases = [];

            for (let j = 0; j < layers[l]; j++) {

                let neuronWeights = [];

                for (let i = 0; i < layers[l - 1]; i++) {
                    neuronWeights.push(Math.random() * 2 - 1);
                }

                layerWeights.push(neuronWeights);
                layerBiases.push(Math.random() * 2 - 1);
            }

            this.weights.push(layerWeights);
            this.biases.push(layerBiases);
        }
        console.log(this.weights);
    }

    // Activation function
    sigmoid(x) {
        return 1 / (1 + Math.exp(-x));
    }

    // Derivative of sigmoid
    sigmoidDerivative(x) {
        return x * (1 - x);
    }

    // Forward propagation
    forward(input) {

        let activations = [input];
        for (let l = 0; l < this.weights.length; l++) {
            console.log(activations[l])
            let currentLayer = [];

            for (let j = 0; j < this.weights[l].length; j++) {

                let sum = this.biases[l][j];

                for (let i = 0; i < activations[l].length; i++) {
                    sum += activations[l][i] * this.weights[l][j][i];
                }

                currentLayer.push(this.sigmoid(sum));
            }

            activations.push(currentLayer);
        }

        return activations;
    }

    // Backpropagation and weight updates
    train(input, target) {

        let activations = this.forward(input);

        let deltas = [];

        let last = this.weights.length - 1;

        // Calculate output layer delta
        deltas[last] = [];

        for (let j = 0; j < this.layers[last + 1]; j++) {

            let output = activations[last + 1][j];

            let error = target[j] - output;

            deltas[last][j] =
                error * this.sigmoidDerivative(output);
        }

        // Calculate hidden layer deltas
        for (let l = last - 1; l >= 0; l--) {

            deltas[l] = [];

            for (let j = 0; j < this.layers[l + 1]; j++) {

                let error = 0;

                for (let k = 0; k < this.layers[l + 2]; k++) {

                    error += deltas[l + 1][k] *
                             this.weights[l + 1][k][j];
                }

                deltas[l][j] =
                    error *
                    this.sigmoidDerivative(activations[l + 1][j]);
            }
        }

        // Update weights and biases
        for (let l = 0; l < this.weights.length; l++) {

            for (let j = 0; j < this.weights[l].length; j++) {

                this.biases[l][j] +=
                    this.learningRate * deltas[l][j];

                for (let i = 0; i < this.weights[l][j].length; i++) {

                    this.weights[l][j][i] +=
                        this.learningRate *
                        deltas[l][j] *
                        activations[l][i];
                }
            }
        }
    }

    // Train the network
    fit(data, epochs) {

        for (let epoch = 0; epoch < epochs; epoch++) {

            for (let sample of data) {
                this.train(sample.input, sample.target);
            }
        }
    }

    // Predict output
    predict(input) {

        let result = this.forward(input);

        return result[result.length - 1];
    }
}


// Create neural network
let network = new NeuralNetwork([2, 3, 3, 1], 0.5);


// Training dataset (XOR)
let data = [
    { input: [0, 0], target: [0] },
    { input: [0, 1], target: [1] },
    { input: [1, 0], target: [1] },
    { input: [1, 1], target: [0] }
];


// Train network
network.fit(data, 50000);

// Input data
let in_data = [
    { input: [1, 0], target: [1] },
    { input: [0, 1], target: [1] },
    { input: [1, 0], target: [0] },
    { input: [0, 0], target: [0] },
    { input: [1, 1], target: [0] }
];

// Test network
console.log("Training completed!");

for (let sample of in_data) {

    let output = network.predict(sample.input);

    console.log(
        "Input:",
        sample.input,
        "Output:",
        output[0].toFixed(3),
        "Prediction:",
        output[0] >= 0.5 ? 1 : 0
    );
}