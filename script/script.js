
function sigmoid(x) {
    return 1 / (1 + Math.exp(-x));
}

function sigmoidDerivative(x) {
    return x * (1 - x);
}

let learningRate = 0.5;

// وزن‌های ورودی به لایه مخفی
let w = [
    [0.1, 0.2, 0.3],
    [0.4, 0.5, 0.6]
];

let b = [0.1, 0.1, 0.1];

// وزن‌های لایه مخفی به خروجی
let wOut = [0.2, 0.3, 0.4];
let bOut = 0.1;

let data = [
    [0, 0, 0],
    [0, 1, 1],
    [1, 0, 1],
    [1, 1, 0]
];

function predict(x1, x2) {
    let hidden = [];

    for (let j = 0; j < 3; j++) {
        let sum = x1 * w[0][j] + x2 * w[1][j] + b[j];

        hidden[j] = sigmoid(sum);
    }

    let sum = bOut;

    for (let j = 0; j < 3; j++) {
        sum += hidden[j] * wOut[j];
    }

    return sigmoid(sum);
}

// آموزش
for (let epoch = 0; epoch < 10000; epoch++) {

    for (let item of data) {

        let x1 = item[0];
        let x2 = item[1];
        let target = item[2];

        let hidden = [];

        for (let j = 0; j < 3; j++) {
            hidden[j] = sigmoid(
                x1 * w[0][j] +
                x2 * w[1][j] +
                b[j]
            );
        }

        let output = sigmoid(
            hidden[0] * wOut[0] +
            hidden[1] * wOut[1] +
            hidden[2] * wOut[2] +
            bOut
        );

        // خطای خروجی
        let error = target - output;

        let outputDelta =
            error * sigmoidDerivative(output);

        // اصلاح وزن‌های خروجی
        for (let j = 0; j < 3; j++) {
            wOut[j] += learningRate *
                       outputDelta * hidden[j];
        }

        bOut += learningRate * outputDelta;

        // اصلاح وزن‌های لایه مخفی
        for (let j = 0; j < 3; j++) {

            let hiddenDelta =
                sigmoidDerivative(hidden[j]) *
                outputDelta * wOut[j];

            w[0][j] += learningRate * hiddenDelta * x1;
            w[1][j] += learningRate * hiddenDelta * x2;
            b[j] += learningRate * hiddenDelta;
        }
    }
}

// تست
for (let item of data) {
    console.log(
        item[0],
        item[1],
        predict(item[0], item[1]).toFixed(3)
    );
}
