const fs = require('fs');
const NeuralNetwork = require('./src/net');

const raw = fs.readFileSync('./data/xor.json', 'utf8');
const data = JSON.parse(raw);
// trainingData: array of [inputArray, outputArray]
const trainingData = data.map(d => [d[0], d[1]]);

const nn = new NeuralNetwork([2, 3, 1]);

function loss(dataset) {
  let s = 0;
  for (const [x, y] of dataset) {
    const out = nn.feedforward(x)[0];
    s += Math.pow(out - y[0], 2);
  }
  return s / dataset.length;
}

function toLabel(outputValue, threshold = 0.5) {
  return outputValue >= threshold ? 'yes' : 'no';
}

console.log('Initial loss:', loss(trainingData).toFixed(4));

nn.SGD(trainingData, 5000, 4, 1.0, (epoch) => {
  if (epoch % 500 === 0) {
    console.log(`Epoch ${epoch}, loss=${loss(trainingData).toFixed(6)}`);
  }
});

console.log('Final loss:', loss(trainingData).toFixed(6));
console.log('Predictions (single-word answers):');
let correct = 0;
for (const [x, y] of trainingData) {
  const out = nn.feedforward(x)[0];
  const predicted = toLabel(out);
  const expected = y[0] === 1 ? 'yes' : 'no';
  if (predicted === expected) correct++;
  console.log(`${JSON.stringify(x)} -> ${predicted} (prob=${out.toFixed(3)}) expected ${expected}`);
}
const accuracy = (correct / trainingData.length) * 100;
console.log(`Accuracy: ${accuracy.toFixed(1)}% (${correct}/${trainingData.length})`);
