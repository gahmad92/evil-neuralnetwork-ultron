const NeuralNetwork = require('./src/net');
const loader = require('./src/text_loader');

const { trainingData, vocab } = loader.loadLabelPerLine('./data/text_yesno.txt', 3000);
console.log('Loaded dataset. Vocab size:', vocab.size, 'examples:', trainingData.length);

const inputSize = vocab.size;
if (inputSize === 0) {
  console.error('Vocab is empty. Make sure data/text_yesno.txt contains labelled lines (text<TAB>label).');
  process.exit(1);
}

const hiddenSize = Math.max(4, Math.floor(inputSize / 2));
const nn = new NeuralNetwork([inputSize, hiddenSize, 1]);

function loss(dataset) {
  let s = 0;
  for (const [x, y] of dataset) {
    const out = nn.feedforward(x)[0];
    s += Math.pow(out - y[0], 2);
  }
  return s / dataset.length;
}

function toLabel(out, threshold = 0.5) {
  return out >= threshold ? 'yes' : 'no';
}

console.log('Initial loss:', loss(trainingData).toFixed(4));

nn.SGD(trainingData, 2000, Math.max(1, Math.floor(trainingData.length / 2)), 1.0, (epoch) => {
  if (epoch % 200 === 0) console.log(`Epoch ${epoch}, loss=${loss(trainingData).toFixed(6)}`);
});

console.log('Final loss:', loss(trainingData).toFixed(6));
let correct = 0;
console.log('Predictions:');
for (const [x, y] of trainingData) {
  const out = nn.feedforward(x)[0];
  const predicted = toLabel(out);
  const expected = y[0] === 1 ? 'yes' : 'no';
  if (predicted === expected) correct++;
  console.log(`${predicted} (prob=${out.toFixed(3)}) expected ${expected}`);
}
console.log(`Accuracy: ${(correct / trainingData.length * 100).toFixed(1)}% (${correct}/${trainingData.length})`);
