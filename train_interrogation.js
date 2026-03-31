const NeuralNetwork = require('./src/net');
const loader = require('./src/text_loader');

const fs = require('fs');
const modelIO = require('./src/model_io');
const TRAIN_PATH = './data/interrogation_yesno.txt';
const TEST_PATH = './data/interrogation_yesno_test.txt';
const { trainingData, vocab } = loader.loadLabelPerLine(TRAIN_PATH, 5000);
console.log('Loaded training dataset. Vocab size:', vocab.size, 'examples:', trainingData.length);

let testData = [];
if (fs.existsSync(TEST_PATH)) {
  const rawTest = fs.readFileSync(TEST_PATH, 'utf8');
  const lines = rawTest.split(/\r?\n/).map(l => l.trim()).filter(Boolean);
  for (const line of lines) {
    const parts = line.split(/\t/);
    if (parts.length < 2) continue;
    const text = parts[0].trim();
    const label = parts[1].trim();
    testData.push([loader.textToVector(text, vocab), loader.labelToArray(label)]);
  }
  console.log('Loaded test dataset:', testData.length);
}

const inputSize = vocab.size;
if (inputSize === 0) {
  console.error('Vocab is empty. Make sure data/interrogation_yesno.txt contains labelled lines (text<TAB>label).');
  process.exit(1);
}

const hiddenSize = Math.max(8, Math.floor(inputSize / 2));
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

nn.SGD(trainingData, 3000, Math.max(1, Math.floor(trainingData.length / 2)), 1.0, (epoch) => {
  if (epoch % 300 === 0) console.log(`Epoch ${epoch}, loss=${loss(trainingData).toFixed(6)}`);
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
console.log(`Train Accuracy: ${(correct / trainingData.length * 100).toFixed(1)}% (${correct}/${trainingData.length})`);

if (testData.length > 0) {
  let testCorrect = 0;
  for (const [x, y] of testData) {
    const out = nn.feedforward(x)[0];
    const predicted = toLabel(out);
    const expected = y[0] === 1 ? 'yes' : 'no';
    if (predicted === expected) testCorrect++;
  }
  console.log(`Test Accuracy: ${(testCorrect / testData.length * 100).toFixed(1)}% (${testCorrect}/${testData.length})`);
}

// Save trained model and vocab for later prediction
const modelPath = './models/interrogation_model.json';
const metaPath = './models/interrogation_meta.json';
modelIO.saveModel(modelPath, nn);
fs.writeFileSync(metaPath, JSON.stringify({ vocab: Array.from(vocab.entries()) }), 'utf8');
console.log('Saved model to', modelPath);

