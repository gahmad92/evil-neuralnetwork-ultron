const fs = require('fs');
function saveModel(path, nn) {
  const json = nn.toJSON();
  fs.mkdirSync(require('path').dirname(path), { recursive: true });
  fs.writeFileSync(path, json, 'utf8');
}

function loadModel(path, NeuralNetwork) {
  const raw = fs.readFileSync(path, 'utf8');
  return NeuralNetwork.fromJSON(raw);
}

module.exports = { saveModel, loadModel };
