class NeuralNetwork {
  constructor(sizes) {
    this.sizes = sizes;
    this.numLayers = sizes.length;
    this.biases = [];
    this.weights = [];
    for (let l = 1; l < this.numLayers; l++) {
      this.biases.push(Array.from({ length: sizes[l] }, () => randn()));
      this.weights.push(Array.from({ length: sizes[l] }, () => Array.from({ length: sizes[l - 1] }, () => randn())));
    }
  }

  feedforward(a) {
    let activation = a.slice();
    for (let l = 0; l < this.weights.length; l++) {
      const w = this.weights[l];
      const b = this.biases[l];
      const z = matVecAdd(matVecMul(w, activation), b);
      activation = z.map(sigmoid);
    }
    return activation;
  }

  SGD(trainingData, epochs, miniBatchSize, eta, onEpoch) {
    for (let e = 0; e < epochs; e++) {
      shuffle(trainingData);
      for (let i = 0; i < trainingData.length; i += miniBatchSize) {
        const mini = trainingData.slice(i, i + miniBatchSize);
        this.updateMiniBatch(mini, eta);
      }
      if (onEpoch) onEpoch(e + 1);
    }
  }

  updateMiniBatch(miniBatch, eta) {
    const nabla_b = this.biases.map(b => b.map(() => 0));
    const nabla_w = this.weights.map(w => w.map(row => row.map(() => 0)));

    for (const [x, y] of miniBatch) {
      const { delta_nabla_b, delta_nabla_w } = this.backprop(x, y);
      for (let l = 0; l < nabla_b.length; l++) {
        for (let i = 0; i < nabla_b[l].length; i++) {
          nabla_b[l][i] += delta_nabla_b[l][i];
        }
        for (let i = 0; i < nabla_w[l].length; i++) {
          for (let j = 0; j < nabla_w[l][i].length; j++) {
            nabla_w[l][i][j] += delta_nabla_w[l][i][j];
          }
        }
      }
    }

    const m = miniBatch.length;
    for (let l = 0; l < this.weights.length; l++) {
      for (let i = 0; i < this.biases[l].length; i++) {
        this.biases[l][i] -= (eta / m) * nabla_b[l][i];
      }
      for (let i = 0; i < this.weights[l].length; i++) {
        for (let j = 0; j < this.weights[l][i].length; j++) {
          this.weights[l][i][j] -= (eta / m) * nabla_w[l][i][j];
        }
      }
    }
  }

  backprop(x, y) {
    const nabla_b = this.biases.map(b => b.map(() => 0));
    const nabla_w = this.weights.map(w => w.map(row => row.map(() => 0)));

    let activation = x.slice();
    const activations = [activation.slice()];
    const zs = [];

    for (let l = 0; l < this.weights.length; l++) {
      const z = matVecAdd(matVecMul(this.weights[l], activation), this.biases[l]);
      zs.push(z);
      activation = z.map(sigmoid);
      activations.push(activation.slice());
    }

    let delta = hadamard(costDerivative(activations[activations.length - 1], y), zs[zs.length - 1].map(sigmoidPrime));
    nabla_b[nabla_b.length - 1] = delta.slice();
    for (let i = 0; i < delta.length; i++) {
      for (let j = 0; j < activations[activations.length - 2].length; j++) {
        nabla_w[nabla_w.length - 1][i][j] = delta[i] * activations[activations.length - 2][j];
      }
    }

    for (let l = 2; l < this.numLayers; l++) {
      const z = zs[zs.length - l];
      const sp = z.map(sigmoidPrime);
      delta = hadamard(matTransMul(this.weights[this.weights.length - l + 1], delta), sp);
      nabla_b[nabla_b.length - l] = delta.slice();
      for (let i = 0; i < delta.length; i++) {
        for (let j = 0; j < activations[activations.length - l - 1].length; j++) {
          nabla_w[nabla_w.length - l][i][j] = delta[i] * activations[activations.length - l - 1][j];
        }
      }
    }

    return { delta_nabla_b: nabla_b, delta_nabla_w: nabla_w };
  }

  toJSON() {
    return JSON.stringify({ sizes: this.sizes, biases: this.biases, weights: this.weights });
  }

  static fromJSON(json) {
    const obj = typeof json === 'string' ? JSON.parse(json) : json;
    const nn = new NeuralNetwork(obj.sizes);
    nn.biases = obj.biases;
    nn.weights = obj.weights;
    return nn;
  }
}

// Helpers
function randn() {
  return Math.random() * 2 - 1;
}

function sigmoid(z) {
  return 1 / (1 + Math.exp(-z));
}

function sigmoidPrime(z) {
  const s = sigmoid(z);
  return s * (1 - s);
}

function matVecMul(mat, vec) {
  return mat.map(row => row.reduce((s, w, j) => s + w * vec[j], 0));
}

function matVecAdd(vec, bias) {
  return vec.map((v, i) => v + bias[i]);
}

function hadamard(a, b) {
  return a.map((v, i) => v * b[i]);
}

function matTransMul(mat, vec) {
  const cols = mat[0].length;
  const res = Array.from({ length: cols }, () => 0);
  for (let i = 0; i < mat.length; i++) {
    for (let j = 0; j < mat[i].length; j++) {
      res[j] += mat[i][j] * vec[i];
    }
  }
  return res;
}

function costDerivative(outputActivations, y) {
  return outputActivations.map((a, i) => a - y[i]);
}

function shuffle(array) {
  for (let i = array.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [array[i], array[j]] = [array[j], array[i]];
  }
}

module.exports = NeuralNetwork;
