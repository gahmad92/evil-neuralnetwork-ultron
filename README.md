# Simple JS Neural Network

This is a tiny from-scratch neural network in JavaScript. It demonstrates a small feedforward network trained on XOR.

Usage:

1. Install nothing — this uses only Node built-ins.
2. Run:

```
node train.js
```

Files:

- `src/net.js`: Simple neural-network implementation (feedforward + backprop + SGD).
- `train.js`: Loads `data/xor.json`, trains the network and prints results.

Next steps: replace `data/xor.json` with your dataset (arrays of inputs and outputs), or ask me to add CSV/JSON loaders, multiple hidden layers, different activations, or a browser UI.
