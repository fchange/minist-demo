# MNIST Handwritten Digit Recognition — Web App

**English** | [中文](README.zh-CN.md)

A pure-frontend AI app for handwritten digit recognition. No server: all
inference runs in the browser. The UI is bilingual (English by default,
switch with the `EN / 中文` button in the top-right; the choice is remembered
in localStorage).

Two switchable versions:

| Version | How it works | Model size | MNIST test accuracy |
|---------|--------------|------------|---------------------|
| **154-byte version** (default) | A 57-byte key generates a 10×57 weight matrix under int64 overflow; pure JS | No model file, zero download | **95.11%** (9511/10000, verified) |
| ONNX CNN version | Two convolutional + two fully-connected layers, ONNX Runtime Web | ~1.7 MB (lazy-loaded on switch) | ~98% |

![demo](screen.png)

**Live demo: [minist-demo.vercel.app](https://minist-demo.vercel.app/)**

Draw a digit 0–9 on the canvas and the app shows:

- The prediction and confidence (the 154-byte version shows its margin over
  the runner-up instead)
- A per-digit probability / score bar chart
- A 28×28 preview of the exact model input
- For the 154-byte version: an internals visualization — the six
  gated-derivative maps X·d(d(X)) and the 57 Fourier features

## The 154-byte version

On 2026-12-27, Miles Cranmer published what he called the world's smallest
MNIST classifier: a 154-byte Python+NumPy program, weights included, at ~95%
on the test set (found with Astra + PySR):
<https://x.com/MilesCranmer/status/2137236204248764563>

```python
from numpy import*
d=gradient
p=argmin([*b"+0GZe1hI-YUmra./_J&UyWxx=xq3f+2_e|#p&fw&0 &SsG-R.b%]Ho@9P"]**c_[11:21]@fft.irfftn(X*d(d(X))).T[:,:3].flat[:57])
```

How it works: `d(X)` gives the down/right gradient maps; differentiating
again gives six maps, which are multiplied back by the image itself
("gated derivatives"); `irfftn` mixes them into 57 low-frequency Fourier
features; and each byte `b` of the 57-byte string generates weights
`b**11 … b**20` under **signed int64 overflow wraparound**, forming a 10×57
matrix. The digit with the lowest score wins. The overflow is part of the
model — replacing it with exact floating-point powers collapses the accuracy.

`tiny154.js` in this repo is a dependency-free JavaScript port (weights via
`BigInt.asIntN(64, …)`), verified against the NumPy original on the full
MNIST test set:

```bash
# Download the official test-set IDX files into data/, then:
node verify_tiny154.mjs
# program bytes: 154
# test accuracy: 9511/10000 = 95.11%
```

Two caveats:

- **Position sensitivity**: the input must be centered the MNIST way. The
  drawing preprocessing therefore aligns the center of mass to (14, 14);
  in simulation, geometric centering alone drops accuracy to ~80%, while
  center-of-mass alignment restores 95.11%.
- The original post does not disclose which examples informed the search,
  so the test set cannot be assumed to be a clean held-out set for it.
  Train-set accuracy is 94.55% (56731/60000), the same ballpark.

## The ONNX CNN version

### Training (PyTorch)

A small CNN trained on MNIST:

```
Input (28×28×1)
  ↓
Conv 32ch + BatchNorm + ReLU + MaxPool → 14×14×32
  ↓
Conv 64ch + BatchNorm + ReLU + MaxPool → 7×7×64
  ↓
Dropout (0.25) → Flatten → FC 128 + ReLU + Dropout (0.5)
  ↓
FC 10 → logits
```

- Normalization: `(pixel/255 − 0.1307) / 0.3081`
- Loss: CrossEntropyLoss; optimizer: Adam (lr=0.001); 5 epochs
- Accuracy: ~98%

### Export (ONNX)

```python
torch.onnx.export(
    model,
    dummy_input,              # example input (1, 1, 28, 28)
    'mnist.onnx',
    opset_version=12,
    input_names=['input'],
    output_names=['output'],
    dynamic_axes={...}        # dynamic batch size
)
```

The exported `mnist.onnx` (~1.7 MB, opset 12) takes `input` float32[1,1,28,28]
and returns `output` float32[1,10] logits.

### Browser inference (ONNX Runtime Web)

ONNX Runtime Web and the model are lazy-loaded only when you switch to the
CNN version, so the default 154-byte version downloads nothing:

```javascript
session = await ort.InferenceSession.create('./mnist.onnx');
// preprocess: canvas → 28×28 grayscale → normalize
input[i] = (pixel/255 - 0.1307) / 0.3081;
const results = await session.run({ input: new ort.Tensor('float32', input, [1, 1, 28, 28]) });
const probabilities = softmax(results.output.data);
```

Preprocessing matters: bounding-box crop → scale to fit 20×20 → center in
28×28 → normalize with the exact training statistics. Mismatched
normalization is the usual reason a demo like this predicts one digit forever.

## Project structure

```
minist-demo/
├── tiny154.js          # 154-byte classifier, dependency-free JS port
├── verify_tiny154.mjs  # verify tiny154.js on the MNIST test set (expect 9511/10000)
├── train_mnist.py      # CNN training script (PyTorch → ONNX)
├── mnist.onnx          # exported ONNX model (CNN version, lazy-loaded)
├── index.html          # page structure (version + language switches, visualization)
├── app.js              # frontend logic (both versions, i18n, visualization)
├── style.css           # styles
├── README.md           # this file (English)
└── README.zh-CN.md     # Chinese README
```

## Run it locally

```bash
# Any static server works (file:// will hit CORS for the ONNX model):
python3 -m http.server 8000
# then open http://localhost:8000
```

Retrain the CNN (optional; a pretrained model is included):

```bash
pip install torch torchvision onnx
python train_mnist.py
```

Browser requirements: Chrome 90+, Edge 90+, Safari 15+, or Firefox 88+
(WebAssembly + ES6+; the 154-byte version also needs BigInt).

## Performance

| Metric | 154-byte version | ONNX CNN version |
|--------|------------------|------------------|
| Model download | none | ~1.7 MB (lazy) |
| Inference | ~0.7 ms/image (Node, full test set) | <50 ms in browser |
| MNIST test accuracy | 95.11% (9511/10000, verified) | ~98% |

## FAQ

**Why does the 154-byte version care so much about centering?**
Its 57 Fourier features are tied to absolute positions. MNIST digits are
center-of-mass aligned to (14, 14); shifting a digit a few pixels can flip
the prediction. The app therefore center-of-mass aligns your drawing for
this version.

**The CNN version always predicts the same digit?**
Almost certainly a preprocessing mismatch. Inference must use the same
normalization as training: `(pixel/255 − 0.1307) / 0.3081`, not just
`pixel/255`.

**Model fails to load?**
Serve the folder over HTTP instead of opening `file://`, and keep
`mnist.onnx` next to `index.html`. The 154-byte version needs neither —
it works even if the CDN is unreachable.

**How can accuracy be improved?**
For the CNN: more epochs, augmentation (rotation/scale/shift), a larger
architecture. For the 154-byte version: it is a fixed found program — the
interesting direction is searching for even smaller or more accurate ones.

## References

- Miles Cranmer's 154-byte classifier: <https://x.com/MilesCranmer/status/2137236204248764563>
- [ONNX Runtime Web docs](https://onnxruntime.ai/docs/tutorials/web/)
- [PyTorch ONNX export guide](https://pytorch.org/docs/stable/onnx.html)
- [MNIST dataset](http://yann.lecun.com/exdb/mnist/)

## License

MIT License

---

**Developer**: Franco
**Last updated**: 2026-12-28
