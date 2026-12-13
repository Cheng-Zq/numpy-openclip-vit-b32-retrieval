"""Independent checks for the NumPy OpenCLIP implementation (not part of the course scaffold).

`test.py` already compares tokens/embeddings against the teacher reference, but its loss
assertion only requires "finite and non-negative", which a stub returning 0 would satisfy.
This script adds checks that do not depend on the model's own loss/similarity code:

  1. max absolute deviation of both towers against demo_data/reference.npz
  2. the symmetric InfoNCE loss recomputed with an independent log-sum-exp, compared with
     clip.CLIP.contrastive_loss on (a) the model's own embeddings, (b) the reference embeddings
  3. cosine similarity recomputed from the definition  (a.b)/(|a||b|)  vs CLIP.similarity
  4. non-trivial queries (English, Chinese, long, single word, punctuation) and three images:
     unit norms, matrix shape, transpose symmetry
  5. causal-padding independence: one sentence alone vs the same sentence inside a batch

Run:  python verify.py            (expects openclip.npz and demo_data/ next to it)
Exit: 0 if every check passes, 1 otherwise.
"""
import json
import math
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')

from pathlib import Path
import numpy as np

from clip import CLIP

ROOT = Path(__file__).resolve().parent
TOL = 1e-5
failures = []
lines = []


def report(name, ok, detail):
    lines.append(('PASS' if ok else 'FAIL', name, detail))
    if not ok:
        failures.append(name)


def logsumexp_rows(values):
    """Independent stable log-sum-exp over the candidate axis."""
    peak = values.max(axis=1, keepdims=True)
    return (peak + np.log(np.exp(values - peak).sum(axis=1, keepdims=True))).ravel()


def symmetric_loss(images, texts, scale):
    """Independent implementation of 0.5 * (image->text + text->image) cross entropy."""
    logits = (images @ texts.T) * scale
    index = np.arange(logits.shape[0])
    to_text = (logsumexp_rows(logits) - logits[index, index]).mean()
    to_image = (logsumexp_rows(logits.T) - logits.T[index, index]).mean()
    return 0.5 * (to_text + to_image)


model = CLIP()
demo = json.loads((ROOT / 'demo_data/cases.json').read_text(encoding='utf-8'))
gallery = demo['gallery']
images = np.concatenate([model.encode_image(ROOT / 'demo_data' / row['image']) for row in gallery])
texts = model.encode_text([row['text'] for row in gallery])

# 1) agreement with the teacher reference ------------------------------------
with np.load(ROOT / 'demo_data/reference.npz', allow_pickle=False) as ref:
    ref_images, ref_texts = ref['image_embeddings'], ref['text_embeddings']
image_error = float(np.abs(images - ref_images).max())
text_error = float(np.abs(texts - ref_texts).max())
report('image tower vs teacher reference', image_error < TOL, f'max |d| = {image_error:.3e}')
report('text tower vs teacher reference', text_error < TOL, f'max |d| = {text_error:.3e}')

# 2) loss against an independent log-sum-exp ---------------------------------
scale = float(np.exp(model.weights['logit_scale']))
model_loss = model.contrastive_loss(images, texts)
reference_loss = symmetric_loss(images, texts, scale)
reference_only = symmetric_loss(ref_images, ref_texts, scale)
# The loss is ~1e-5: log(sum) and the diagonal logit are both about 0, so the difference
# suffers cancellation and a 1e-8-level float32 difference shows up at the 1e-8 level here.
loss_gap = abs(model_loss - reference_loss)
report('loss = independent log-sum-exp (own embeddings)', loss_gap <= 1e-7,
       f'model {model_loss:.10f} vs ref {reference_loss:.10f}')
report('loss is not a constant', model_loss > 1e-12,
       'a stub returning 0 would fail this check')
report('loss on reference embeddings agrees', abs(model_loss - reference_only) < 1e-6,
       f'model {model_loss:.10f} vs teacher-feature {reference_only:.10f}')

# 3) cosine similarity from the definition -----------------------------------
probe_images = images[:3]
probe_texts = texts[:4]
scores = model.similarity(probe_images, probe_texts)
manual = np.zeros_like(scores)
for i in range(probe_images.shape[0]):
    for j in range(probe_texts.shape[0]):
        a, b = probe_images[i], probe_texts[j]
        manual[i, j] = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
report('similarity = cosine definition', float(np.abs(scores - manual).max()) < 1e-6,
       f'max |d| = {float(np.abs(scores - manual).max()):.3e}')
report('similarity shape', scores.shape == (3, 4), f'shape = {scores.shape}')

# 4) non-trivial queries ------------------------------------------------------
queries = ['a dog',
           'A red double-decker bus on a rainy London street.',
           '一只猫坐在窗台上',
           'museum',
           '!!!',
           ' '.join(['the quick brown fox jumps over the lazy dog'] * 12)]
query_vectors = model.encode_text(queries)
norms = np.linalg.norm(query_vectors, axis=1)
report('text queries encode to unit vectors', bool(np.all(np.abs(norms - 1) < 1e-6)),
       f'norm range = {norms.min():.8f} .. {norms.max():.8f}')
report('long query is truncated to 77 tokens',
       int(model.preprocess_text(queries[-1]).shape[1]) == 77,
       f'tokens = {int(model.preprocess_text(queries[-1]).shape[1])}, last id = '
       f'{int(model.preprocess_text(queries[-1])[0, -1])}')

text_to_image = model.similarity(query_vectors, images)          # [queries, gallery]
report('text->image scores are finite and in [-1,1]',
       bool(np.isfinite(text_to_image).all()) and float(np.abs(text_to_image).max()) <= 1.0 + 1e-6,
       f'shape = {text_to_image.shape}, range = {text_to_image.min():.4f} .. {text_to_image.max():.4f}')

image_to_text = model.similarity(images[:3], query_vectors)      # [images, queries]
report('image->text equals transpose of text->image',
       float(np.abs(image_to_text - text_to_image[:, :3].T).max()) < 1e-6,
       f'max |d| = {float(np.abs(image_to_text - text_to_image[:, :3].T).max()):.3e}')

# 5) causal padding independence ---------------------------------------------
alone = model.encode_text('a dog')
in_batch = model.encode_text(['a dog', 'a much longer sentence about a museum'])[0]
padding_gap = float(np.abs(alone - in_batch).max())
report('padding does not change the EOT vector', padding_gap < 1e-6,
       f'max |d| = {padding_gap:.3e}')

width = max(len(name) for _, name, _ in lines)
for state, name, detail in lines:
    print(f'{state:4s}  {name:<{width}}  {detail}')
print()
print(f'{len(lines) - len(failures)}/{len(lines)} checks passed')
if failures:
    print('failed:', ', '.join(failures))
raise SystemExit(1 if failures else 0)
