#!/usr/bin/env sh
# Downloads Google's ImageNet-pretrained MobileNetV2 (Apache 2.0, TF Hub, TensorFlow.js graph format)
# into public/model. Weights are not committed to Git.
set -eu
cd "$(dirname "$0")/../public"
mkdir -p model
BASE=https://storage.googleapis.com/tfjs-models/savedmodel/mobilenet_v2_1.0_224
for i in 1 2 3 4; do
  [ -f "model/group1-shard${i}of4.bin" ] || curl -fsSL "$BASE/group1-shard${i}of4" -o "model/group1-shard${i}of4.bin"
done
curl -fsSL "$BASE/model.json" | sed 's/"group1-shard\([0-9]\)of4"/"group1-shard\1of4.bin"/g' > model/model.json
echo "MobileNetV2 saved to public/model"
