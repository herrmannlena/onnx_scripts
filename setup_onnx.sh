export SINGULARITY_CACHEDIR=/home/lherrman/chache_onnx
echo "$SINGULARITY_CACHEDIR"

apptainer shell onnxconversion_latest.sif
