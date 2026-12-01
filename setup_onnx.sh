export SINGULARITY_CACHEDIR=cache
echo "$SINGULARITY_CACHEDIR"

apptainer shell onnxconversion_latest.sif
