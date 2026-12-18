#!/usr/bin/env bash
set -euo pipefail

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate wallbreaker

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

DATA_PATH="${DATA_PATH:-data/mindeyev2}"
IMAGERY_DATA_PATH="${IMAGERY_DATA_PATH:-data/umn-imagery}"
CACHE_DIR="${CACHE_DIR:-cache}"
SUBJECTS=(${SUBJECTS:-1 2 5 7})
GPUS=(${GPUS:-0 1 2 3})
SUBSPACE_PERTURBATION_PROB="${SUBSPACE_PERTURBATION_PROB:-0.0}"
SUBSPACE_PERTURBATION_RANK="${SUBSPACE_PERTURBATION_RANK:-8}"
SUBSPACE_ROTATION_STRENGTH="${SUBSPACE_ROTATION_STRENGTH:-0.0}"
SUBSPACE_MIX_STRENGTH="${SUBSPACE_MIX_STRENGTH:-0.0}"
RIDGE_BACKEND="${RIDGE_BACKEND:-torch}"
RIDGE_TORCH_DTYPE="${RIDGE_TORCH_DTYPE:-float32}"

canonicalize_decimal() {
    python -c "value=float('$1'); print(str(value).replace('.', 'p'))"
}

HIERARCHY_DEGRADATION_PROFILES=(
    "1.0,1.0,1.0"
    "0.2,0.8,1.0"
    "0.0,0.6,1.0"
    "0.0,0.4,0.9"
    "0.4,0.7,0.95"
    "0.0,0.0,0.85"
)
HIERARCHY_DEGRADATION_PROBS=(0.25 0.25 0.20 0.15 0.10 0.05)

run_hierarchy_degradation() {
    local subj="$1"
    local gpu="$2"
    local subj_tag
    local base_model_name
    local checkpoint_name
    local roi_tag
    local prob_tag
    local rot_tag
    local mix_tag

    subj_tag=$(printf "subj%02d" "${subj}")
    base_model_name="${subj_tag}_40sess_shared_hierarchy_degradation_newroi"
    roi_tag="hierarchy_degradation"
    if [[ "${SUBSPACE_PERTURBATION_PROB}" != "0" && "${SUBSPACE_PERTURBATION_PROB}" != "0.0" ]] && {
        [[ "${SUBSPACE_ROTATION_STRENGTH}" != "0" && "${SUBSPACE_ROTATION_STRENGTH}" != "0.0" ]] ||
        [[ "${SUBSPACE_MIX_STRENGTH}" != "0" && "${SUBSPACE_MIX_STRENGTH}" != "0.0" ]];
    }; then
        prob_tag="$(canonicalize_decimal "${SUBSPACE_PERTURBATION_PROB}")"
        rot_tag="$(canonicalize_decimal "${SUBSPACE_ROTATION_STRENGTH}")"
        mix_tag="$(canonicalize_decimal "${SUBSPACE_MIX_STRENGTH}")"
        roi_tag="${roi_tag}_subspace_perturbation_${prob_tag}_r${SUBSPACE_PERTURBATION_RANK}_rot${rot_tag}_mix${mix_tag}"
    fi
    checkpoint_name="${base_model_name}_${roi_tag}"

    echo "[GPU ${gpu}] Starting hierarchy degradation run for ${subj_tag}"

    CUDA_VISIBLE_DEVICES="${gpu}" \
    python "${SCRIPT_DIR}/hierarchy_pipeline_roi.py" \
        --run train \
        --model_name "${base_model_name}" \
        --subj "${subj}" \
        --ridge_backend "${RIDGE_BACKEND}" \
        --ridge_torch_dtype "${RIDGE_TORCH_DTYPE}" \
        --roi_strategy all \
        --hierarchical_dropout biased_hierarchical \
        --biased_dropout_profiles "${HIERARCHY_DEGRADATION_PROFILES[@]}" \
        --biased_dropout_profile_probs "${HIERARCHY_DEGRADATION_PROBS[@]}" \
        --roi_subspace_augment_prob "${SUBSPACE_PERTURBATION_PROB}" \
        --roi_subspace_rank "${SUBSPACE_PERTURBATION_RANK}" \
        --roi_rotation_strength "${SUBSPACE_ROTATION_STRENGTH}" \
        --roi_mix_strength "${SUBSPACE_MIX_STRENGTH}" \
        --preserve_clean_vision \
        --data_path "${DATA_PATH}" \
        --imagery_data_path "${IMAGERY_DATA_PATH}" \
        --cache_dir "${CACHE_DIR}"

    CUDA_VISIBLE_DEVICES="${gpu}" \
    python "${SCRIPT_DIR}/hierarchy_pipeline_roi.py" \
        --run test eval \
        --model_name "${base_model_name}_vision" \
        --checkpoint_name "${checkpoint_name}" \
        --subj "${subj}" \
        --mode vision \
        --ridge_backend "${RIDGE_BACKEND}" \
        --ridge_torch_dtype "${RIDGE_TORCH_DTYPE}" \
        --roi_strategy all \
        --hierarchical_dropout biased_hierarchical \
        --biased_dropout_profiles "${HIERARCHY_DEGRADATION_PROFILES[@]}" \
        --biased_dropout_profile_probs "${HIERARCHY_DEGRADATION_PROBS[@]}" \
        --roi_subspace_augment_prob "${SUBSPACE_PERTURBATION_PROB}" \
        --roi_subspace_rank "${SUBSPACE_PERTURBATION_RANK}" \
        --roi_rotation_strength "${SUBSPACE_ROTATION_STRENGTH}" \
        --roi_mix_strength "${SUBSPACE_MIX_STRENGTH}" \
        --preserve_clean_vision \
        --data_path "${DATA_PATH}" \
        --imagery_data_path "${IMAGERY_DATA_PATH}" \
        --cache_dir "${CACHE_DIR}"

    CUDA_VISIBLE_DEVICES="${gpu}" \
    python "${SCRIPT_DIR}/hierarchy_pipeline_roi.py" \
        --run test eval \
        --model_name "${base_model_name}_imagery" \
        --checkpoint_name "${checkpoint_name}" \
        --subj "${subj}" \
        --mode imagery \
        --ridge_backend "${RIDGE_BACKEND}" \
        --ridge_torch_dtype "${RIDGE_TORCH_DTYPE}" \
        --roi_strategy all \
        --hierarchical_dropout biased_hierarchical \
        --biased_dropout_profiles "${HIERARCHY_DEGRADATION_PROFILES[@]}" \
        --biased_dropout_profile_probs "${HIERARCHY_DEGRADATION_PROBS[@]}" \
        --roi_subspace_augment_prob "${SUBSPACE_PERTURBATION_PROB}" \
        --roi_subspace_rank "${SUBSPACE_PERTURBATION_RANK}" \
        --roi_rotation_strength "${SUBSPACE_ROTATION_STRENGTH}" \
        --roi_mix_strength "${SUBSPACE_MIX_STRENGTH}" \
        --preserve_clean_vision \
        --data_path "${DATA_PATH}" \
        --imagery_data_path "${IMAGERY_DATA_PATH}" \
        --cache_dir "${CACHE_DIR}"

    echo "[GPU ${gpu}] Finished hierarchy degradation run for ${subj_tag}"
}

if [[ "${#SUBJECTS[@]}" -ne "${#GPUS[@]}" ]]; then
    echo "SUBJECTS and GPUS must have the same length." >&2
    exit 1
fi

for idx in "${!SUBJECTS[@]}"; do
    run_hierarchy_degradation "${SUBJECTS[$idx]}" "${GPUS[$idx]}" &
done

wait
echo "Finished hierarchy degradation experiments."
