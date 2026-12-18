#!/usr/bin/env bash
set -euo pipefail

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate wallbreaker

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

DATA_PATH="${DATA_PATH:-data/mindeyev2}"
IMAGERY_DATA_PATH="${IMAGERY_DATA_PATH:-data/umn-imagery}"
CACHE_DIR="${CACHE_DIR:-cache}"
NSD_ROOT="${NSD_ROOT:-data/umn-imagery/nsddata}"
SUBJECTS=(${SUBJECTS:-2 5 7})
GPU=1

run_subject() {
    local subj="$1"
    local subj_tag
    local teacher_name
    local preference_name
    local checkpoint_name
    local gate_checkpoint
    local model_name

    subj_tag=$(printf "subj%02d" "${subj}")
    teacher_name="${subj_tag}_40sess_clean_teacher_v1"
    preference_name="${subj_tag}_40sess_clean_preference_estimator_v1"
    checkpoint_name="${subj_tag}_40sess_aug_student_v1_samegate"
    gate_checkpoint="${subj_tag}_40sess_shared_ridgejoint_v1_augall"
    model_name="${subj_tag}_40sess_aug_student_v1_samegate_hierarchy_preference"

    echo "[GPU ${GPU}] Starting hierarchy preference estimation training for ${subj_tag}"

    CUDA_VISIBLE_DEVICES="${GPU}" \
    python "${SCRIPT_DIR}/train_hierarchy_preference_decoder.py" \
        --teacher_name "${teacher_name}" \
        --preference_name "${preference_name}" \
        --student_name "${checkpoint_name}" \
        --reuse_preference_checkpoint "${gate_checkpoint}" \
        --subj "${subj}" \
        --num_sessions 40 \
        --data_path "${DATA_PATH}" \
        --imagery_data_path "${IMAGERY_DATA_PATH}" \
        --cache_dir "${CACHE_DIR}" \
        --nsd_root "${NSD_ROOT}" \
        --ridge_backend torch \
        --ridge_torch_dtype float32 \
        --weight_decay 100000 \
        --ridge_chunk_size 256 \
        --caption_type medium \
        --roi_strategy all \
        --roi_projection none \
        --roi_gate_early 1.0 \
        --roi_gate_mid 1.0 \
        --roi_gate_high 1.0 \
        --roi_gate_other 1.0 \
        --hierarchical_dropout biased_hierarchical \
        --biased_dropout_profiles 0.0,1.0,1.0 1.0,0.0,1.0 1.0,1.0,0.0 \
        --biased_dropout_profile_probs 0.34 0.33 0.33 \
        --preserve_clean_vision \
        --roi_subspace_augment_prob 1.0 \
        --roi_subspace_rank 8 \
        --roi_rotation_strength 0.35 \
        --roi_mix_strength 0.20 \
        --importance_drop_scale 0.0

    echo "[GPU ${GPU}] Starting hierarchy preference estimation decode runs for ${subj_tag}"

    for mode in vision imagery; do
        echo "[GPU ${GPU}] ${subj_tag} ${mode}"

        CUDA_VISIBLE_DEVICES="${GPU}" \
        python "${SCRIPT_DIR}/hierarchy_pipeline_roi.py" \
            --run test eval \
            --model_name "${model_name}" \
            --checkpoint_name "${checkpoint_name}" \
            --subj "${subj}" \
            --mode "${mode}" \
            --encoder_type ridge \
            --ridge_backend torch \
            --ridge_torch_dtype float32 \
            --weight_decay 100000 \
            --ridge_chunk_size 256 \
            --caption_type medium \
            --roi_strategy all \
            --roi_projection none \
            --roi_gate_early 1.0 \
            --roi_gate_mid 1.0 \
            --roi_gate_high 1.0 \
            --roi_gate_other 1.0 \
            --hierarchical_dropout none \
            --train_targets image text blurry prompt retrieval \
            --dual_guidance \
            --blurry_recon \
            --prompt_recon \
            --retrieval \
            --learned_roi_gate \
            --learned_roi_gate_checkpoint "${gate_checkpoint}" \
            --use_generation_gate \
            --generation_gate_checkpoint "${gate_checkpoint}" \
            --gate_semantic_high_weight 1.45 \
            --gate_semantic_mid_weight 0.30 \
            --gate_semantic_early_weight 1.00 \
            --gate_structure_early_weight 1.00 \
            --gate_structure_mid_weight 0.10 \
            --gate_structure_high_weight 1.45 \
            --gate_min_text_strength 0.52 \
            --gate_max_text_strength 1.00 \
            --gate_min_image_strength 0.50 \
            --gate_max_image_strength 0.98 \
            --gate_mid_image_bonus 0.12 \
            --gate_min_stage_c_strength 0.52 \
            --gate_max_stage_c_strength 0.92 \
            --gate_min_structure_strength 0.03 \
            --gate_max_structure_strength 0.45 \
            --textstrength 0.5 \
            --strength 0.7 \
            --num_images_per_sample 16 \
            --gen_rep 10 \
            --data_path "${DATA_PATH}" \
            --imagery_data_path "${IMAGERY_DATA_PATH}" \
            --cache_dir "${CACHE_DIR}" \
            --force
    done

    echo "[GPU ${GPU}] Finished hierarchy preference estimation runs for ${subj_tag}"
}

for subj in "${SUBJECTS[@]}"; do
    run_subject "${subj}"
done

echo "Finished hierarchy preference estimation experiments on GPU ${GPU}."
