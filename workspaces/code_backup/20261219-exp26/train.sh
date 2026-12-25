gpu_id=0
prior_ckpt="workspaces/models/prior-visa-ViT-L-14-336.pth"

# Exp 26: prompt sinh từ ảnh (MLP b_i(frozen CLS)) + centroid loss (CE) + state prompt.
CUDA_VISIBLE_DEVICES=$gpu_id python3 train.py \
    --description "prompt với việc cộng trừ cetroid thuần túy" \
    --exp_indx 26 \
    --stage all \
    --prior_ckpt "$prior_ckpt" \
    --centroid_loss_weight 1.0 \
    --detach_centroid False \
    --state_prompt True \
    --patch_loss_weight 1.0 \
    --text_reg_weight 1 \
    --image_reg_weight 0 \
    --rep_loss_weight 0.43 \
    --proto_map_weight 0.5 \
    --learning_rate 0.0001 \
    --batch_size 1 \
    --epoch 10 \
    --test_batch_size 1 \
    --training_data visa \
    --testing_data mvtec \
    --patch_fuse False \
    --score_fusion mean --fusion_alpha 0.5 --fusion_stat topk --topk_ratio 0.02

ckt_path="workspaces/models/26s-pretrained-['visa']-ViT-L-14-336-prompted-True-using-prompted-image_best.pth"
for d in btad dagm dtd mpdd ksdd2 rsdd2; do
    CUDA_VISIBLE_DEVICES=$gpu_id python3 test.py --description "Exp 26 dynamic prompt + ce loss" --testing_model dataset \
        --ckt_path "$ckt_path" --prior_ckpt "$prior_ckpt" \
        --state_prompt True --proto_map_weight 0.5 \
        --score_fusion mean --fusion_alpha 0.5 --fusion_stat topk --topk_ratio 0.02 \
        --testing_data $d --patch_fuse False
done
