gpu_id=0
prior_ckpt="workspaces/models/prior-visa-ViT-L-14-336.pth"
evidence_ckpt="workspaces/models/evidence-prompt-visa-ViT-L-14-336.pth"   # "" = tắt nhánh prompt bằng chứng

CUDA_VISIBLE_DEVICES=$gpu_id python3 train.py \
    --description "Full model, stop at epoch 10" \
    --exp_indx 20 \
    --stage all \
    --prior_ckpt "$prior_ckpt" \
    --evidence_ckpt "$evidence_ckpt" \
    --centroid_loss_weight 1 \
    --centroid_temperature 0.07 \
    --state_prompt True \
    --patch_loss_weight 1.0 \
    --text_reg_weight 1 \
    --image_reg_weight 0 \
    --rep_loss_weight 0.43 \
    --proto_map_weight 0.5 \
    --learning_rate 0.0001  \
    --batch_size 1 \
    --epoch 10 \
    --test_batch_size 1 \
    --training_data visa \
    --testing_data mvtec \
    --patch_fuse True \
    --score_fusion mean --fusion_alpha 0.5 --fusion_stat topk --topk_ratio 0.02

ckt_path="workspaces/models/20s-pretrained-['visa']-ViT-L-14-336-prompted-True-using-prompted-image_best.pth"
for d in btad dagm dtd mpdd ksdd2 rsdd2; do
    CUDA_VISIBLE_DEVICES=$gpu_id python3 test.py --description "Full model epoch 10" --testing_model dataset \
        --ckt_path "$ckt_path" --prior_ckpt "$prior_ckpt" --state_prompt True --proto_map_weight 0.5 \
        --score_fusion mean --fusion_alpha 0.5 --fusion_stat topk --topk_ratio 0.02 \
        --evidence_ckpt "$evidence_ckpt" \
        --testing_data $d --patch_fuse True
done
