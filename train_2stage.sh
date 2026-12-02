gpu_id=0
training_data="visa"
testing_data="mvtec"
prior_ckpt=./workspaces/two_stage/models/prior-visa-ViT-L-14-336.pth

# Stage 1: frozen image encoder + MLP a (BCE + SupCon), sau đó tính normal / abnormal centroid
#          ở mức ảnh (feature CLS) và mức patch (patch token của từng tầng output)
CUDA_VISIBLE_DEVICES=$gpu_id python3 train_stage1.py \
    --training_data $training_data \
    --testing_data $testing_data \
    --epoch 100 \
    --learning_rate 0.001 \
    --batch_size 256 \
    --prior_ckpt $prior_ckpt || exit 1

# Stage 2: train như train.sh, cộng thêm:
#   - loss kéo / đẩy prompt p_i theo centroid ảnh        (--centroid_loss_weight)
#   - prompt riêng cho câu normal / abnormal từ centroid (--state_prompt)
#   - loss kéo / đẩy patch theo centroid patch           (--patch_loss_weight)
#   - trộn bản đồ patch-vs-centroid lúc test             (--proto_map_weight)
CUDA_VISIBLE_DEVICES=$gpu_id python3 train_stage2.py \
    --description "2-stage: centroid loss + state prompt + patch centroid" \
    --prior_ckpt $prior_ckpt \
    --centroid_loss_weight 1.0 \
    --centroid_temperature 0.07 \
    --state_prompt True \
    --patch_loss_weight 1.0 \
    --proto_map_weight 0.5 \
    --learning_rate 0.0001 \
    --save_fig True \
    --batch_size 1 \
    --epoch 10 \
    --test_batch_size 1 \
    --training_data $training_data \
    --testing_data $testing_data
