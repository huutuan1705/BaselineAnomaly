gpu_id=0

# Note: Since we have utilized half-precision (FP16) for training, the training process can occasionally be unstable.
# It is recommended to run the training process multiple times and choose the best model based on performance
# on the validation set as the final model.

# pre-trained on MVtec and colondb
# CUDA_VISIBLE_DEVICES=$gpu_id python3 train.py --save_fig True --training_data mvtec --testing_data visa

# pre-trained on Visa and Clinicdb
# CUDA_VISIBLE_DEVICES=$gpu_id python3 train.py --training_data visa --testing_data dtd

# Huấn luyện 2 stage trong một lệnh (--stage all):
#   Stage 1: frozen image encoder + MLP a (BCE + SupCon) -> centroid mức ảnh (feature CLS)
#            và mức patch (patch token của từng tầng output)
#   Stage 2: train AdaCLIP, cộng thêm:
#     - loss kéo / đẩy prompt p_i theo centroid ảnh        (--centroid_loss_weight)
#     - prompt riêng cho câu normal / abnormal từ centroid (--state_prompt)
#     - loss kéo / đẩy patch theo centroid patch           (--patch_loss_weight)
#     - trộn bản đồ patch-vs-centroid lúc test             (--proto_map_weight)
# Chỉ chạy một stage: thêm --stage 1 hoặc --stage 2.
CUDA_VISIBLE_DEVICES=$gpu_id python3 train.py \
    --description "2-stage: centroid loss + state prompt + patch centroid" \
    --exp_indx 1 \
    --stage all \
    --prior_epoch 100 \
    --prior_learning_rate 0.001 \
    --prior_batch_size 256 \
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
    --training_data visa \
    --testing_data mvtec

# This model is pre-trained on all available data to create a powerful Zero-Shot Anomaly Detection (ZSAD) model for demonstration purposes.
# CUDA_VISIBLE_DEVICES=$gpu_id python3 train.py --save_fig True \
# --training_data \
# br35h brain_mri btad clinicdb colondb \
# dagm dtd headct isic mpdd mvtec sdd tn3k visa \
# --testing_data mvtec

