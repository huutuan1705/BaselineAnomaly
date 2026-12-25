# pre-trained from VisA 
# ckt_path="workspaces/models/1s-pretrained-['visa']-ViT-L-14-336-prompted-True-using-prompted-image_best.pth"
# prior_ckpt="workspaces/models/prior-visa-ViT-L-14-336.pth"
gpu_id=0
prior_ckpt="workspaces/models/prior-visa-ViT-L-14-336.pth"
ckt_path="workspaces/models/20s-pretrained-['visa']-ViT-L-14-336-prompted-True-using-prompted-image_best.pth"
evidence_ckpt="workspaces/models/evidence-prompt-visa-ViT-L-14-336.pth"   # "" = tắt nhánh prompt bằng chứng
for d in mvtec btad dagm dtd mpdd ksdd2 rsdd2; do
    CUDA_VISIBLE_DEVICES=$gpu_id python3 test.py --description "Full model epoch 5" --testing_model dataset \
        --ckt_path "$ckt_path" --prior_ckpt "$prior_ckpt" --state_prompt True --proto_map_weight 0.5 \
        --score_fusion mean --fusion_alpha 0.5 --fusion_stat topk --topk_ratio 0.02 \
        --evidence_ckpt "$evidence_ckpt" \
        --testing_data $d
done
# Industrial
# CUDA_VISIBLE_DEVICES=$gpu_id python3 test.py --testing_model dataset --ckt_path $ckt_path --prior_ckpt $prior_ckpt --testing_data mvtec
# CUDA_VISIBLE_DEVICES=$gpu_id python3 test.py --testing_model dataset --ckt_path $ckt_path --prior_ckpt $prior_ckpt --testing_data btad
# CUDA_VISIBLE_DEVICES=$gpu_id python3 test.py --testing_model dataset --ckt_path $ckt_path --prior_ckpt $prior_ckpt --testing_data dagm
# CUDA_VISIBLE_DEVICES=$gpu_id python3 test.py --testing_model dataset --ckt_path $ckt_path --prior_ckpt $prior_ckpt --testing_data dtd
# CUDA_VISIBLE_DEVICES=$gpu_id python3 test.py --testing_model dataset --ckt_path $ckt_path --prior_ckpt $prior_ckpt --testing_data mpdd
# CUDA_VISIBLE_DEVICES=$gpu_id python3 test.py --testing_model dataset --ckt_path $ckt_path --prior_ckpt $prior_ckpt --testing_data sdd
# CUDA_VISIBLE_DEVICES=$gpu_id python3 test.py --testing_model dataset --ckt_path $ckt_path --prior_ckpt $prior_ckpt --testing_data ksdd2
# CUDA_VISIBLE_DEVICES=$gpu_id python3 test.py --testing_model dataset --ckt_path $ckt_path --prior_ckpt $prior_ckpt --testing_data rsdd2

# CUDA_VISIBLE_DEVICES=$gpu_id python3 test.py --testing_model dataset --ckt_path $ckt_path --testing_data br35h
# CUDA_VISIBLE_DEVICES=$gpu_id python3 test.py --testing_model dataset --ckt_path $ckt_path --testing_data brain_mri
# CUDA_VISIBLE_DEVICES=$gpu_id python3 test.py --testing_model dataset --ckt_path $ckt_path --testing_data clinicdb
# CUDA_VISIBLE_DEVICES=$gpu_id python3 test.py --testing_model dataset --ckt_path $ckt_path --testing_data headct
# CUDA_VISIBLE_DEVICES=$gpu_id python3 test.py --testing_model dataset --ckt_path $ckt_path --testing_data isic
# CUDA_VISIBLE_DEVICES=$gpu_id python3 test.py --testing_model dataset --ckt_path $ckt_path --testing_data tn3k

# pre-trained from MVTec
# ckt_path="weights/pretrained_visa_clinicdb.pth"
# gpu_id=0

# CUDA_VISIBLE_DEVICES=$gpu_id python3 test.py --testing_model dataset --ckt_path $ckt_path --testing_data colondb
# CUDA_VISIBLE_DEVICES=$gpu_id python3 test.py --testing_model dataset --ckt_path $ckt_path --testing_data visa



