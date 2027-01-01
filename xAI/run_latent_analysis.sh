MODELS=(
    efficientnet_b5 
    tf_efficientnetv2_s 
    convnext_base
    seresnext50_32x4d
    mambaout_small_rw
    swin_tiny_patch4_window7_224
    maxvit_base_tf_224

)

for MODEL in "${MODELS[@]}"; do
  python3 latent_space.py \
    --embeddings ../results/Trials/ClassWeightedAugmentation/single/$MODEL/results/latent_space/${MODEL}_run0_embeddings.npy \
    --labels ../results/Trials/ClassWeightedAugmentation/single/$MODEL/results/latent_space/${MODEL}_run0_labels.npy \
    --out ../results/Trials/ClassWeightedAugmentation/single/$MODEL/results/latent_plots
done