# Galaxy-MAE: AstroPT MAE config for Colab T4 (15 GB)
# This config replicates the 11.3M parameter AstroPT MAE training setup on T4.

# Model Architecture (AstroPT-mae-0011.3M)
n_layer = 6
n_head = 6
n_embd = 384
n_chan = 3
block_size = 256           # 16x16 patchification of 256x256 image gives 256 patches
image_size = 256
patch_size = 16
dropout = 0.0
bias = False

# MAE Specific Settings
objective = "mae"
attn_type = "full"         # bidirectional attention required for MAE
mae_mask_ratio = 0.75      # 75% classic masking ratio
norm_pix_loss = False
tokeniser = "affine"

# Dataset
use_hf = True
stream_hf_dataset = True
shuffle_buffer_size = 500
num_workers = 0

# Optimization & Training Schedule
init_from = "scratch"
batch_size = 8
gradient_accumulation_steps = 4  # effective batch size = 32
learning_rate = 3e-4
min_lr = 3e-5
weight_decay = 0.05
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0

max_iters = 1500
lr_decay_iters = 1400
warmup_iters = 100
decay_lr = True

# Logging & Checkpointing
eval_interval = 200
log_interval = 25
checkpoint_interval = 500
eval_iters = 20
always_save_checkpoint = False
log_via_wandb = False

# Hardware Settings
device = "cuda"
dtype = "float16"
compile = False

out_dir = "checkpoints/astropt_mae"
