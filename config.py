import os

# =========================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_ROOT = os.path.join(BASE_DIR, "data", "modelnet40")
METADATA_CSV = os.path.join(BASE_DIR, "data", "metadata_modelnet40.csv")

# =========================

NUM_CLASSES = 40

NUM_POINTS = 1024
CACHE_POINTS = 4096
USE_NORMALS = False
INPUT_DIM = 6 if USE_NORMALS else 3

NORMALIZE = True
USE_AUGMENT = True
AUG_ROTATE_Z = False
AUG_SCALE = True
AUG_SCALE_LOW = 0.9
AUG_SCALE_HIGH = 1.1
AUG_SHIFT = True
AUG_SHIFT_RANGE = 0.03
AUG_JITTER = True
AUG_JITTER_SIGMA = 0.003
AUG_JITTER_CLIP = 0.01
AUG_POINT_DROPOUT = False
AUG_POINT_DROPOUT_MAX = 0.03

# =========================
# 训练配置
# =========================
BATCH_SIZE = 8
EPOCHS = 60


EXTRA_EPOCHS = 60


LEARNING_RATE = 8e-7
EDGE_LEARNING_RATE = 2e-4
DGCNN_LEARNING_RATE = 1e-3
MIN_LR = 1e-7

WEIGHT_DECAY = 8e-4
LABEL_SMOOTHING = 0.06
GRAD_CLIP_NORM = 1.0

DEVICE = "cuda"
USE_AMP = True

# FPS-kNN Transformer 新结构支持从旧 best 权重部分加载作为 warm start
RESUME = True
USE_EMA = False
EMA_DECAY = 0.999

# =========================
# 模型配置
# =========================
EMBED_DIM = 128
LOCAL_DIM = 256
TRANSFORMER_DIM = 512
NUM_HEADS = 8
NUM_LAYERS = 3
NUM_GROUPS = 128
GROUP_SIZE = 32
MULTISCALE_EXTRA_GROUP_SIZES = []
USE_HIERARCHICAL_PATCHES = True
SECOND_NUM_GROUPS = 32
SECOND_GROUP_SIZE = 16
SECOND_NUM_LAYERS = 1
USE_GEOMETRY_STATS = True
USE_COVARIANCE_STATS = False
USE_ATTENTION_POOLING = True
ATTENTION_POOL_SCALE = 0.2
USE_EDGE_AUX = False
EDGE_K = 20
EDGE_AUX_LOSS_WEIGHT = 0.3
EDGE_LOGIT_SCALE_INIT = 0.0
USE_DGCNN_AUX = True
DGCNN_K = 20
DGCNN_EMB_DIM = 1024
DGCNN_AUX_LOSS_WEIGHT = 0.8
DGCNN_LOGIT_SCALE_INIT = 0.0
DGCNN_FUSION_SCALE_OVERRIDE = 2.0
FREEZE_BASE_FOR_DGCNN_AUX = True
USE_FOCAL_LOSS = True
FOCAL_GAMMA = 1.2
HARD_CLASS_LOSS_WEIGHTS = {}
USE_HARD_CLASS_SAMPLER = False
HARD_CLASS_SAMPLE_WEIGHTS = {
    "flower_pot": 2.2,
    "cup": 1.8,
    "xbox": 1.7,
    "plant": 1.35,
    "vase": 1.35,
    "dresser": 1.25,
    "stool": 1.25,
    "sink": 1.25,
    "radio": 1.25,
    "bench": 1.2,
}
KNN_K = 20
DROPOUT = 0.40

# =========================
# 测试配置
# =========================
VOTE_NUM = 40
RUN_VOTE_TEST = False
TEST_TTA_ROTATE_Z = False
TEST_TTA_SCALE = False
TEST_TTA_SCALE_VALUES = [0.95, 1.0, 1.05]
USE_ENSEMBLE_TEST = False
ENSEMBLE_MODEL_PATHS = [
    os.path.join(BASE_DIR, "best_model_cls_fps_dgcnnaux.pth"),
]
ENSEMBLE_MODEL_TYPES = ["fps"]

# =========================
# 保存路径
# =========================
PRETRAINED_MODEL_PATH = os.path.join(BASE_DIR, "best_model_cls_fps_dgcnnaux.pth")
PRETRAINED_MODEL_TYPE = "fps"
SAVE_MODEL_PATH = os.path.join(BASE_DIR, "best_model_cls_fps_dgcnnaux.pth")
LAST_MODEL_PATH = os.path.join(BASE_DIR, "last_model_cls_fps_dgcnnaux.pth")
CHECKPOINT_PATH = os.path.join(BASE_DIR, "checkpoint_cls_fps_dgcnnaux.pth")

LOSS_CURVE_PATH = os.path.join(BASE_DIR, "loss_curve_fps_dgcnnaux.png")
ACC_CURVE_PATH = os.path.join(BASE_DIR, "acc_curve_fps_dgcnnaux.png")
LOG_DIR = os.path.join(BASE_DIR, "logs")
