DATA_ROOT = '/home/tuannh/Documents/datasets/anomaly_datasets'

ANOMALY_CONFIG = dict(
    prompt_temperature=0.07,
    seg_text_mode="prompted",
    early_pool=True,
    clean_class_names=True,  # True: '_' trong tên class thành dấu cách khi tạo prompt
)


def add_anomaly_arguments(parser, str2bool):
    parser.add_argument('--selected_layers', type=int, nargs='+', default=None)
    for name, default in ANOMALY_CONFIG.items():
        if isinstance(default, bool):
            parser.add_argument('--' + name, type=str2bool, default=default)
        elif isinstance(default, list):
            parser.add_argument('--' + name, type=float, nargs='+', default=default)
        else:
            parser.add_argument('--' + name, type=type(default), default=default)


def add_fusion_arguments(parser, str2bool):
    """Trộn điểm mức ảnh với anomaly map lúc test (không ảnh hưởng pixel-level) + A1 (bộ trộn học được)."""
    parser.add_argument("--score_fusion", type=str, default="none", choices=["none", "mean", "learned"],
                        help="none: điểm ảnh = CLS; mean: alpha * CLS + (1 - alpha) * stat(map); "
                             "learned: bộ trộn học được từ --fusion_model (A1)")
    parser.add_argument("--fusion_alpha", type=float, default=0.5)
    parser.add_argument("--fusion_stat", type=str, default="topk", choices=["max", "topk"])
    parser.add_argument("--topk_ratio", type=float, default=0.01,
                        help="Tỉ lệ pixel cao nhất của map dùng cho fusion_stat=topk (default: 0.01)")
    parser.add_argument("--dump_scores", type=str2bool, default=False,
                        help="Lưu điểm CLS + thống kê map vào <save_path>/scores/<testing_data>.npz")

    # ---- A1: bộ trộn học được (tools/fit_fusion.py)
    parser.add_argument("--fusion_model", type=str, default='',
                        help="File JSON do tools/fit_fusion.py tạo, dùng với --score_fusion learned")
    parser.add_argument("--dump_features", type=str2bool, default=False,
                        help="Lưu toàn bộ đặc trưng mức ảnh (CLS + thống kê các map) ra file .npz")
    parser.add_argument("--dump_path", type=str, default='',
                        help="Đường dẫn file của --dump_features (mặc định <save_path>/image_features/<testing_data>.npz)")
    parser.add_argument("--map_sigma", type=float, default=4.0,
                        help="Sigma làm mượt anomaly map (đường cũ dùng 4)")


def add_evidence_arguments(parser, training):
    """Nhánh prompt đọc bằng chứng đóng băng (method/evidence_prompt.py). --evidence_ckpt rỗng = tắt."""
    parser.add_argument("--evidence_ckpt", type=str, default='',
                        help="File của prompt bằng chứng. train.py: ghi ở --stage all / 1 / prompt, đọc ở stage 2. "
                             "test.py: đọc. Rỗng = tắt nhánh này")
    parser.add_argument("--evidence_weight", type=float, default=0.5,
                        help="Điểm ảnh = (1 - w) * CLS + w * prompt, trước khi trộn với map (default: 0.5)")
    if training:
        parser.add_argument("--evidence_topk", type=float, default=0.005,
                            help="Tỉ lệ patch cao nhất dùng cho điểm cục bộ (default: 0.005 = 7 / 1369 patch)")
        parser.add_argument("--evidence_steps", type=int, default=160)
        parser.add_argument("--evidence_lr", type=float, default=1e-3)
        parser.add_argument("--evidence_pairs", type=int, default=24,
                            help="Số ảnh thường và số ảnh lỗi (cùng lớp) lấy ở mỗi bước")
        parser.add_argument("--evidence_anchor_weight", type=float, default=5.0)


def apply_fusion_arguments(model, args):
    import os
    model.score_fusion = args.score_fusion
    model.fusion_alpha = args.fusion_alpha
    model.fusion_stat = args.fusion_stat
    model.topk_ratio = args.topk_ratio
    if args.dump_scores:
        model.dump_scores = os.path.join(args.save_path, 'scores', f'{args.testing_data}.npz')

    # ---- A1
    model.map_sigma = args.map_sigma
    model.dump_features = ''
    if args.dump_features:
        tag = '-' + '_'.join(args.test_include_classes) if getattr(args, 'test_include_classes', None) else ''
        model.dump_features = args.dump_path or os.path.join(args.save_path, 'image_features',
                                                             f'{args.testing_data}{tag}.npz')
    model.fusion_model = None
    if args.score_fusion == 'learned':
        if not args.fusion_model:
            raise ValueError('--score_fusion learned cần --fusion_model <file json của tools/fit_fusion.py>')
        from tools.fusion_utils import LearnedFusion
        model.fusion_model = LearnedFusion.load(args.fusion_model)
