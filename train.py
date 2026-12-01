# Copyright (c) 2025 Robert Bosch GmbH
# SPDX-License-Identifier: AGPL-3.0

import argparse
import json
import logging
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from torchvision.transforms import InterpolationMode
from tqdm import tqdm

import open_clip
from dataset import (
    MPDDDataset, MVTecDataset, RealIADDataset_v2, VisaDatasetV2, prepare_training_masks,
)
from loss import BinaryDiceLoss, FocalLoss
from model import LinearLayer, PostVCP
from prompts.new_prompt_ensemble_mpdd import (
    encode_text_with_prompt_ensemble as encode_text_with_prompt_ensemble_mpdd,
)
from prompts.prompt_ensemble_mvtec_20cls import (
    encode_text_with_prompt_ensemble as encode_text_with_prompt_ensemble_mvtec,
)
from prompts.prompt_ensemble_real_IAD_simple import (
    encode_text_with_prompt_ensemble as encode_text_with_prompt_ensemble_real_iad,
)
from prompts.prompt_ensemble_visa_19cls import (
    encode_text_with_prompt_ensemble as encode_text_with_prompt_ensemble_visa,
)


torch.autograd.set_detect_anomaly(True)


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train(args):
    epochs = args.epoch
    learning_rate = args.learning_rate
    batch_size = args.batch_size
    image_size = args.image_size
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    save_path = args.save_path
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    txt_path = os.path.join(save_path, 'log.txt')

    features_list = args.features_list
    with open(args.config_path, 'r') as f:
        model_configs = json.load(f)
    dim_v = model_configs['vision_cfg']['width']
    dim_t = model_configs['text_cfg']['width']

    model, _, preprocess = open_clip.create_model_and_transforms(args.model, image_size, pretrained=args.pretrained)
    model.to(device)
    tokenizer = open_clip.get_tokenizer(args.model)

    root_logger = logging.getLogger()
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)
    root_logger.setLevel(logging.WARNING)
    logger = logging.getLogger('train')
    formatter = logging.Formatter(
        '%(asctime)s.%(msecs)03d - %(levelname)s: %(message)s',
        datefmt='%y-%m-%d %H:%M:%S',
    )
    logger.setLevel(logging.INFO)
    file_handler = logging.FileHandler(txt_path, mode='w')
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    logger.info('training_protocol: pixelwise_mosaic_labels_v1')
    for arg in vars(args):
        logger.info(f'{arg}: {getattr(args, arg)}')

    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
    ])

    class_target_transform = transforms.Compose([
        transforms.Resize((image_size, image_size), interpolation=InterpolationMode.NEAREST),
        transforms.CenterCrop(image_size),
        transforms.PILToTensor(),
        transforms.Lambda(lambda mask: mask.squeeze(0).long()),
    ])

    assert args.dataset in ['mvtec', 'visa', 'mpdd', 'real_iad']
    if args.dataset == 'mvtec':
        gt_defect = {
            "good": 0, "bent": 1, "bent_lead": 1, "bent_wire": 1, "manipulated_front": 8,
            "broken": 2, "broken_large": 2, "broken_small": 2, "broken_teeth": 2,
            "color": 3, "combined": 4, "contamination": 5, "metal_contamination": 5,
            "crack": 6, "cut": 7, "cut_inner_insulation": 7, "cut_lead": 7,
            "cut_outer_insulation": 7, "fabric": 8, "fabric_border": 8, "fabric_interior": 8,
            "faulty_imprint": 9, "print": 9, "glue": 10, "glue_strip": 10, "hole": 11,
            "missing": 12, "missing_wire": 12, "missing_cable": 12, "poke": 13,
            "poke_insulation": 13, "rough": 14, "scratch": 15, "scratch_head": 15,
            "scratch_neck": 15, "squeeze": 16, "squeezed_teeth": 16, "thread": 17,
            "thread_side": 17, "thread_top": 17, "liquid": 18, "oil": 18, "misplaced": 19,
            "cable_swap": 19, "flip": 19, "fold": 19, "split_teeth": 19, "damaged_case": 20,
            "defective": 20, "gray_stroke": 20, "pill_type": 20,
        }
        train_data = MVTecDataset(
            root=args.train_data_path,
            transform=preprocess,
            target_transform=transform,
            aug_rate=args.aug_rate,
            class_mapping=gt_defect,
            class_target_transform=class_target_transform,
        )
    elif args.dataset == 'visa':
        train_data = VisaDatasetV2(root=args.train_data_path, transform=preprocess, target_transform=transform)
        gt_defect = {
            'normal': 0, 'damage': 1, 'scratch': 2, 'breakage': 3, 'burnt': 4,
            'weird wick': 5, 'stuck': 6, 'crack': 7, 'wrong place': 8, 'partical': 9,
            'bubble': 10, 'melded': 11, 'hole': 12, 'melt': 13, 'bent': 14,
            'spot': 15, 'extra': 16, 'chip': 17, 'missing': 18,
        }
    elif args.dataset == 'mpdd':
        gt_defect = {
            "good": 0, 'hole': 1, 'scratches': 2, 'bend_and_parts_mismatch': 3,
            'parts_mismatch': 4, 'defective_painting': 5, 'major_rust': 6,
            'total_rust': 6, 'flattening': 7,
        }
        train_data = MPDDDataset(
            root=args.train_data_path,
            transform=preprocess,
            target_transform=transform,
            aug_rate=args.aug_rate,
            class_mapping=gt_defect,
            class_target_transform=class_target_transform,
        )
    elif args.dataset == 'real_iad':
        train_data = RealIADDataset_v2(
            root=args.train_data_path,
            transform=preprocess,
            aug_rate=-1,
            target_transform=transform,
            mode='test',
        )
        gt_defect = {
            "good": 0, 'pit': 1, 'scratch': 2, 'deformation': 3, 'abrasion': 4,
            'damage': 5, 'missing': 6, 'foreign': 7, 'contamination': 8,
        }

    train_dataloader = torch.utils.data.DataLoader(train_data, batch_size=batch_size, shuffle=True)

    linear_layer = LinearLayer(
        model_configs['vision_cfg']['width'],
        model_configs['embed_dim'],
        len(args.features_list),
        args.model,
    ).to(device)
    post_vcp = PostVCP(dim_v=dim_v, dim_t=dim_t, num_heads=8).to(device)
    post_vcp.train()

    optimizer = torch.optim.Adam([
        {'params': linear_layer.parameters(), 'lr': learning_rate},
        {'params': post_vcp.parameters(), 'lr': learning_rate * args.post_vcp_lr_scale},
    ], betas=(0.5, 0.999))

    loss_focal = FocalLoss()
    loss_dice = BinaryDiceLoss()

    with torch.amp.autocast('cuda'):
        with torch.no_grad():
            obj_list = train_data.get_cls_names()
            if args.dataset == 'mvtec':
                text_prompts = encode_text_with_prompt_ensemble_mvtec(model, obj_list, tokenizer, device)
            elif args.dataset == 'visa':
                text_prompts = encode_text_with_prompt_ensemble_visa(model, obj_list, tokenizer, device)
            elif args.dataset == 'mpdd':
                text_prompts = encode_text_with_prompt_ensemble_mpdd(model, obj_list, tokenizer, device)
            elif args.dataset == 'real_iad':
                text_prompts = encode_text_with_prompt_ensemble_real_iad(model, obj_list, tokenizer, device)

    for epoch in range(epochs):
        print("EPOCH = ", epoch)
        loss_list = []
        for items in tqdm(train_dataloader):
            image = items['img'].to(device)
            cls_name = items['cls_name']
            gt, gt_b = prepare_training_masks(items, gt_defect, device)

            with torch.amp.autocast('cuda'):
                with torch.no_grad():
                    image_features, patch_tokens = model.encode_image(image, features_list)

                text_features = []
                for cls in cls_name:
                    text_features.append(text_prompts[cls])
                text_features = torch.stack(text_features, dim=0)

                dense_feature = patch_tokens[-1][:, 1:, :].clone()
                dense_feature = dense_feature / dense_feature.norm(dim=-1, keepdim=True)

                text_features_opt = post_vcp(text_features, dense_feature)
                text_features_used = (1 - args.fusion_alpha) * text_features + args.fusion_alpha * text_features_opt

                patch_tokens = linear_layer(patch_tokens)
                anomaly_maps = []
                for layer in range(len(patch_tokens)):
                    patch_tokens[layer] = patch_tokens[layer] / patch_tokens[layer].norm(dim=-1, keepdim=True)
                    anomaly_map = (patch_tokens[layer] @ text_features_used) / 0.01
                    batch, length, channels = anomaly_map.shape
                    height = int(np.sqrt(length))
                    anomaly_map = F.interpolate(
                        anomaly_map.permute(0, 2, 1).view(batch, channels, height, height),
                        size=image_size,
                        mode='bilinear',
                        align_corners=True,
                    )
                    anomaly_map = torch.softmax(anomaly_map, dim=1)
                    anomaly_maps.append(anomaly_map)

            loss = 0
            for anomaly_map in anomaly_maps:
                loss += loss_focal(anomaly_map, gt)
                loss += loss_dice(torch.sum(anomaly_map[:, 1:, :, :], dim=1), gt_b)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_list.append(loss.item())

        if (epoch + 1) % args.print_freq == 0:
            logger.info('epoch [{}/{}], loss:{:.4f}'.format(epoch + 1, epochs, np.mean(loss_list)))
        if (epoch + 1) % args.save_freq == 0:
            ckp_path = os.path.join(save_path, 'epoch_' + str(epoch + 1) + '.pth')
            torch.save({
                'trainable_linearlayer': linear_layer.state_dict(),
                'post_vcp': post_vcp.state_dict(),
                'epoch': epoch,
                'training_protocol': 'pixelwise_mosaic_labels_v1',
                'args': vars(args).copy(),
                'loss': float(np.mean(loss_list)),
            }, ckp_path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser("DAAS training", add_help=True)
    parser.add_argument("--train_data_path", type=str, default="./data/mvtec", help="train dataset path")
    parser.add_argument("--save_path", type=str, default='./exps/mvtec_with_postvcp/', help='path to save results')
    parser.add_argument(
        "--config_path",
        type=str,
        default='./open_clip/model_configs/ViT-L-14-336.json',
        help="model configs",
    )
    parser.add_argument("--dataset", type=str, default='mvtec', help="train dataset name")
    parser.add_argument("--model", type=str, default="ViT-L-14-336", help="model used")
    parser.add_argument("--pretrained", type=str, default="openai", help="pretrained weight used")
    parser.add_argument("--features_list", type=int, nargs="+", default=[6, 12, 18, 24], help="features used")
    parser.add_argument("--epoch", type=int, default=10, help="epochs")
    parser.add_argument("--learning_rate", type=float, default=0.001, help="learning rate")
    parser.add_argument("--post_vcp_lr_scale", type=float, default=0.01, help="Post-VCP learning-rate scale")
    parser.add_argument("--fusion_alpha", type=float, default=0.4, help="fusion coefficient for Post-VCP text features")
    parser.add_argument("--batch_size", type=int, default=8, help="batch size")
    parser.add_argument("--image_size", type=int, default=518, help="image size")
    parser.add_argument("--aug_rate", type=float, default=0.2, help="augmentation rate")
    parser.add_argument("--print_freq", type=int, default=1, help="print frequency")
    parser.add_argument("--save_freq", type=int, default=1, help="save frequency")
    parser.add_argument("--seed", type=int, default=41, help="random seed")
    args = parser.parse_args()
    setup_seed(args.seed)
    train(args)
